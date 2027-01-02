from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
from time import perf_counter
from uuid import uuid4

from omegaconf import OmegaConf

from andi.runtime.artifacts import read_json
from andi.runtime.configuration import (
    SOURCE, absolute_path, identifier, validate_evaluation_outputs, validate_inputs,
)

INDEX_FIELDS = ('record_id', 'experiment', 'run_id', 'attempt_id', 'evaluation_id',
                'source_revision', 'checkpoint_role', 'protocol', 'slurm_id', 'dependency',
                'status', 'timestamp', 'metrics', 'bender_path', 'local_path', 'remote_state')


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def immutable_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(pending, path)
    except FileExistsError:
        if path.read_text() != text:
            raise ValueError(f'Immutable record already exists: {path}')
    finally:
        pending.unlink()


def immutable_json(path, record):
    immutable_text(path, json.dumps(record, indent=2, allow_nan=False, sort_keys=True) + '\n')


def source_record(source=SOURCE, included_untracked=()):
    def git(*args):
        return subprocess.run(['git', '-C', str(source), *args], check=True,
                              capture_output=True, text=True).stdout
    patch = git('diff', 'HEAD', '--binary')
    untracked = set(git('ls-files', '--others', '--exclude-standard').splitlines())
    included = {}
    for name in included_untracked:
        path = (source / name).resolve()
        if name not in untracked or source not in path.parents or path.suffix not in ('.py', '.yml', '.yaml', '.sh', '.sbatch'):
            raise ValueError(f'Explicit untracked source file required: {name}')
        included[name] = path.read_text()
    return dict(revision=git('rev-parse', 'HEAD').strip(), dirty=bool(patch or included),
                included_untracked=included), patch


def software_versions():
    versions = {'python': platform.python_version(), 'platform': platform.platform()}
    for name in ('torch', 'torchvision', 'hydra-core', 'omegaconf', 'pytorch-lightning',
                 'accelerate', 'numpy', 'scikit-learn'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def run_paths(config):
    run = config.run
    root = absolute_path(config.paths.run, output=True)
    expected = absolute_path(run.output_root) / identifier(run.experiment) / identifier(run.run_id)
    attempt = root / 'attempts' / identifier(run.attempt_id)
    evaluation = root / 'evaluations' / identifier(run.evaluation_id)
    if root != expected or absolute_path(config.paths.attempt) != attempt:
        raise ValueError('Run/attempt path differs from configured hierarchy')
    if absolute_path(config.paths.evaluation) != evaluation:
        raise ValueError('Evaluation path differs from configured hierarchy')
    return root, attempt


def logical_configuration(config):
    values = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    run = values.pop('run')
    values.pop('paths')
    # Defaults used to compose the resolved experiment fields are not run identity.
    values.pop('author_replay', None)
    identity = {k: v for k, v in run.items() if k not in ('attempt_id', 'evaluation_id', 'source_file')}
    evaluation = values.pop('evaluation')
    for key in ('output', 'output_mf'):
        evaluation.pop(key, None)
    values['trainer'].get('options', {}).pop('default_root_dir', None)
    return dict(identity=identity, configuration=values, evaluation=evaluation)


def resolve_source(config, source, patch):
    if source is not None:
        return source, patch
    if config.run.source_file is None:
        return source_record()
    source_file = Path(config.run.source_file)
    patch_file = source_file.with_name('source.patch')
    return read_json(source_file), patch_file.read_text() if patch_file.exists() else ''


def export_configuration(directory, config, overrides):
    immutable_text(directory / 'resolved-config.yaml', OmegaConf.to_yaml(config, resolve=True))
    immutable_text(directory / 'overrides.yaml', OmegaConf.to_yaml(OmegaConf.create(list(overrides))))


def attempt_metadata(config, root, source, allocation, command):
    run = config.run
    local_group = identifier(config.experiment.get('local_record_group', run.experiment))
    return dict(experiment=run.experiment, run_id=run.run_id, attempt_id=run.attempt_id,
                evaluation_id='', source_revision=source['revision'],
                checkpoint_role=run.checkpoint_role, protocol=run.draw_protocol,
                bender_path=str(root) if str(root).startswith('/home/') else '',
                local_path=str(Path(run.local_root) / local_group / run.run_id),
                versions=software_versions(), command=list(sys.argv if command is None else command),
                **(allocation or {'slurm_id': None, 'dependency': None}))


def prepare_run(config, overrides, source=None, patch='', allocation=None, command=None):
    root, attempt = run_paths(config)
    source, patch = resolve_source(config, source, patch)
    immutable_json(root / 'run.json', logical_configuration(config))
    immutable_json(root / 'source.json', source)
    if patch:
        immutable_text(root / 'source.patch', patch)
    attempt.mkdir(parents=True, exist_ok=False)
    export_configuration(attempt, config, overrides)
    if not (root / 'resolved-config.yaml').exists():
        export_configuration(root, config, overrides)
    immutable_json(attempt / 'attempt.json', attempt_metadata(config, root, source, allocation, command))
    record_event(attempt, 'prepared', progress={}, seconds=None, memory=None, exit_code=None)
    return attempt


def prepare_experiment_attempt(config, overrides, allocation, *, module=None):
    source, patch = resolve_source(config, None, '')
    if source['dirty'] or patch:
        raise ValueError('Deploy a reviewed clean revision')
    module = module or f'experiments.{config.run.experiment}'
    command = [sys.executable, '-u', '-m', module, *sys.argv[1:]]
    return prepare_run(config, overrides, source=source, allocation=allocation, command=command)


def record_event(directory, status, **details):
    directory = Path(directory)
    if status not in ('prepared', 'running', 'completed', 'failed', 'interrupted', 'unknown'):
        raise ValueError('Unknown execution status')
    for previous in (directory / 'events').glob('*.json'):
        if read_json(previous)['status'] in ('completed', 'failed', 'interrupted'):
            raise ValueError('Terminal attempt/evaluation requires a new ID')
    record = dict(record_id=uuid4().hex, status=status, timestamp=utc_now(), **details)
    immutable_json(directory / 'events' / (record['record_id'] + '.json'), record)
    return record


@contextmanager
def attempt_execution(attempt):
    started = perf_counter()
    record_event(attempt, 'running')
    status, exit_code, outcome = 'failed', 1, {}
    try:
        yield outcome
        status, exit_code = 'completed', 0
    except KeyboardInterrupt:
        status, exit_code = 'interrupted', 130
        raise
    except Exception as error:
        outcome['error'] = {'type': type(error).__name__, 'message': str(error)}
        raise
    finally:
        record_event(attempt, status, seconds=perf_counter() - started, exit_code=exit_code,
                     memory={'max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}, **outcome)


@contextmanager
def validated_attempt(config, attempt):
    with attempt_execution(attempt) as outcome:
        validate_inputs(config, check_inputs=True)
        yield outcome


def prepare_evaluation(attempt, evaluation_id, config):
    attempt = Path(attempt)
    root = attempt.parents[1]
    path = root / 'evaluations' / identifier(evaluation_id)
    if absolute_path(config.paths.attempt) != attempt or absolute_path(config.paths.evaluation) != path:
        raise ValueError('Evaluation configuration differs from its run/attempt/ID')
    validate_evaluation_outputs(config, fresh=True)
    path.mkdir(parents=True, exist_ok=False)
    (path / 'original-csv-outputs').mkdir()
    record = dict(read_json(attempt / 'attempt.json'), evaluation_id=evaluation_id)
    immutable_json(path / 'evaluation.json', record)
    immutable_text(path / 'config.yaml', OmegaConf.to_yaml(config, resolve=True))
    record_event(path, 'prepared')
    return path


@contextmanager
def evaluation_execution(attempt, config):
    evaluation = prepare_evaluation(attempt, config.run.evaluation_id, config)
    record_event(evaluation, 'running')
    try:
        yield evaluation
    except KeyboardInterrupt:
        record_event(evaluation, 'interrupted')
        raise
    except Exception:
        record_event(evaluation, 'failed')
        raise


def complete_evaluation(path, metrics, patient_file, cohort_counts):
    path = Path(path)
    if (path / 'metrics.json').exists():
        raise FileExistsError('Evaluation is already finalized')
    if not Path(patient_file).is_file() or Path(patient_file).resolve() != (path / 'patients.csv').resolve():
        raise ValueError('Evaluation requires its own patient rows')
    immutable_json(path / 'metrics.json', dict(metrics=metrics, cohort_counts=cohort_counts))
    record_event(path, 'completed', metrics=metrics, cohort_counts=cohort_counts)


def read_index(index):
    if not index.exists():
        return {}
    with index.open(newline='') as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames) != INDEX_FIELDS:
            raise ValueError('Existing index schema differs')
        return {row['record_id']: row for row in reader}


def index_rows(record_roots, shutdown):
    for root in record_roots:
        manifests = sorted(Path(root).rglob('attempt.json')) + sorted(Path(root).rglob('evaluation.json'))
        for manifest in manifests:
            metadata = read_json(manifest)
            for event_path in sorted((manifest.parent / 'events').glob('*.json')):
                record = dict(metadata, **read_json(event_path))
                record['metrics'] = json.dumps(record.get('metrics', {}), sort_keys=True, allow_nan=False)
                record['remote_state'] = 'unknown_shutdown' if shutdown else 'unverified'
                yield {key: record.get(key, '') for key in INDEX_FIELDS}


def write_index(index, rows):
    with tempfile.NamedTemporaryFile(mode='w', newline='', dir=index.parent, delete=False) as stream:
        pending = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(sorted(rows.values(), key=lambda row: (row['timestamp'], row['record_id'])))
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(index)


def update_index(record_roots, index, shutdown=True):
    if platform.system() != 'Darwin':
        raise RuntimeError('The experiment index has one local Mac writer')
    index = absolute_path(index, output=True)
    index.parent.mkdir(parents=True, exist_ok=True)
    with index.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = read_index(index)
        rows.update((row['record_id'], row) for row in index_rows(record_roots, shutdown))
        write_index(index, rows)
    return len(rows)
