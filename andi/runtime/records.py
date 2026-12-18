import csv
from datetime import datetime, timezone
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from uuid import uuid4

from omegaconf import OmegaConf

from andi.runtime.artifacts import read_json
from andi.runtime.configuration import SOURCE, absolute_path, identifier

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


def prepare_run(config, overrides, source=None, patch='', allocation=None, command=None):
    values = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    run = dict(values['run'])
    run_id, attempt_id = identifier(run['run_id']), identifier(run['attempt_id'])
    root = absolute_path(config.paths.run, output=True)
    if root != absolute_path(run['output_root']) / run['experiment'] / run_id:
        raise ValueError('Run path differs from configured hierarchy')
    if absolute_path(config.paths.attempt) != root / 'attempts' / attempt_id:
        raise ValueError('Attempt path differs from configured hierarchy')
    if absolute_path(config.paths.evaluation) != root / 'evaluations' / run['evaluation_id']:
        raise ValueError('Evaluation path differs from configured hierarchy')
    if source is None:
        if config.run.source_file is not None:
            source_file = Path(config.run.source_file)
            source = read_json(source_file)
            patch_file = source_file.with_name('source.patch')
            patch = patch_file.read_text() if patch_file.exists() else ''
        else:
            source, patch = source_record()
    identity = {key: value for key, value in run.items() if key not in ('attempt_id', 'evaluation_id')}
    science = {key: value for key, value in values.items() if key not in ('run', 'paths', 'evaluation')}
    evaluation = dict(values['evaluation'])
    for key in ('output', 'output_mf'):
        evaluation.pop(key, None)
    immutable_json(root / 'run.json', dict(identity=identity, configuration=science, evaluation=evaluation))
    immutable_json(root / 'source.json', source)
    if patch:
        immutable_text(root / 'source.patch', patch)
    attempt = root / 'attempts' / attempt_id
    attempt.mkdir(parents=True, exist_ok=False)
    immutable_text(attempt / 'resolved-config.yaml', OmegaConf.to_yaml(config, resolve=True))
    immutable_text(attempt / 'overrides.yaml', OmegaConf.to_yaml(OmegaConf.create(list(overrides))))
    if not (root / 'resolved-config.yaml').exists():
        immutable_text(root / 'resolved-config.yaml', OmegaConf.to_yaml(config, resolve=True))
        immutable_text(root / 'overrides.yaml', OmegaConf.to_yaml(OmegaConf.create(list(overrides))))
    record = dict(experiment=run['experiment'], run_id=run_id, attempt_id=attempt_id,
                  evaluation_id='', source_revision=source['revision'],
                  checkpoint_role=run['checkpoint_role'], protocol=run['draw_protocol'],
                  bender_path=str(root) if str(root).startswith('/home/') else '', local_path=str(Path(run['local_root']) / run['experiment'] / run_id),
                  versions=software_versions(), command=list(sys.argv if command is None else command),
                  **(allocation or {'slurm_id': None, 'dependency': None}))
    immutable_json(attempt / 'attempt.json', record)
    record_event(attempt, 'prepared', progress={}, seconds=None, memory=None, exit_code=None)
    return attempt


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


def prepare_evaluation(attempt, evaluation_id, config):
    attempt = Path(attempt)
    root = attempt.parents[1]
    path = root / 'evaluations' / identifier(evaluation_id)
    if absolute_path(config.paths.attempt) != attempt or absolute_path(config.paths.evaluation) != path:
        raise ValueError('Evaluation configuration differs from its run/attempt/ID')
    path.mkdir(parents=True, exist_ok=False)
    record = dict(read_json(attempt / 'attempt.json'), evaluation_id=evaluation_id)
    immutable_json(path / 'evaluation.json', record)
    immutable_text(path / 'config.yaml', OmegaConf.to_yaml(config, resolve=True))
    record_event(path, 'prepared')
    return path


def complete_evaluation(path, metrics, patient_file, cohort_counts):
    path = Path(path)
    if (path / 'metrics.json').exists():
        raise FileExistsError('Evaluation is already finalized')
    if not Path(patient_file).is_file() or Path(patient_file).resolve() != (path / 'patients.csv').resolve():
        raise ValueError('Evaluation requires its own patient rows')
    immutable_json(path / 'metrics.json', dict(metrics=metrics, cohort_counts=cohort_counts))
    record_event(path, 'completed', metrics=metrics, cohort_counts=cohort_counts)


def update_index(record_roots, index, shutdown=True):
    if platform.system() != 'Darwin':
        raise RuntimeError('The experiment index has one local Mac writer')
    index = absolute_path(index, output=True)
    index.parent.mkdir(parents=True, exist_ok=True)
    with index.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = {}
        if index.exists():
            with index.open(newline='') as stream:
                reader = csv.DictReader(stream)
                if tuple(reader.fieldnames) != INDEX_FIELDS:
                    raise ValueError('Existing index schema differs')
                rows.update((row['record_id'], row) for row in reader)
        for root in record_roots:
            for manifest in sorted(Path(root).rglob('attempt.json')) + sorted(Path(root).rglob('evaluation.json')):
                metadata = read_json(manifest)
                for event_path in sorted((manifest.parent / 'events').glob('*.json')):
                    event = read_json(event_path)
                    record = dict(metadata, **event)
                    record['metrics'] = json.dumps(record.get('metrics', {}), sort_keys=True, allow_nan=False)
                    record['remote_state'] = 'unknown_shutdown' if shutdown else 'unverified'
                    row = {key: record.get(key, '') for key in INDEX_FIELDS}
                    rows[row['record_id']] = row
        with tempfile.NamedTemporaryFile(mode='w', newline='', dir=index.parent, delete=False) as stream:
            pending = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=INDEX_FIELDS)
            writer.writeheader()
            writer.writerows(sorted(rows.values(), key=lambda row: (row['timestamp'], row['record_id'])))
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(index)
    return len(rows)
