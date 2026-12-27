import fcntl
import resource
import sys
from time import perf_counter

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode

from andi.runtime.allocation import require_allocation
from andi.runtime.configuration import absolute_path, validate
from andi.runtime.records import prepare_run, record_event, resolve_source


def run(config, overrides, allocation):
    from experiments.e3_inputs import ordered_roles, stage_root, validate_stage

    roles = ordered_roles(config)
    if config.run.subjects and config.run.subjects != roles:
        raise ValueError('Configured subject roles differ from the frozen E3 design')
    config.run.subjects = roles
    validate_stage(config)
    if config.experiment.action == 'replay':
        parent = stage_root(config, config.experiment.inputs.parent_run)
        resolve_parent_inputs(config, parent)
    config = validate(config)
    if config.experiment.stage == 'fit' and not absolute_path(config.evaluation.dataset_path).is_dir():
        raise FileNotFoundError(config.evaluation.dataset_path)
    source, patch = resolve_source(config, None, '')
    if source['dirty'] or patch:
        raise ValueError('Deploy a reviewed clean revision')
    command = [sys.executable, '-u', '-m', 'experiments.e3', *sys.argv[1:]]
    attempt = prepare_run(config, overrides, source=source, allocation=allocation, command=command)
    execute(config, attempt)


def resolve_parent_inputs(config, parent):
    artifact = parent / 'artifacts'
    inputs = config.experiment.inputs
    for key, path in (('anomaly_maps', artifact), ('provenance', artifact / 'manifest.json')):
        if inputs[key] not in (None, str(path)):
            raise ValueError(f'{key} differs from the configured parent E3 run')
        inputs[key] = str(path)


def dispatch(config, attempt):
    stage = config.experiment.stage
    if stage in ('sample', 'maps'):
        from experiments.e3_maps import generate

        return generate(config, attempt)
    if stage == 'fit':
        from experiments.e3_reference import fit

        return fit(config, attempt)
    from experiments.e3_score import replay

    return replay(config, attempt)


def execute(config, attempt):
    started = perf_counter()
    record_event(attempt, 'running')
    status, exit_code, outcome = 'failed', 1, {}
    try:
        with (attempt.parents[1] / 'execution.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            outcome = dispatch(config, attempt)
        status, exit_code = 'completed', 0
    except KeyboardInterrupt:
        status, exit_code = 'interrupted', 130
        raise
    finally:
        record_event(attempt, status, seconds=perf_counter() - started, exit_code=exit_code,
                     memory={'max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}, **outcome)


@hydra.main(version_base='1.3', config_path='../conf', config_name='e3')
def main(config):
    hydra_config = HydraConfig.get()
    if hydra_config.mode != RunMode.RUN or hydra_config.job.chdir:
        raise ValueError('E3 requires a single run without a working-directory change')
    allocation = require_allocation()
    run(config, hydra_config.overrides.task, allocation)


if __name__ == '__main__':
    main()
