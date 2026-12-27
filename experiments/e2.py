from pathlib import Path
import resource
import sys
from time import perf_counter

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode
from omegaconf import OmegaConf

from andi.runtime.allocation import require_allocation
from andi.runtime.configuration import SOURCE, validate
from andi.runtime.records import prepare_run, record_event, resolve_source


def validate_e2(config):
    action = config.experiment.action
    if action not in ('inference', 'replay') or config.run.experiment != 'e2':
        raise ValueError('Select E2 inference or replay')
    expected_split = config.data.validation_split if action == 'inference' else config.data.test_split
    if config.evaluation.path_to_csv != expected_split:
        raise ValueError(f'E2 {action} requires its author split')
    csv_names = tuple(Path(config.evaluation[key]).name for key in ('output', 'output_mf'))
    if csv_names != ('ANDi.csv', 'ANDi_mf.csv'):
        raise ValueError('E2 preserves the original control CSV names')
    released = OmegaConf.load(SOURCE / 'conf/data/brats21.yaml').checkpoint
    if config.run.checkpoint_role != 'released-ema' or config.evaluation.model != released:
        raise ValueError('E2 requires the pinned released EMA')
    author = OmegaConf.load(SOURCE / 'conf/eval.yml')
    paths_and_workers = {'dataset_path', 'path_to_csv', 'model', 'workers', 'output', 'output_mf'}
    changes = [key for key in author if key not in paths_and_workers and config.evaluation[key] != author[key]]
    if changes:
        raise ValueError(f'E2 requires unchanged author settings: {", ".join(changes)}')
    if config.trainer.backend != 'reference':
        raise ValueError('E2 uses the reference backend')
    if action == 'replay' and config.experiment.preflight:
        raise ValueError('Preflight thresholds cannot be used for test replay')


def run(config, overrides, allocation):
    from experiments.e2_inputs import subject_roles, validate_stage_inputs

    roles = subject_roles(config)
    if config.run.subjects and config.run.subjects != roles:
        raise ValueError('Configured subject roles differ from the frozen ordered roles')
    config.run.subjects = roles
    config = validate(config)
    validate_e2(config)
    validate_stage_inputs(config)
    source, patch = resolve_source(config, None, '')
    if source['dirty'] or patch:
        raise ValueError('Deploy a reviewed clean revision')
    attempt = prepare_run(config, overrides, source=source, allocation=allocation,
                          command=[sys.executable, '-u', '-m', 'experiments.e2', *sys.argv[1:]])
    execute(config, attempt)


def execute(config, attempt):
    started = perf_counter()
    record_event(attempt, 'running')
    status, exit_code = 'failed', 1
    outcome = {}
    try:
        if config.experiment.action == 'inference':
            from experiments.e2_calibration import calibrate

            outcome = calibrate(config, attempt)
        else:
            from experiments.e2_score import replay

            outcome = replay(config, attempt)
        status, exit_code = 'completed', 0
    except KeyboardInterrupt:
        status, exit_code = 'interrupted', 130
        raise
    finally:
        record_event(attempt, status, seconds=perf_counter() - started, exit_code=exit_code,
                     memory={'max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}, **outcome)


@hydra.main(version_base='1.3', config_path='../conf', config_name='e2')
def main(config):
    hydra_config = HydraConfig.get()
    if hydra_config.mode != RunMode.RUN or hydra_config.job.chdir:
        raise ValueError('E2 requires a single run without a working-directory change')
    allocation = require_allocation()
    run(config, hydra_config.overrides.task, allocation)


if __name__ == '__main__':
    main()
