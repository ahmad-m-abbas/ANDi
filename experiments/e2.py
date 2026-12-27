import csv
from pathlib import Path
import re
import resource
import sys
from time import perf_counter

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode
from omegaconf import OmegaConf

from andi.runtime.allocation import require_allocation
from andi.runtime.configuration import SOURCE, absolute_path, validate
from andi.runtime.records import prepare_run, record_event, resolve_source


CHECKPOINT = '/home/s92aabba/ANDi/pyramid/232_ema_ckpt.pt'
CHECKPOINT_ID = 'released-ema-232'
SCALE = 'raw-gmean-max-before-cohort-normalization'
KERNELS = (0, 3, 5)


def ordered_ids(path, count):
    with open(path, newline='') as stream:
        ids = [row['BraTS21ID'] for row in csv.DictReader(stream)]
    if len(ids) != count or len(set(ids)) != count or any(not re.fullmatch(r'BraTS2021_[0-9]{5}', item) for item in ids):
        raise ValueError(f'Unexpected ordered split: {path}')
    return ids


def author_ids(configured, filename, count):
    path = absolute_path(configured)
    author = SOURCE / 'splits/BraTS21' / filename
    ids = ordered_ids(path, count)
    if path != author and ids != ordered_ids(author, count):
        raise ValueError(f'Split differs from the original author order: {path}')
    return ids


def subject_roles(config):
    import numpy as np

    development = author_ids(config.data.validation_split, 'scans_val.csv', 62)
    test = author_ids(config.data.test_split, 'scans_test.csv', 251)
    if set(development).intersection(test):
        raise ValueError('Development and test cohorts overlap')
    holdout = set(np.random.default_rng(config.experiment.holdout_seed).permutation(sorted(development))[::5])
    calibration = [subject for subject in development if subject not in holdout]
    validation = [subject for subject in development if subject in holdout]
    if config.experiment.preflight:
        calibration, validation = calibration[:1], validation[:1]
    return dict(calibration=calibration, validation=validation,
                test=test)


def validate_e2(config):
    action = config.experiment.action
    if action not in ('inference', 'replay') or config.run.experiment != 'e2':
        raise ValueError('Select E2 inference or replay')
    expected_split = config.data.validation_split if action == 'inference' else config.data.test_split
    if config.evaluation.path_to_csv != expected_split:
        raise ValueError(f'E2 {action} requires its author split')
    if (Path(config.evaluation.output).name, Path(config.evaluation.output_mf).name) != ('ANDi.csv', 'ANDi_mf.csv'):
        raise ValueError('E2 preserves the original control CSV names')
    if config.run.checkpoint_role != 'released-ema' or config.evaluation.model != CHECKPOINT:
        raise ValueError('E2 requires the pinned released EMA')
    author = OmegaConf.load(SOURCE / 'conf/eval.yml')
    scientific = set(author) - {'dataset_path', 'path_to_csv', 'model', 'workers', 'output', 'output_mf'}
    if any(config.evaluation[key] != author[key] for key in scientific):
        raise ValueError('E2 requires unchanged author inference and scoring settings')
    if config.trainer.backend != 'reference' or config.experiment.holdout_seed != 73:
        raise ValueError('E2 uses the reference backend and the archived development split seed')
    if action == 'replay' and config.experiment.preflight:
        raise ValueError('Preflight thresholds cannot be used for test replay')
    key = 'templates' if action == 'inference' else 'calibration'
    value = config.experiment.inputs[key]
    if not value:
        raise ValueError(f'E2 requires {key}')
    path = absolute_path(value)
    if not (path.is_dir() if action == 'inference' else path.is_file()):
        raise FileNotFoundError(path)


def run(config, overrides, allocation):
    roles = subject_roles(config)
    if config.run.subjects and config.run.subjects != roles:
        raise ValueError('Configured subject roles differ from the frozen ordered roles')
    config.run.subjects = roles
    config = validate(config)
    validate_e2(config)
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
