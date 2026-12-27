import resource
import sys
from time import perf_counter

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode
from omegaconf import OmegaConf

from andi.runtime.allocation import require_allocation
from andi.runtime.configuration import validate
from andi.runtime.records import (
    complete_evaluation, immutable_json, prepare_evaluation, prepare_run, record_event, resolve_source,
)


def replay(config, attempt, subjects):
    from experiments.e1_inference import SHAPE
    from experiments.e4_inputs import load_replay_inputs

    conf = OmegaConf.to_container(config.evaluation, resolve=True)
    provenance, maps, labels, times = load_replay_inputs(config, conf, subjects, SHAPE)
    immutable_json(attempt / 'input-provenance.json', provenance)
    if config.experiment.audit_only:
        return {'progress': {'verified_cases': len(subjects)}}
    evaluation = prepare_evaluation(attempt, config.run.evaluation_id, config)
    record_event(evaluation, 'running')
    try:
        metrics = score(config, conf, evaluation, maps, labels, times, subjects)
    except KeyboardInterrupt:
        record_event(evaluation, 'interrupted')
        raise
    except Exception:
        record_event(evaluation, 'failed')
        raise
    return {'metrics': metrics, 'evaluation': str(evaluation), 'progress': {'scored_cases': len(subjects)}}


def score(config, conf, evaluation, maps, labels, times, subjects):
    import torch

    from andi.evaluation.controls import score_three_filters
    from andi.evaluation.evaluate import read_score_csv
    from andi.evaluation.patients import patient_records, patient_writer

    patients = evaluation / 'patients.csv'
    with patient_writer(patients, subjects) as writer:
        def collect(threshold, kernel, dice, prediction, truth):
            rows = patient_records(subjects, config.run.evaluation_id, config.experiment.checkpoint.id,
                                   threshold, kernel, dice, prediction, truth)
            writer.writerows(row | {'seconds': seconds} for row, seconds in zip(rows, times))

        outputs = score_three_filters(conf, torch.from_numpy(maps), torch.from_numpy(labels),
                                      config.experiment.kernels, collect)
    metrics = {f'mf{kernel}/{key}': value for kernel, path in outputs
               for key, value in read_score_csv(conf, path).items()}
    complete_evaluation(evaluation, metrics, patients, {'test': len(subjects)})
    return metrics


def execute(config, attempt, subjects):
    started = perf_counter()
    record_event(attempt, 'running')
    status, exit_code, outcome = 'failed', 1, {}
    try:
        outcome = replay(config, attempt, subjects)
        status, exit_code = 'completed', 0
    except KeyboardInterrupt:
        status, exit_code = 'interrupted', 130
        raise
    finally:
        record_event(attempt, status, seconds=perf_counter() - started, exit_code=exit_code,
                     memory={'max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}, **outcome)


def run(config, overrides, allocation):
    from experiments.e4_inputs import ordered_test, validate_replay

    subjects = ordered_test(config)
    roles = {'test': subjects}
    if config.run.subjects and config.run.subjects != roles:
        raise ValueError('Configured subject roles differ from the ordered author test split')
    config.run.subjects = roles
    config = validate(config)
    validate_replay(config)
    source, patch = resolve_source(config, None, '')
    if source['dirty'] or patch:
        raise ValueError('Deploy a reviewed clean revision')
    command = [sys.executable, '-u', '-m', 'experiments.e4', *sys.argv[1:]]
    attempt = prepare_run(config, overrides, source=source, allocation=allocation, command=command)
    execute(config, attempt, subjects)


@hydra.main(version_base='1.3', config_path='../conf', config_name='e4')
def main(config):
    hydra_config = HydraConfig.get()
    if hydra_config.mode != RunMode.RUN or hydra_config.job.chdir:
        raise ValueError('E4 requires a single run without a working-directory change')
    allocation = require_allocation()
    run(config, hydra_config.overrides.task, allocation)


if __name__ == '__main__':
    main()
