import re

from andi.evaluation.author import load_author_archive
from andi.runtime.configuration import validate
from andi.runtime.entrypoint import freeze_subject_roles
from andi.runtime.records import (
    complete_evaluation, evaluation_execution, immutable_json, prepare_experiment_attempt, validated_attempt,
)


def run_archive(config, overrides, allocation, *, roles, protocol, check, replay):
    freeze_subject_roles(config, roles)
    config = validate(config, check_inputs=False, archive_protocol=protocol)
    check(config)
    attempt = prepare_experiment_attempt(config, overrides, allocation)
    with validated_attempt(config, attempt) as outcome:
        outcome.update(replay(config, attempt))


def load_released_control(inputs, conf, subjects, shape):
    archive = load_author_archive(inputs.anomaly_maps, inputs.provenance, conf, subjects, shape)
    return (*archive, [''] * len(subjects))


def finish_archive_replay(config, attempt, subjects, provenance, score):
    immutable_json(attempt / 'input-provenance.json', provenance)
    if config.experiment.audit_only:
        return {'progress': {'verified_cases': len(subjects)}}

    with evaluation_execution(attempt, config) as evaluation:
        metrics = score(evaluation)
    return dict(metrics=metrics, evaluation=str(evaluation), progress={'scored_cases': len(subjects)})


def score_archive(config, conf, evaluation, maps, labels, times, subjects, *,
                  prefix='', score_method='original-cohort-normalized', extra_scores=None):
    import torch

    from andi.evaluation.controls import score_patient_cohort
    from andi.evaluation.patients import patient_writer

    experiment = config.experiment
    patients = evaluation / 'patients.csv'
    with patient_writer(patients, subjects) as writer:
        scores = score_patient_cohort(
            conf, torch.from_numpy(maps), torch.from_numpy(labels), experiment.kernels, writer,
            subjects, times, config.run.evaluation_id, experiment.checkpoint.id, score_method=score_method,
        )
        metrics = {f'{prefix}mf{kernel}/{key}': value for kernel, summary in scores.items()
                   for key, value in summary.items()}
        if extra_scores is not None:
            metrics.update(extra_scores(writer))
    complete_evaluation(evaluation, metrics, patients, {'test': len(subjects)})
    return metrics


def valid_checkpoint_digest(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None
