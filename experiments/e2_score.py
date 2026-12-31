from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from scipy.ndimage import binary_dilation
import torch

from andi.data.brats import VOLUME_SHAPE
from andi.evaluation.author import load_author_archive
from andi.evaluation.controls import score_three_filters
from andi.evaluation.evaluate import read_score_csv
from andi.evaluation.metrics import dice
from andi.evaluation.patients import patient_record, patient_records, patient_writer
from andi.runtime.records import complete_evaluation, evaluation_execution, immutable_json
from experiments.e2_inputs import RULES, SCORE_SCALE, dilation, filter_scores, load_calibration


def threshold_method(fit, rule):
    return f'{fit}/{rule}' if fit else rule


def frozen_rows(config, maps, labels, fits, subjects=None):
    structure = dilation(config)
    evaluation_id, checkpoint_id = config.run.evaluation_id, config.experiment.checkpoint_id
    for subject, raw, truth in zip(config.run.subjects.test if subjects is None else subjects, maps, labels):
        for index, kernel in enumerate(config.experiment.kernels):
            scores = filter_scores(raw.numpy(), kernel)
            for fit, thresholds in fits.items():
                fixed, dilated = thresholds[index]
                masks = (scores > fixed, binary_dilation(scores > dilated, structure=structure))
                for threshold, rule, mask in zip((fixed, dilated), RULES, masks):
                    pred = torch.from_numpy(mask)
                    value = float(dice(pred[None], truth[None])[0])
                    row = patient_record(subject, value, pred, truth, float(threshold), kernel,
                                         evaluation_id, checkpoint_id)
                    yield row | dict(score_method=SCORE_SCALE, threshold_method=threshold_method(fit, rule))


def summarize(rows, kernels, fits):
    metrics = {}
    methods = [threshold_method(fit, rule) for fit in fits for rule in RULES]
    for kernel in kernels:
        for method in (*methods, 'yen+dilation'):
            group = [row for row in rows if row['filter'] == kernel and row['threshold_method'] == method]
            for key in ('dice', 'precision', 'recall', 'fpr'):
                defined = [float(row[key]) for row in group if row[key] != '']
                prefix = f'mf{kernel}/{method}/{key}'
                metrics[prefix] = float(np.mean(defined)) if defined else None
                metrics[f'{prefix}_n'] = len(defined)
    return metrics


def score_controls(conf, maps, labels, archive, kernels, collect):
    outputs = score_three_filters(conf, maps, labels, kernels, collect)
    for kernel, actual in outputs:
        directory = archive / f'mf{kernel}' if kernel == kernels[1] else archive
        expected = directory / actual.name
        if actual.read_bytes() != expected.read_bytes():
            raise ValueError(f'Original scorer differs from archived author baseline: {expected}')
        yield kernel, read_score_csv(conf, actual)


def score(config, evaluation, maps, labels, fits, conf):
    subjects = list(config.run.subjects.test)
    evaluation_id, checkpoint_id = config.run.evaluation_id, config.experiment.checkpoint_id
    archive = Path(config.experiment.inputs.anomaly_maps)
    kernels = config.experiment.kernels
    summaries = list(frozen_rows(config, maps, labels, fits))
    path = evaluation / 'patients.csv'
    with patient_writer(path, subjects) as writer:
        writer.writerows(summaries)

        def collect(threshold, kernel, values, predictions, truth):
            rows = list(patient_records(subjects, evaluation_id, checkpoint_id,
                                        threshold, kernel, values, predictions, truth))
            writer.writerows(rows)
            if threshold == 'yen':
                summaries.extend(rows)

        controls = dict(score_controls(conf, maps, labels, archive, kernels, collect))
    metrics = summarize(summaries, kernels, fits)
    metrics.update({f'mf{kernel}/original/{key}': value for kernel, result in controls.items()
                    for key, value in result.items()})
    complete_evaluation(evaluation, metrics, path, {role: len(ids) for role, ids in config.run.subjects.items()})
    return metrics


def replay(config, attempt):
    calibration, fits = load_calibration(config)
    conf = OmegaConf.to_container(config.evaluation, resolve=True)
    with evaluation_execution(attempt, config) as evaluation:
        immutable_json(evaluation / 'calibration.json', calibration)
        inputs = config.experiment.inputs
        _, maps, labels = load_author_archive(
            inputs.anomaly_maps, inputs.provenance, conf, config.run.subjects.test, VOLUME_SHAPE,
        )
        metrics = score(config, evaluation, torch.from_numpy(maps), torch.from_numpy(labels), fits, conf)
    return dict(metrics=metrics, evaluation=str(evaluation))
