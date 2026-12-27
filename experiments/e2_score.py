from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from omegaconf import OmegaConf
from scipy.ndimage import binary_dilation
import torch

from andi.evaluation.evaluate import read_score_csv, score_maps
from andi.evaluation.metrics import dice
from andi.evaluation.patients import patient_record, patient_records, patient_writer
from andi.runtime.records import complete_evaluation, immutable_json, prepare_evaluation, record_event
from experiments.e1_inference import SHAPE
from experiments.e2_inputs import RULES, SCORE_SCALE, dilation, filter_scores, load_calibration, load_maps


def frozen_rows(config, maps, labels, thresholds):
    structure = dilation(config)
    evaluation_id, checkpoint_id = config.run.evaluation_id, config.experiment.checkpoint_id
    for subject, raw, truth in zip(config.run.subjects.test, maps, labels):
        for kernel, (fixed, dilated) in zip(config.experiment.kernels, thresholds):
            scores = filter_scores(raw.numpy(), kernel)
            masks = (scores > fixed, binary_dilation(scores > dilated, structure=structure))
            for threshold, rule, mask in zip((fixed, dilated), RULES, masks):
                pred = torch.from_numpy(mask)
                value = float(dice(pred[None], truth[None])[0])
                row = patient_record(subject, value, pred, truth, float(threshold), kernel,
                                     evaluation_id, checkpoint_id)
                yield row | dict(score_method=SCORE_SCALE, threshold_method=rule)


def summarize(rows, kernels):
    metrics = {}
    for kernel in kernels:
        for method in (*RULES, 'yen+dilation'):
            group = [row for row in rows if row['filter'] == kernel and row['threshold_method'] == method]
            for key in ('dice', 'precision', 'recall', 'fpr'):
                defined = [float(row[key]) for row in group if row[key] != '']
                prefix = f'mf{kernel}/{method}/{key}'
                metrics[prefix] = float(np.mean(defined)) if defined else None
                metrics[f'{prefix}_n'] = len(defined)
    return metrics


def score_controls(conf, maps, labels, archive, kernels, collect):
    unfiltered, extra, author = kernels
    raw, median = Path(conf['output']), Path(conf['output_mf'])
    extra_csv = median.with_name(f'ANDi_mf{extra}.csv')
    score_maps(maps, labels, conf, patients=collect)

    def collect_extra(threshold, kernel, *values):
        if kernel != unfiltered:
            collect(threshold, kernel, *values)

    with TemporaryDirectory(dir=raw.parent) as temp:
        duplicate = Path(temp) / raw.name
        extra_conf = conf | dict(kernel_size=extra, output=str(duplicate), output_mf=str(extra_csv))
        score_maps(maps, labels, extra_conf, patients=collect_extra)
        if duplicate.read_bytes() != raw.read_bytes():
            raise ValueError('Unfiltered control differs across median-filter settings')

    archived_extra = archive / f'mf{extra}' / extra_csv.name
    outputs = ((unfiltered, raw, archive / raw.name), (extra, extra_csv, archived_extra),
               (author, median, archive / median.name))
    for kernel, actual, expected in outputs:
        if actual.read_bytes() != expected.read_bytes():
            raise ValueError(f'Original scorer differs from archived author baseline: {expected}')
        yield kernel, read_score_csv(conf, actual)


def score(config, evaluation, maps, labels, thresholds, conf):
    subjects = list(config.run.subjects.test)
    evaluation_id, checkpoint_id = config.run.evaluation_id, config.experiment.checkpoint_id
    archive = Path(config.experiment.inputs.anomaly_maps)
    kernels = config.experiment.kernels
    summaries = list(frozen_rows(config, maps, labels, thresholds))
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
    metrics = summarize(summaries, kernels)
    metrics.update({f'mf{kernel}/original/{key}': value for kernel, result in controls.items()
                    for key, value in result.items()})
    complete_evaluation(evaluation, metrics, path, {role: len(ids) for role, ids in config.run.subjects.items()})
    return metrics


def replay(config, attempt):
    calibration, thresholds = load_calibration(config)
    conf = OmegaConf.to_container(config.evaluation, resolve=True)
    evaluation = prepare_evaluation(attempt, config.run.evaluation_id, config)
    record_event(evaluation, 'running')
    try:
        immutable_json(evaluation / 'calibration.json', calibration)
        maps, labels = load_maps(config, conf, config.run.subjects.test, SHAPE)
        metrics = score(config, evaluation, torch.from_numpy(maps), torch.from_numpy(labels), thresholds, conf)
    except KeyboardInterrupt:
        record_event(evaluation, 'interrupted')
        raise
    except Exception:
        record_event(evaluation, 'failed')
        raise
    return dict(metrics=metrics, evaluation=str(evaluation))
