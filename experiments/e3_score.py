from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from andi.evaluation.controls import score_three_filters
from andi.evaluation.evaluate import read_score_csv
from andi.evaluation.patients import patient_records, patient_writer
from andi.runtime.records import complete_evaluation, immutable_json, prepare_evaluation, record_event
from experiments.e1_inference import SHAPE
from experiments.e3_inputs import METHODS, stage_root, upstream
from experiments.e3_maps import verify_map
from experiments.e3_reference import read_fit


def read_cohort(paths, method, shape):
    cohort = (len(paths), *shape)
    maps, labels, normal = np.empty(cohort, np.float32), np.empty(cohort, bool), np.empty(cohort, bool)
    times = []
    for row, path in enumerate(paths):
        scores, label, brain, seconds = verify_map(path, method, shape)
        maps[row], labels[row], normal[row] = scores[method], label, brain & ~label
        times.append(seconds)
    return torch.from_numpy(maps), torch.from_numpy(labels), torch.from_numpy(normal), times


def score_method(config, conf, writer, subjects, method, paths, shape):
    maps, labels, normal, times = read_cohort(paths, method, shape)
    rates = {}
    counts = normal.flatten(1).sum(dim=1).tolist()

    def collect(threshold, kernel, dice, prediction, truth):
        rows = patient_records(subjects, config.run.evaluation_id, config.experiment.checkpoint_id,
                               threshold, kernel, dice, prediction, truth)
        writer.writerows(row | dict(score_method=method, seconds=seconds) for row, seconds in zip(rows, times))
        if threshold == 'yen':
            fps = (prediction.bool() & normal).flatten(1).sum(dim=1).tolist()
            rates[kernel] = [fp / count for fp, count in zip(fps, counts) if count]

    outputs = score_three_filters(conf, maps, labels, config.experiment.kernels, collect)
    return summarize(conf, method, rates, outputs)


def summarize(conf, method, rates, outputs):
    metrics = {}
    for kernel, path in outputs:
        group = rates[kernel]
        scores = read_score_csv(conf, path) | dict(nonlesion_fpr=float(np.mean(group)) if group else None,
                                                   nonlesion_fpr_n=len(group))
        metrics.update({f'{method}/mf{kernel}/{key}': value for key, value in scores.items()})
    return metrics


def score(config, evaluation, sources, subjects, shape=SHAPE):
    base = OmegaConf.to_container(config.evaluation, resolve=True)
    metrics = {}
    patients = evaluation / 'patients.csv'
    with patient_writer(patients, subjects) as writer:
        for method in METHODS:
            conf = base.copy()
            if method != 'baseline':
                directory = evaluation / 'original-csv-outputs' / method
                directory.mkdir()
                for key in ('output', 'output_mf'):
                    conf[key] = str(directory / Path(base[key]).name)
            metrics.update(score_method(config, conf, writer, subjects, method, sources, shape))
    roles = {role: len(ids) for role, ids in config.run.subjects.items()}
    complete_evaluation(evaluation, metrics, patients, roles | {'evaluated': len(subjects)})
    return metrics


def replay(config, attempt):
    parent = stage_root(config, config.experiment.inputs.parent_run)
    subjects = list(config.run.subjects[config.experiment.cohort])
    artifact, provenance = upstream(config, parent, 'maps', subjects)
    fit_record, _ = read_fit(config, stage_root(config, provenance['fit_run']))
    if fit_record != provenance['fit'] or fit_record['sample_provenance']['cuda'] != provenance['cuda']:
        raise ValueError('Map artifact fit/backend provenance differs from the frozen reference')
    evaluation = prepare_evaluation(attempt, config.run.evaluation_id, config)
    record_event(evaluation, 'running')
    try:
        immutable_json(evaluation / 'map-provenance.json', provenance)
        metrics = score(config, evaluation, [artifact / f'{subject}.npz' for subject in subjects], subjects)
    except KeyboardInterrupt:
        record_event(evaluation, 'interrupted')
        raise
    except Exception:
        record_event(evaluation, 'failed')
        raise
    return dict(metrics=metrics, evaluation=str(evaluation))
