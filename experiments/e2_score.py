from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from omegaconf import OmegaConf
from scipy.ndimage import binary_dilation, median_filter
import torch

from andi.evaluation.evaluate import read_score_csv, score_maps
from andi.evaluation.metrics import dice
from andi.evaluation.patients import patient_record, patient_rows
from andi.runtime.artifacts import read_json
from andi.runtime.records import complete_evaluation, immutable_json, prepare_evaluation, record_event
from experiments.e1_inference import SHAPE
from experiments.e2 import CHECKPOINT_ID, KERNELS, SCALE
from experiments.e2_calibration import DILATION, THRESHOLDS, calibration_identity


REFERENCE_FIELDS = ('batch_size', 'size_splits', 'seed', 'start', 'stop', 'gmean', 'max', 'model',
                    'size', 'channels', 'noise_steps', 'beta_start', 'beta_end', 'pyramid', 'simplex', 'discount')


def load_calibration(config):
    path = Path(config.experiment.inputs.calibration)
    record = read_json(path)
    if path.name != 'calibration.json' or path.parent.name != record.get('run_id'):
        raise ValueError('Select the immutable calibration artifact from its producing run')
    events = path.parent.glob('attempts/*/events/*.json')
    if not any(event['status'] == 'completed' and event.get('calibration') == str(path)
               for event in map(read_json, events)):
        raise ValueError('Calibration run has no completed attempt for this artifact')
    identity = calibration_identity(config)
    if any(record.get(key) != value for key, value in identity.items()):
        raise ValueError('Frozen calibration uses a different cohort, score scale or protocol')
    thresholds = np.asarray(record['thresholds'], dtype=np.float32)
    if thresholds.shape != (len(KERNELS), 2) or not np.isin(thresholds, THRESHOLDS).all():
        raise ValueError('Frozen thresholds differ from the calibration grid')
    if record.get('threshold_grid') != THRESHOLDS.tolist():
        raise ValueError('Frozen calibration grid differs')
    return record, thresholds


def load_maps(config, conf, subjects):
    root = Path(config.experiment.inputs.anomaly_maps)
    reference = Path(config.experiment.inputs.provenance)
    if reference.resolve() != (root / 'run.json').resolve():
        raise ValueError('Use the run record associated with the author baseline archive')
    run = read_json(reference)
    validated = read_json(root / 'full-output-validation.json')
    if (run['status'] != 'completed' or run['subjects'] != list(subjects)
            or run['checkpoint'] != conf['model'] or validated['status'] != 'passed'
            or not validated['subject_order_matches_original_test_split']
            or any(run['config'][key] != conf[key] for key in REFERENCE_FIELDS)):
        raise ValueError('Baseline is incompatible with E2 author-protocol replay')
    maps = np.load(root / 'anomaly_maps.npy', mmap_mode='c', allow_pickle=False)
    labels = np.load(root / 'labels.npy', mmap_mode='c', allow_pickle=False)
    shape = (len(subjects), *SHAPE)
    if (maps.shape != shape or labels.shape != shape or maps.dtype != np.float32 or labels.dtype != bool
            or not all(np.isfinite(volume).all() for volume in maps)):
        raise ValueError('Invalid archived raw maps or labels')
    return torch.from_numpy(maps), torch.from_numpy(labels)


def frozen_rows(maps, labels, subjects, thresholds, evaluation_id):
    for subject, raw, truth in zip(subjects, maps, labels):
        for kernel, (fixed, dilated) in zip(KERNELS, thresholds):
            scores = median_filter(raw.numpy(), size=kernel) if kernel else raw.numpy()
            predictions = (scores > fixed, binary_dilation(scores > dilated, structure=DILATION))
            for threshold, rule, prediction in zip((fixed, dilated), ('frozen-raw', 'frozen-raw+dilation'), predictions):
                pred = torch.from_numpy(prediction)
                value = float(dice(pred[None], truth[None])[0])
                row = patient_record(subject, value, pred, truth, float(threshold), kernel,
                                     evaluation_id, CHECKPOINT_ID)
                yield row | dict(score_method=SCALE, threshold_method=rule)


def summarize(rows):
    metrics = {}
    for kernel in KERNELS:
        for method in ('frozen-raw', 'frozen-raw+dilation', 'yen+dilation'):
            group = [row for row in rows if row['filter'] == kernel and row['threshold_method'] == method]
            for key in ('dice', 'precision', 'recall', 'fpr'):
                defined = [float(row[key]) for row in group if row[key] != '']
                prefix = f'mf{kernel}/{method}/{key}'
                metrics[prefix] = float(np.mean(defined)) if defined else None
                metrics[f'{prefix}_n'] = len(defined)
    return metrics


def score(config, evaluation, maps, labels, thresholds):
    subjects = list(config.run.subjects.test)
    evaluation_id = config.run.evaluation_id
    conf = OmegaConf.to_container(config.evaluation, resolve=True)
    raw_csv, mf5_csv = Path(conf['output']), Path(conf['output_mf'])
    mf3_csv = mf5_csv.with_name('ANDi_mf3.csv')
    archive = Path(config.experiment.inputs.anomaly_maps)
    summaries = list(frozen_rows(maps, labels, subjects, thresholds, evaluation_id))
    patient_path = evaluation / 'patients.csv'
    with patient_rows(patient_path, subjects, evaluation_id, CHECKPOINT_ID, extra_rows=summaries) as collect:
        def collect_rows(threshold, kernel, values, predictions, truth):
            collect(threshold, kernel, values, predictions, truth)
            if threshold == 'yen':
                summaries.extend(patient_record(subject, value, pred, label, threshold, kernel, evaluation_id,
                                                CHECKPOINT_ID)
                                 for subject, value, pred, label in zip(subjects, values, predictions, truth))

        score_maps(maps, labels, conf, patients=collect_rows)
        with TemporaryDirectory(dir=raw_csv.parent) as temp:
            duplicate = Path(temp) / 'ANDi.csv'
            score_maps(maps, labels, conf | dict(kernel_size=3, output=str(duplicate), output_mf=str(mf3_csv)),
                       patients=lambda threshold, kernel, *args: collect_rows(threshold, kernel, *args) if kernel else None)
            if duplicate.read_bytes() != raw_csv.read_bytes():
                raise ValueError('Unfiltered control differs across median-filter settings')
        for actual, expected in ((raw_csv, archive / 'ANDi.csv'), (mf5_csv, archive / 'ANDi_mf.csv'),
                                 (mf3_csv, archive / 'mf3/ANDi_mf3.csv')):
            if actual.read_bytes() != expected.read_bytes():
                raise ValueError(f'Original scorer differs from archived author baseline: {expected}')
    metrics = summarize(summaries)
    for kernel, path in zip(KERNELS, (raw_csv, mf3_csv, mf5_csv)):
        metrics.update({f'mf{kernel}/original/{key}': value for key, value in read_score_csv(conf, path).items()})
    complete_evaluation(evaluation, metrics, patient_path,
                        {role: len(ids) for role, ids in config.run.subjects.items()})
    return metrics


def replay(config, attempt):
    calibration, thresholds = load_calibration(config)
    conf = OmegaConf.to_container(config.evaluation, resolve=True)
    evaluation = prepare_evaluation(attempt, config.run.evaluation_id, config)
    record_event(evaluation, 'running')
    try:
        immutable_json(evaluation / 'calibration.json', calibration)
        maps, labels = load_maps(config, conf, config.run.subjects.test)
        metrics = score(config, evaluation, maps, labels, thresholds)
    except KeyboardInterrupt:
        record_event(evaluation, 'interrupted')
        raise
    except Exception:
        record_event(evaluation, 'failed')
        raise
    return dict(metrics=metrics, evaluation=str(evaluation))
