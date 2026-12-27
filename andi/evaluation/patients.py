from contextlib import contextmanager
import csv
import math
import os
from pathlib import Path
import tempfile

FIELDS = ('subject_id', 'evaluation_id', 'checkpoint_id', 'filter', 'score_method',
          'threshold_method', 'threshold', 'dice', 'dice_status', 'precision', 'recall', 'fpr', 'seconds')


def patient_record(subject, value, prediction, truth, threshold, kernel, evaluation_id, checkpoint_id):
    prediction, truth = prediction.bool(), truth.bool()
    tp = int((prediction & truth).sum())
    predicted, positives, size = int(prediction.sum()), int(truth.sum()), truth.numel()
    return dict(subject_id=subject, evaluation_id=evaluation_id, checkpoint_id=checkpoint_id,
                filter=kernel, score_method='original-cohort-normalized',
                threshold_method='yen+dilation' if threshold == 'yen' else 'fixed-sweep',
                threshold='' if threshold == 'yen' else threshold,
                dice=value if math.isfinite(value) else '',
                dice_status='defined' if math.isfinite(value) else 'undefined',
                precision=tp / predicted if predicted else '',
                recall=tp / positives if positives else '',
                fpr=(predicted - tp) / (size - positives) if size != positives else '', seconds='')


def patient_records(subject_ids, evaluation_id, checkpoint_id, threshold, kernel, dice_values, segmentation, labels):
    if len(dice_values) != len(subject_ids):
        raise ValueError('Patient score count differs from ordered subjects')
    for subject, value, prediction, truth in zip(subject_ids, dice_values, segmentation, labels):
        yield patient_record(subject, value, prediction, truth, threshold, kernel, evaluation_id, checkpoint_id)


def patient_collector(writer, subject_ids, evaluation_id, checkpoint_id):
    def collect(threshold, kernel, dice_values, segmentation, labels):
        writer.writerows(patient_records(subject_ids, evaluation_id, checkpoint_id,
                                         threshold, kernel, dice_values, segmentation, labels))
    return collect


@contextmanager
def patient_writer(path, subject_ids):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or len(set(subject_ids)) != len(subject_ids):
        raise ValueError('Patient output must be new with unique ordered subjects')
    with tempfile.NamedTemporaryFile(mode='w', newline='', dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()

        try:
            yield writer
            stream.flush()
            os.fsync(stream.fileno())
            os.link(pending, path)
        finally:
            pending.unlink()


@contextmanager
def patient_rows(path, subject_ids, evaluation_id, checkpoint_id):
    with patient_writer(path, subject_ids) as writer:
        yield patient_collector(writer, subject_ids, evaluation_id, checkpoint_id)
