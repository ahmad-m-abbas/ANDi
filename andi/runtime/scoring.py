from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation, generate_binary_structure, median_filter
from skimage.filters import threshold_yen

from andi.evaluation.metrics import pooled_average_precision
from andi.runtime.records import write_json


def normalized(volume, low, high):
    return ((torch.from_numpy(volume.copy()) - low) / (high - low)).numpy()


def score(directory, manifest):
    directory = Path(directory)
    records = manifest["artifacts"]
    scratch = Path(manifest["scratch"])
    results = {}
    for kernel in (0, 3, 5):
        maps, labels = [], []
        for record in records:
            path = scratch / record["file"]
            with np.load(path, allow_pickle=False) as data:
                volume, truth = data["anomaly_map"], data["label"]
            if volume.shape != (128, 128, 155) or truth.shape != volume.shape or not np.isfinite(volume).all():
                raise ValueError(f"Invalid anomaly map or label: {path}")
            maps.append(median_filter(volume, size=kernel) if kernel else volume)
            labels.append(truth)
        low = min(float(x.min()) for x in maps)
        high = max(float(x.max()) for x in maps)
        if high <= low:
            raise ValueError("Constant score field")
        maps = [normalized(x, low, high) for x in maps]
        ap = pooled_average_precision([torch.from_numpy(x) for x in maps], [torch.from_numpy(x) for x in labels])
        patient_dice = []
        for volume, truth in zip(maps, labels):
            predicted = binary_dilation(volume > threshold_yen(volume), structure=generate_binary_structure(3, 1))
            numerator = np.float32(2 * np.count_nonzero(predicted & truth))
            denominator = np.float32(np.count_nonzero(predicted) + np.count_nonzero(truth))
            patient_dice.append(float(numerator / denominator) if denominator else 0.0)
        results[str(kernel)] = dict(auprc=ap, mean_patient_yen_dice=float(np.mean(patient_dice)), patient_dice=patient_dice)
    report = dict(metrics=results, subjects=manifest["subjects"], protocol=manifest["protocol"],
                  checkpoint=manifest["config"]["checkpoint"],
                  scoring="original all-voxel; global min-max per filter; Yen plus rank3/connectivity1 dilation",
                  test_role="previously analyzed reproducibility/exploratory cohort")
    report_path = directory / "results.json"
    if report_path.exists():
        import json
        if json.loads(report_path.read_text()) != report:
            raise ValueError("Replay differs from immutable results; use a new run identity")
    else:
        write_json(report_path, report)
    return report
