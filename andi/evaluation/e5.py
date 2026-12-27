import numpy as np
from scipy.ndimage import binary_dilation, generate_binary_structure, median_filter
from skimage.filters import threshold_yen
from sklearn.metrics import average_precision_score


def score_brain_only(config, conf, subjects, maps, labels, brains, times, writer, score_method):
    dilation = generate_binary_structure(conf['rank'], conf['connectivity'])
    pooled_truth = np.concatenate([truth[brain] for truth, brain in zip(labels, brains)])
    metrics = {}
    for kernel in config.experiment.kernels:
        values, dice, fpr = [], [], []
        for subject, scores, truth, brain, seconds in zip(subjects, maps, labels, brains, times):
            filtered = median_filter(scores, size=kernel) if kernel else scores
            foreground, target = filtered[brain], truth[brain]
            threshold = float(threshold_yen(foreground))
            prediction = binary_dilation((filtered > threshold) & brain, structure=dilation)[brain]
            tp = int(np.count_nonzero(prediction & target))
            positives, predicted = int(target.sum()), int(prediction.sum())
            negatives = len(target) - positives
            value = (2 * tp / (positives + predicted)) if positives + predicted else 1.0
            false_positive_rate = (predicted - tp) / negatives if negatives else None
            values.append(foreground)
            dice.append(value)
            if false_positive_rate is not None:
                fpr.append(false_positive_rate)
            writer.writerow(dict(subject_id=subject, evaluation_id=config.run.evaluation_id,
                                 checkpoint_id=config.experiment.checkpoint.id, filter=kernel,
                                 score_method=score_method, threshold_method='yen+dilation-brain-only',
                                 threshold=threshold, dice=value, dice_status='defined', seconds=seconds,
                                 precision=tp / predicted if predicted else '',
                                 recall=tp / positives if positives else '', fpr=false_positive_rate))
        prefix = f'brain-only/mf{kernel}'
        metrics[f'{prefix}/auprc'] = float(average_precision_score(pooled_truth, np.concatenate(values)))
        metrics[f'{prefix}/dice'] = float(np.mean(dice))
        metrics[f'{prefix}/nonlesion_brain_fpr'] = float(np.mean(fpr)) if fpr else None
    return metrics
