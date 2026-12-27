from pathlib import Path
from tempfile import TemporaryDirectory

from andi.evaluation.evaluate import read_score_csv, score_maps
from andi.evaluation.patients import patient_records


def score_three_filters(conf, maps, labels, kernels, collect):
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
            raise ValueError('Unfiltered score changed between the two median-filter passes')
    return ((unfiltered, raw), (extra, extra_csv), (author, median))


def score_patient_cohort(conf, maps, labels, kernels, writer, subjects, times, evaluation_id, checkpoint_id,
                         *, score_method='original-cohort-normalized', on_yen=None):
    if len(times) != len(subjects):
        raise ValueError('Patient timings must match the ordered cohort')

    def collect(threshold, kernel, dice, prediction, truth):
        rows = patient_records(subjects, evaluation_id, checkpoint_id, threshold, kernel, dice, prediction, truth)
        writer.writerows(row | {'seconds': seconds, 'score_method': score_method}
                         for row, seconds in zip(rows, times))
        if threshold == 'yen' and on_yen is not None:
            on_yen(kernel, prediction)

    outputs = score_three_filters(conf, maps, labels, kernels, collect)
    return {kernel: read_score_csv(conf, path) for kernel, path in outputs}
