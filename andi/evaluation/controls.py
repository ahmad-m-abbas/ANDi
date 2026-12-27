from pathlib import Path
from tempfile import TemporaryDirectory

from andi.evaluation.evaluate import score_maps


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
