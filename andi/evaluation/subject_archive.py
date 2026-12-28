import math
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from andi.data.brats import unpack_mask
from andi.evaluation.archive import finish_archive_replay, score_archive
from andi.runtime.artifacts import read_json


def archived_cases(root, provenance, subjects, shape, score):
    if read_json(root.parent / 'evaluation.json') != provenance:
        raise ValueError('Node-local map manifest differs from the archived evaluation report')
    paths = [root / f'{index:04d}.npz' for index in range(len(subjects))]
    if {path.name for path in root.glob('*.npz')} != {path.name for path in paths}:
        raise ValueError('Node-local map coverage differs from the ordered test cohort')
    for subject, path in zip(subjects, paths):
        with np.load(path, allow_pickle=False) as case:
            values = case[score]
            if (case['shape'].dtype.kind not in 'iu' or
                    not np.array_equal(case['shape'], shape) or values.shape != shape or
                    values.dtype != np.float32 or not np.isfinite(values).all() or
                    (score != 'nll' and (values < 0).any())):
                raise ValueError(f'Invalid archived score shape or values for {subject}')
            labels, brain = (unpack_mask(case[key], shape) for key in ('label', 'brain'))
            seconds = case['seconds'].item()
            if not brain.any() or not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f'Invalid brain mask or timed inference record for {subject}')
            yield values, labels, brain, seconds


def score_subject_maps(config, conf, evaluation, maps, labels, brains, times, subjects, method):
    from andi.evaluation.e5 import score_brain_only

    def extra_scores(writer):
        return score_brain_only(config, conf, subjects, maps, labels, brains, times, writer, f'{method}/brain-only')

    return score_archive(
        config, conf, evaluation, maps, labels, times, subjects, prefix='cohort-normalized/',
        score_method=f'{method}/cohort-normalized', extra_scores=extra_scores if config.experiment.brain_only else None,
    )


def replay_subject_maps(config, attempt, provenance, method, shape):
    subjects = list(config.run.subjects.test)
    exp = config.experiment
    conf = OmegaConf.to_container(config.evaluation, resolve=True)
    maps = labels = brains = None
    cases = archived_cases(Path(exp.inputs.anomaly_maps), provenance['evaluation'], subjects, shape, exp.score)
    excluded = {}
    if not exp.audit_only:
        maps = np.empty((len(subjects), *shape), dtype=np.float32)
        labels = np.empty(maps.shape, dtype=bool)
        brains = np.empty(maps.shape, dtype=bool) if exp.brain_only else None
    times = []
    for index, (values, truth, brain, seconds) in enumerate(cases):
        excluded[subjects[index]] = int(np.count_nonzero(truth & ~brain))
        if not exp.audit_only:
            maps[index], labels[index] = values, truth
            if brains is not None:
                brains[index] = brain
            times.append(seconds)
    provenance['excluded_lesion_voxels'] = excluded

    def evaluate(evaluation):
        return score_subject_maps(config, conf, evaluation, maps, labels, brains, times, subjects, method)

    return finish_archive_replay(config, attempt, subjects, provenance, evaluate)
