from pathlib import Path

from omegaconf import OmegaConf

from andi.data.brats import VOLUME_SHAPE
from andi.evaluation.archive import finish_archive_replay, load_released_control, run_archive, score_archive
from andi.runtime.entrypoint import experiment_main
from experiments.e5_inputs import E5_ARCHIVE_DRAW_PROTOCOL, E5_ARCHIVE_SLICE_BATCH


def score(config, conf, evaluation, maps, labels, brains, times, subjects):
    from andi.evaluation.e5 import score_brain_only

    method = f'{config.experiment.score}/{config.experiment.variance}'

    def extra_scores(writer):
        return score_brain_only(config, conf, subjects, maps, labels, brains, times, writer, f'{method}/brain-only')

    return score_archive(
        config, conf, evaluation, maps, labels, times, subjects, prefix='cohort-normalized/',
        score_method=f'{method}/cohort-normalized', extra_scores=extra_scores if config.experiment.brain_only else None,
    )


def replay(config, attempt, shape=VOLUME_SHAPE):
    import numpy as np

    from experiments.e5_inputs import archived_cases, archived_provenance

    subjects = list(config.run.subjects.test)
    exp = config.experiment
    conf = OmegaConf.to_container(config.evaluation, resolve=True)
    brains = None
    if config.run.draw_protocol == E5_ARCHIVE_DRAW_PROTOCOL:
        provenance = archived_provenance(config)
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
    else:
        provenance, maps, labels, times = load_released_control(exp.inputs, conf, subjects, shape)

    def evaluate(evaluation):
        return score(config, conf, evaluation, maps, labels, brains, times, subjects)

    return finish_archive_replay(config, attempt, subjects, provenance, evaluate)


def run(config, overrides, allocation):
    from experiments.e5_inputs import roles_for_replay, validate_replay

    run_archive(
        config, overrides, allocation, roles=roles_for_replay(config),
        protocol=(E5_ARCHIVE_DRAW_PROTOCOL, E5_ARCHIVE_SLICE_BATCH), check=validate_replay, replay=replay,
    )


main = experiment_main('e5', run)


if __name__ == '__main__':
    main()
