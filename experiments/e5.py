from omegaconf import OmegaConf

from andi.data.brats import VOLUME_SHAPE
from andi.evaluation.archive import finish_archive_replay, load_released_control, run_archive
from andi.evaluation.subject_archive import replay_subject_maps, score_subject_maps
from andi.runtime.entrypoint import experiment_main
from experiments.e5_inputs import E5_ARCHIVE_DRAW_PROTOCOL, E5_ARCHIVE_SLICE_BATCH


def score(config, conf, evaluation, maps, labels, brains, times, subjects):
    method = f'{config.experiment.score}/{config.experiment.variance}'
    return score_subject_maps(config, conf, evaluation, maps, labels, brains, times, subjects, method)


def replay(config, attempt, shape=VOLUME_SHAPE):
    from experiments.e5_inputs import archived_provenance

    exp = config.experiment
    method = f'{exp.score}/{exp.variance}'
    if config.run.draw_protocol == E5_ARCHIVE_DRAW_PROTOCOL:
        return replay_subject_maps(config, attempt, archived_provenance(config), method, shape)
    subjects = list(config.run.subjects.test)
    conf = OmegaConf.to_container(config.evaluation, resolve=True)
    provenance, maps, labels, times = load_released_control(exp.inputs, conf, subjects, shape)

    def evaluate(evaluation):
        return score(config, conf, evaluation, maps, labels, None, times, subjects)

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
