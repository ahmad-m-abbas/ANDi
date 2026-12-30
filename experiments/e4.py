from omegaconf import OmegaConf

from andi.data.brats import VOLUME_SHAPE
from andi.evaluation.archive import finish_archive_replay, run_archive, score_archive as score
from andi.runtime.entrypoint import experiment_main


def replay(config, attempt):
    from experiments.e4_inputs import load_replay_inputs

    subjects = list(config.run.subjects.test)
    conf = OmegaConf.to_container(config.evaluation, resolve=True)
    provenance, maps, labels, times = load_replay_inputs(config, conf, subjects, VOLUME_SHAPE)

    def score_archive(evaluation):
        return score(config, conf, evaluation, maps, labels, times, subjects)

    return finish_archive_replay(config, attempt, subjects, provenance, score_archive)


def run(config, overrides, allocation):
    from experiments.e4_inputs import LEGACY_PROTOCOL, LEGACY_SLICE_BATCH, ordered_test, validate_replay

    run_archive(
        config, overrides, allocation, roles={'test': ordered_test(config)},
        protocol=(LEGACY_PROTOCOL, LEGACY_SLICE_BATCH), check=validate_replay, replay=replay,
    )


main = experiment_main('e4', run)


if __name__ == '__main__':
    main()
