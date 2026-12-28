from andi.data.brats import VOLUME_SHAPE
from andi.evaluation.archive import run_archive
from andi.evaluation.subject_archive import replay_subject_maps
from andi.runtime.entrypoint import experiment_main
from experiments.e6_inputs import PROTOCOL, SLICE_BATCH, archived_provenance, subject_roles, validate_replay


def replay(config, attempt):
    return replay_subject_maps(config, attempt, archived_provenance(config), 'original', VOLUME_SHAPE)


def run(config, overrides, allocation):
    run_archive(config, overrides, allocation, roles=subject_roles(config), protocol=(PROTOCOL, SLICE_BATCH),
                check=validate_replay, replay=replay)


main = experiment_main('e6', run)


if __name__ == '__main__':
    main()
