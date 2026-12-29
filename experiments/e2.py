from andi.runtime.configuration import validate, validate_author_evaluation
from andi.runtime.entrypoint import experiment_main, freeze_subject_roles
from andi.runtime.records import attempt_execution, prepare_experiment_attempt


def validate_e2(config):
    action = config.experiment.action
    if action not in ('inference', 'replay') or config.run.experiment != 'e2':
        raise ValueError('Select E2 inference or replay')
    expected_split = config.data.validation_split if action == 'inference' else config.data.test_split
    if config.evaluation.path_to_csv != expected_split:
        raise ValueError(f'E2 {action} requires its author split')
    validate_author_evaluation(config, allow_worker_override=True)
    if action == 'replay' and config.experiment.preflight:
        raise ValueError('Preflight thresholds cannot be used for test replay')


def run(config, overrides, allocation):
    from experiments.e2_inputs import subject_roles, validate_stage_inputs

    freeze_subject_roles(config, subject_roles(config))
    config = validate(config)
    validate_e2(config)
    validate_stage_inputs(config)
    attempt = prepare_experiment_attempt(config, overrides, allocation)
    with attempt_execution(attempt) as outcome:
        if config.experiment.action == 'inference':
            from experiments.e2_calibration import calibrate as action
        else:
            from experiments.e2_score import replay as action
        outcome.update(action(config, attempt))


main = experiment_main('e2', run)


if __name__ == '__main__':
    main()
