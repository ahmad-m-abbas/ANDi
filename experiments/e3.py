import fcntl


from andi.runtime.configuration import absolute_path, validate
from andi.runtime.entrypoint import experiment_main, freeze_subject_roles
from andi.runtime.records import attempt_execution, prepare_experiment_attempt


def run(config, overrides, allocation):
    from experiments.e3_inputs import ordered_roles, stage_root, validate_stage

    freeze_subject_roles(config, ordered_roles(config))
    validate_stage(config)
    if config.experiment.action == 'replay':
        parent = stage_root(config, config.experiment.inputs.parent_run)
        resolve_parent_inputs(config, parent)
    config = validate(config)
    if config.experiment.stage == 'fit' and not absolute_path(config.evaluation.dataset_path).is_dir():
        raise FileNotFoundError(config.evaluation.dataset_path)
    attempt = prepare_experiment_attempt(config, overrides, allocation)
    lock_path = attempt.parents[1] / 'execution.lock'
    with attempt_execution(attempt) as outcome, lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        outcome.update(dispatch(config, attempt))


def resolve_parent_inputs(config, parent):
    artifact = parent / 'artifacts'
    inputs = config.experiment.inputs
    for key, path in (('anomaly_maps', artifact), ('provenance', artifact / 'manifest.json')):
        if inputs[key] not in (None, str(path)):
            raise ValueError(f'{key} differs from the configured parent E3 run')
        inputs[key] = str(path)


def dispatch(config, attempt):
    stage = config.experiment.stage
    if stage in ('sample', 'maps'):
        from experiments.e3_maps import generate

        return generate(config, attempt)
    if stage == 'fit':
        from experiments.e3_reference import fit

        return fit(config, attempt)
    from experiments.e3_score import replay

    return replay(config, attempt)


main = experiment_main('e3', run)


if __name__ == '__main__':
    main()
