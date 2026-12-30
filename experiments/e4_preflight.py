import sys
from pathlib import Path

from andi.runtime.configuration import validate, validate_inputs
from andi.runtime.entrypoint import experiment_main, freeze_subject_roles
from andi.runtime.records import attempt_execution, prepare_run, resolve_source


def run(config, overrides, allocation):
    from experiments.e2_inputs import author_split
    from experiments.e4_training_probe import probe

    if (config.run.experiment != 'e4' or config.experiment.action != 'training' or
            config.trainer.backend != 'reference' or config.training.train_continue):
        raise ValueError('Preflight requires fresh E4 reference training')
    count = config.experiment.preflight.train_subjects
    if type(count) is not int or not 1 <= count <= 4:
        raise ValueError('Preflight is limited to the first four training subjects')
    roles = author_split(config.data.train_split, 'scans_train.csv', 938)
    freeze_subject_roles(config, {'train': roles[:count]})
    config = validate(config, check_inputs=False)
    source, patch = resolve_source(config, None, '')
    if source['dirty'] or patch:
        raise ValueError('Deploy a reviewed clean revision')
    command = [sys.executable, '-u', '-m', 'experiments.e4_preflight', *sys.argv[1:]]
    attempt = prepare_run(config, overrides, source=source, allocation=allocation, command=command)
    with attempt_execution(attempt) as outcome:
        validate_inputs(config, check_inputs=True)
        outcome['metrics'] = probe(config, Path(attempt))


main = experiment_main('e4_preflight', run)

if __name__ == '__main__':
    main()
