import sys
from pathlib import Path
from time import sleep

from andi.runtime.configuration import validate, validate_inputs
from andi.runtime.entrypoint import experiment_main, freeze_subject_roles
from andi.runtime.records import attempt_execution, immutable_json, prepare_run, record_event, resolve_source
from andi.runtime.tracking import Tracking


def run(config, overrides, allocation):
    from andi.evaluation.author import author_split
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
        outcome['metrics'] = tracked_probe(config, Path(attempt), probe)


def tracked_probe(config, attempt, probe):
    settings = config.experiment.preflight
    run_id = f'{config.run.run_id}-{config.run.attempt_id}'
    tracking = Tracking('online', run_id, attempt,
                        {'batch_size': config.training.batch_size, 'tail_batch': settings.tail_batch,
                         'epochs': config.training.epochs, 'training_seed': settings.training_seed},
                        project='andi-e4')
    success = False
    try:
        run = tracking.run
        if run is None or run.settings.mode != 'online':
            raise RuntimeError('W&B preflight requires an online run')
        path = f'{run.entity}/{run.project}/{run.id}'
        record = {'run': path, 'url': run.url}
        immutable_json(attempt / 'wandb-run.json', record)
        record_event(attempt, 'running', wandb=record)
        print(f'W&B run: {run.url}', flush=True)
        tracking.log({'preflight_started': 1}, step=0, commit=True)
        metrics = probe(config, attempt, tracking)
        marker = {'preflight_verified_arms': len(metrics)}
        tracking.log(marker, step=len(metrics) + 1, commit=True)
        run.summary.update(marker)
        success = True
    finally:
        tracking.finish(success)
    verify_wandb(path, len(metrics))
    immutable_json(attempt / 'wandb-verification.json', record | {'verified_arms': len(metrics)})
    return metrics | {'wandb_verified': True}


def verify_wandb(path, expected):
    import wandb

    for retry in range(5):
        try:
            run = wandb.Api(timeout=15).run(path)
            if run.summary.get('preflight_verified_arms') == expected:
                return
            if retry == 4 and any(row.get('preflight_verified_arms') == expected
                                  for row in run.scan_history(keys=['preflight_verified_arms'])):
                return
        except wandb.errors.CommError:
            if retry == 4:
                raise
        if retry < 4:
            sleep(3)
    raise RuntimeError('W&B did not return the uploaded preflight completion metric')


main = experiment_main('e4_preflight', run)

if __name__ == '__main__':
    main()
