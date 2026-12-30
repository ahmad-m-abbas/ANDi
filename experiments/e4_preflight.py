import json
import os
import subprocess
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
    full_loader = config.experiment.preflight.full_loader
    if type(full_loader) is not bool or type(count) is not int or not 1 <= count <= 4:
        raise ValueError('Use the full-loader pilot or at most four preflight subjects')
    if config.training.batch_size != 64:
        raise ValueError('E4 requires the approved training batch size of 64')
    roles = author_split(config.data.train_split, 'scans_train.csv', 938)
    freeze_subject_roles(config, {'train': roles if full_loader else roles[:count]})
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
    entity, project, name = path.split('/')
    query = ('query Run($entity: String!, $project: String!, $name: String!) {'
             ' project(name: $project, entityName: $entity) { run(name: $name) { summaryMetrics } } }')
    payload = json.dumps({'query': query, 'variables': {'entity': entity, 'project': project, 'name': name}})
    endpoint = os.environ['WANDB_BASE_URL'].rstrip('/') + '/graphql'
    command = ['curl', '--fail', '--silent', '--show-error', '--max-time', '15', '--netrc-optional',
               '--header', 'Content-Type: application/json', '--data-binary', '@-', endpoint]
    for retry in range(10):
        response = subprocess.run(command, input=payload, text=True, capture_output=True)
        if response.returncode == 0:
            data = json.loads(response.stdout).get('data') or {}
            run = ((data.get('project') or {}).get('run') or {})
            summary = run.get('summaryMetrics') or {}
            if isinstance(summary, str):
                summary = json.loads(summary)
            if summary.get('preflight_verified_arms') == expected:
                return
        if retry < 9:
            sleep(5)
    raise RuntimeError('Forge did not return the uploaded preflight completion metric')


main = experiment_main('e4_preflight', run)

if __name__ == '__main__':
    main()
