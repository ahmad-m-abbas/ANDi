from pathlib import Path
import hashlib

from omegaconf import OmegaConf

from andi.runtime.allocation import single_cuda_environment
from andi.runtime.artifacts import read_json
from andi.runtime.configuration import SOURCE as ROOT, validate, validate_author_settings
from andi.runtime.entrypoint import experiment_main, freeze_subject_roles
from andi.runtime.records import immutable_json, prepare_experiment_attempt, validated_attempt

SCHEDULES = read_json(ROOT / 'conf/transfer/schedules.json')
RELEASE = OmegaConf.load(ROOT / 'conf/e5_archive/released.yaml').checkpoint_digest


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def released_identity(config):
    from andi.evaluation.author import validate_released_checkpoint_id

    validate_released_checkpoint_id(config.author_replay.checkpoint_id)
    if (digest(Path(config.evaluation.model)) != RELEASE or config.run.checkpoint_role != 'released-ema'
            or config.run.selection_rule != 'fixed released checkpoint'):
        raise ValueError('Use the fixed released EMA')
    return dict(id=config.author_replay.checkpoint_id, sha256=RELEASE, role='released'), []


def released_model(config, conf, identity, attempt):
    from experiments.e1_pipeline import prepare_inference

    return prepare_inference(conf, attempt)


def run_inference(config, overrides, allocation, *, checkpoint_identity=released_identity, load_model=released_model):
    from andi.evaluation.author import author_development_test
    from experiments.e1_inference import infer, preflight

    exp = config.experiment
    if exp.action != 'inference' or exp.schedule not in SCHEDULES or exp.split not in ('val', 'test'):
        raise ValueError('Select inference, a frozen E1 schedule and the val or test split')
    if type(exp.preflight) is not bool or (exp.preflight and exp.split != 'val'):
        raise ValueError('Use validation for a bounded preflight')
    if config.trainer.backend != 'reference':
        raise ValueError('Transfer requires the deployed reference source')
    development, test = author_development_test(config)
    subjects = development if exp.split == 'val' else test
    if exp.preflight:
        subjects = subjects[:1]
    freeze_subject_roles(config, {exp.split: subjects})
    config = validate(config, check_inputs=False)
    validate_author_settings(config.evaluation, overrides={'workers': 0})
    split_paths = dict(val=config.data.validation_split, test=config.data.test_split)
    if (config.evaluation.dataset_path != config.data.path or config.evaluation.path_to_csv != split_paths[exp.split]
            or config.evaluation.model != config.data.checkpoint):
        raise ValueError('Model, split and dataset must agree with the resolved data configuration')
    attempt = prepare_experiment_attempt(config, overrides, allocation)
    with validated_attempt(config, attempt) as outcome:
        backend = single_cuda_environment()
        identity, evidence = checkpoint_identity(config)
        conf = OmegaConf.to_container(config.evaluation, resolve=True) | dict(split_csvs=split_paths)
        schedules = {exp.schedule: SCHEDULES[exp.schedule]}
        protocol = dict(config=conf, source=read_json(attempt / 'attempt.json')['source_revision'],
                        run_id=config.run.run_id, attempt_id=config.run.attempt_id, allocation=allocation,
                        backend=backend, split=exp.split, preflight=exp.preflight, selection=evidence,
                        checkpoint=identity, subjects=subjects, schedules=schedules, seed=config.run.seed,
                        draw_protocol=config.run.draw_protocol)
        immutable_json(attempt / 'protocol.json', protocol)
        model, diffusion = load_model(config, conf, identity, attempt)
        if exp.preflight:
            import torch

            with torch.random.fork_rng(devices=[diffusion.device]):
                preflight(conf, model, diffusion, attempt)
        infer(conf, model, diffusion, attempt / 'maps', exp.split, subjects, schedules, sparse=True)
        immutable_json(attempt / 'completed.json', dict(subjects=len(subjects), schedule=exp.schedule))
        outcome.update(maps=str(attempt / 'maps'), progress=dict(subjects=len(subjects)))


def run(config, overrides, allocation):
    if config.run.experiment != 'schedule_transfer':
        raise ValueError('Use the frozen schedule experiment')
    run_inference(config, overrides, allocation)


main = experiment_main('schedule_transfer', run)


if __name__ == '__main__':
    main()
