import hashlib
from pathlib import Path

from omegaconf import OmegaConf

from andi.data.brats import MODALITIES
from andi.evaluation.author import author_development_test, author_split, validate_author_kernels
from andi.runtime.artifacts import read_json
from andi.runtime.configuration import SOURCE, absolute_path, validate_author_csv_names, validate_author_settings

DEFAULTS = OmegaConf.load(SOURCE / 'conf/e6.yaml')
PROTOCOL = DEFAULTS.run.draw_protocol
SLICE_BATCH = DEFAULTS.evaluation.size_splits


def subject_roles(config):
    development, test = author_development_test(config)
    reserved = development[::5]
    return dict(train=author_split(config.data.train_split, 'scans_train.csv', 938),
                checkpoint_selection=[s for s in development if s not in reserved], reserved=reserved, test=test)


def require_fields(record, expected, description):
    for key, value in expected.items():
        if key not in record or record[key] != value:
            raise ValueError(f'{description} differs at {key}')


def validate_replay(config):
    exp, run, conf = config.experiment, config.run, config.evaluation
    arm, role = exp.archive.arm, run.checkpoint_role
    if arm not in ('baseline', 'feature', 'sensitivity', 'combined') or role not in ('selected-ema', 'endpoint-ema'):
        raise ValueError('Expected a matched fresh-study arm and checkpoint role')
    archive = OmegaConf.load(SOURCE / 'conf/e6_archive' / f'{arm}.yaml')
    role_name = role.split('-')[0]
    profile = OmegaConf.load(SOURCE / 'conf/e6_checkpoint' / f'{role_name}.yaml')
    # Resolve the canonical role template against the pinned arm and configured mirror.
    expected = OmegaConf.merge(config, {'experiment': {'archive': archive, 'checkpoint': profile}})
    if exp.archive != archive or exp.checkpoint != expected.experiment.checkpoint:
        raise ValueError('Archived arm or checkpoint identity differs from its profile')
    validate_author_kernels(exp.kernels)
    validate_author_csv_names(conf)
    validate_author_settings(conf, overrides={'size_splits': SLICE_BATCH})
    require_fields(run, dict(experiment='e6', draw_protocol=PROTOCOL, selection_rule=profile.rule), 'E6 run')
    require_fields(exp, dict(action='replay', score='original'), 'E6 replay')
    if config.trainer.backend != 'reference' or any(type(exp[k]) is not bool for k in ('audit_only', 'brain_only')):
        raise ValueError('Use the reference backend and boolean replay switches')
    require_fields(config.objective, dict(_target_='andi.objectives.e6.regularization_loss',
                   beta=archive.beta, gamma=archive.gamma), 'E6 objective')
    root = absolute_path(exp.results_root) / archive.study
    trial = f'beta-{archive.beta}-gamma-{archive.gamma}'
    report = root / ('reports/' + trial if role_name == 'selected' else f'{arm}-final-ema-evaluation')
    if (absolute_path(exp.report) != report or exp.trial != trial or absolute_path(exp.study) != root or
            absolute_path(exp.inputs.provenance) != report / 'original/evaluation.json' or
            absolute_path(exp.inputs.anomaly_maps) != Path(archive[role_name].node_maps) / 'original/maps' or
            conf.model != exp.checkpoint.path or conf.path_to_csv != config.data.test_split or
            conf.dataset_path != config.data.path):
        raise ValueError('Inputs differ from the frozen report, maps, dataset or ordered split')


def archived_provenance(config):
    exp, roles = config.experiment, config.run.subjects
    profile, checkpoint = exp.archive, exp.checkpoint
    report = Path(exp.report)
    evaluation = read_json(Path(exp.inputs.provenance))
    training = evaluation['training_config']
    identity = training['identity']
    for key, ids, path, count in (
            ('train', roles.train, config.data.train_split, 69190),
            ('validation', roles.checkpoint_selection, config.data.validation_split, 3560)):
        require_fields(identity[key], dict(subjects=list(ids), slice_count=count,
                       split_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest()), key)
    require_fields(identity, dict(commit='ca40366a81d7be6d2a2e20a225b60832abbc28ff',
                   reserved_calibration_subjects=list(roles.reserved)), 'training identity')
    require_fields(training, {key: config.training[key] for key in
                   ('epochs', 'batch_size', 'start_lr', 'target_lr', 'warmup_steps', 'ema_decay', 'size',
                    'channels', 'noise_steps', 'beta_start', 'beta_end', 'pyramid', 'simplex', 'discount')},
                   'training settings')
    require_fields(training, {key: config.training_profile[key] for key in
                   ('microbatch_size', 'seed', 'shuffle_seed', 'validation_seed', 'augmentation_seed')}, 'training RNG')
    definition = ('per-sample-noise-energy-gradient-mean-square-v1' if profile.arm == 'baseline'
                  else 'sa4-feature-and-predicted-noise-energy-sensitivity-v1')
    require_fields(training, dict(regularization_beta=profile.beta, regularization_gamma=profile.gamma,
                   regularization_definition=definition, initialization={'mode': 'fresh'}, smoke=False), 'objective')
    # Compare the evaluated weights' embedded configuration with their final producer segment.
    segment = Path(profile.endpoint.source).parents[1].name
    train_root = Path(exp.study) / 'training' / exp.trial
    if training != read_json(train_root / segment / 'configuration.json'):
        raise ValueError('Evaluated training configuration differs from its producer segment')
    baseline = OmegaConf.load(SOURCE / 'conf/e6_archive/baseline.yaml')
    control_trial = f'beta-{baseline.beta}-gamma-{baseline.gamma}'
    control = read_json(Path(exp.results_root) / baseline.study / 'reports' / control_trial / 'original/evaluation.json')
    require_fields(control, dict(checkpoint_sha256=baseline.selected.sha256), 'matched control')
    if identity != control['training_config']['identity']:
        raise ValueError('Subject, slice or training tensor identity differs from the matched control')
    completed = read_json(train_root / 'completed.json')
    require_fields(completed, dict(steps=profile.endpoint.step, epochs=training['epochs'], smoke=False,
                   source_commit=identity['commit'], beta=profile.beta, gamma=profile.gamma), 'completed training')
    selected = checkpoint.role == 'selected-ema'
    conf = config.evaluation
    require_fields(evaluation, dict(subjects=list(roles.test), timesteps=list(range(conf.start, conf.stop)),
                   split_sha256=hashlib.sha256(Path(config.data.test_split).read_bytes()).hexdigest(),
                   selected_step=checkpoint.step, validation_mse=completed['validation_mse'] if selected else None,
                   checkpoint_sha256=checkpoint.sha256, seed=conf.seed, slice_batch=conf.size_splits,
                   data=config.data.path, noise='gaussian', modalities=list(MODALITIES), size=conf.size,
                   noise_steps=conf.noise_steps, beta_start=conf.beta_start, beta_end=conf.beta_end,
                   score_types=['original'], variance_maps=False, calibration_sha256=None, hist=False,
                   shift=False, dilation=[conf.rank, conf.connectivity]), 'archived evaluation')
    storage = read_json(report / 'storage.json')
    require_fields(storage, dict(node_maps=checkpoint.node_maps), 'map storage')
    endpoint = None
    if selected:
        require_fields(storage, dict(checkpoint_sha256=checkpoint.sha256), 'selected weights')
    else:
        endpoint = read_json(report / 'endpoint-provenance.json')
        require_fields(endpoint, dict(original_selected_step=profile.selected.step, global_step=checkpoint.step,
                       endpoint_sha256=checkpoint.sha256, epoch=training['epochs'], source=profile.endpoint.source,
                       source_sha256=profile.endpoint.source_sha256), 'endpoint extraction')
    return dict(evaluation=evaluation, storage=storage, completed=completed, endpoint=endpoint,
                draw_protocol=PROTOCOL, draws='seed + ordered subject row; batch then timestep')
