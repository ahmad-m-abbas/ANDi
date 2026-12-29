import hashlib
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from scipy.ndimage import generate_binary_structure, median_filter

from andi.data.brats import unpack_mask
from andi.evaluation.author import author_development_test, validate_author_kernels, validate_released_checkpoint_id
from andi.runtime.artifacts import read_json
from andi.runtime.configuration import SOURCE, absolute_path


SCORE_SCALE = 'raw-gmean-max-before-cohort-normalization'
RULES = ('frozen-raw', 'frozen-raw+dilation')


def subject_roles(config):
    development, test = author_development_test(config)
    holdout = set(np.random.default_rng(config.experiment.holdout_seed).permutation(sorted(development))[::5])
    calibration = [subject for subject in development if subject not in holdout]
    validation = [subject for subject in development if subject in holdout]
    if config.experiment.preflight:
        calibration, validation = calibration[:1], validation[:1]
    return dict(calibration=calibration, validation=validation, test=test)


def threshold_grid(config):
    grid = config.experiment.threshold_grid
    if type(grid.count) is not int or grid.count < 2 or not 0 < grid.minimum < grid.maximum < np.inf:
        raise ValueError('Use a positive finite threshold range and at least two points')
    values = np.geomspace(grid.minimum, grid.maximum, grid.count).astype(np.float32)
    if not np.isfinite(values).all() or values[0] <= 0 or not (np.diff(values) > 0).all():
        raise ValueError('Threshold grid must be positive, finite, and increasing in float32')
    return values


def validate_stage_inputs(config):
    experiment = config.experiment
    key = 'templates' if experiment.action == 'inference' else 'calibration'
    value = experiment.inputs[key]
    if not value:
        raise ValueError(f'E2 requires {key}')
    path = absolute_path(value)
    exists = path.is_dir() if key == 'templates' else path.is_file()
    if not exists:
        raise FileNotFoundError(path)
    defaults = OmegaConf.load(SOURCE / 'conf/experiment/e2.yaml')
    validate_author_kernels(experiment.kernels)
    validate_released_checkpoint_id(experiment.checkpoint_id)
    for key in ('recipes', 'template_version', 'holdout_seed'):
        if experiment[key] != defaults[key]:
            raise ValueError(f'E2 requires the configured default for {key}')
    threshold_grid(config)


def dilation(config):
    return generate_binary_structure(config.evaluation.rank, config.evaluation.connectivity)


def filter_scores(scores, kernel):
    return median_filter(scores, size=kernel) if kernel else scores


def calibration_identity(config):
    roles, experiment = config.run.subjects, config.experiment
    return dict(checkpoint=experiment.checkpoint_id, checkpoint_path=config.evaluation.model,
                draw_protocol=config.run.draw_protocol, inference_seed=config.run.seed,
                holdout_seed=experiment.holdout_seed, score_scale=SCORE_SCALE,
                timesteps=list(range(config.evaluation.start, config.evaluation.stop)),
                kernels=list(experiment.kernels), rules=list(RULES), recipes=list(experiment.recipes),
                support='lesion-free axial slices with archived ignore mask',
                template_version=experiment.template_version, template_directory=experiment.inputs.templates,
                calibration_subjects=list(roles.calibration), validation_subjects=list(roles.validation),
                preflight=experiment.preflight)


def template_manifest(config, directory):
    manifest = read_json(directory / 'manifest.json')
    roles = config.run.subjects
    filenames = {f'{subject}_{recipe}.npz' for subject in [*roles.calibration, *roles.validation]
                 for recipe in config.experiment.recipes}
    if manifest['version'] != config.experiment.template_version or not filenames <= manifest['files'].keys():
        raise ValueError('Archived template coverage does not match the E2 cohort')
    for filename in filenames:
        actual = hashlib.sha256((directory / filename).read_bytes()).hexdigest()
        if actual != manifest['files'][filename]:
            raise ValueError(f'Archived synthetic template changed: {filename}')
    return manifest


def load_template(path, shape):
    with np.load(path, allow_pickle=False) as saved:
        mask = unpack_mask(saved['mask'], shape)
        ignored = unpack_mask(saved['ignore'], shape)
        slices = saved['z']
        parameters = json.loads(saved['params'].item())
    if slices.ndim != 1 or slices.dtype.kind not in 'iu':
        raise ValueError(f'Expected integer changed-slice indices: {path}')
    if np.any((slices < 0) | (slices >= shape[-1])):
        raise ValueError(f'Changed-slice indices outside volume: {path}')
    changed = np.flatnonzero(mask.any(axis=(0, 1)))
    if not np.isin(changed, slices).all():
        raise ValueError(f'Template mask extends beyond changed slices: {path}')
    return mask, ignored, parameters


def load_calibration(config):
    path = Path(config.experiment.inputs.calibration)
    record = read_json(path)
    if path.name != 'calibration.json' or path.parent.name != record.get('run_id'):
        raise ValueError('Select the immutable calibration artifact from its producing run')
    events = path.parent.glob('attempts/*/events/*.json')
    completed = any(event['status'] == 'completed' and event.get('calibration') == str(path)
                    for event in map(read_json, events))
    if not completed:
        raise ValueError('Calibration run has no completed attempt for this artifact')
    producer = read_json(path.parent / 'run.json')
    if producer.get('evaluation', {}).get('dataset_path') != config.evaluation.dataset_path:
        raise ValueError('Frozen calibration uses a different dataset')
    identity = calibration_identity(config)
    if any(record.get(key) != value for key, value in identity.items()):
        raise ValueError('Frozen calibration uses a different cohort, score scale or protocol')
    grid = threshold_grid(config)
    expected_shape = (len(identity['kernels']), len(RULES))
    fits = {'': record}
    if config.experiment.fit_by_recipe:
        recipes = record.get('technique_fits', {})
        if set(recipes) != set(identity['recipes']):
            raise ValueError('Frozen calibration must cover all configured recipes')
        fits = {'pooled': record, **{name: recipes[name] for name in identity['recipes']}}
    thresholds = {}
    for name, fit in fits.items():
        if fit.get('threshold_grid') != grid.tolist():
            raise ValueError(f'Frozen calibration grid differs for {name or "pooled"}')
        values = np.asarray(fit['thresholds'])
        if values.shape != expected_shape or not np.isin(values, grid.astype(np.float64)).all():
            raise ValueError(f'Frozen thresholds differ from the calibration grid for {name or "pooled"}')
        thresholds[name] = values.astype(np.float32)
    return record, thresholds
