import csv
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from scipy.ndimage import generate_binary_structure, median_filter

from andi.runtime.artifacts import read_json
from andi.runtime.configuration import SOURCE, absolute_path


SCORE_SCALE = 'raw-gmean-max-before-cohort-normalization'
RULES = ('frozen-raw', 'frozen-raw+dilation')
INFERENCE_FIELDS = ('batch_size', 'size_splits', 'seed', 'start', 'stop', 'gmean', 'max', 'model',
                    'size', 'channels', 'noise_steps', 'beta_start', 'beta_end', 'pyramid', 'simplex', 'discount')


def author_split(configured, filename, count):
    path = absolute_path(configured)
    author = SOURCE / 'splits/BraTS21' / filename

    def read_ids(csv_path):
        with csv_path.open(newline='') as stream:
            return [row['BraTS21ID'] for row in csv.DictReader(stream)]

    ids = read_ids(path)
    if len(ids) != count or len(set(ids)) != count:
        raise ValueError(f'Unexpected ordered split: {path}')
    if path != author and ids != read_ids(author):
        raise ValueError(f'Split differs from the original author order: {path}')
    return ids


def author_development_test(config):
    development = author_split(config.data.validation_split, 'scans_val.csv', 62)
    test = author_split(config.data.test_split, 'scans_test.csv', 251)
    if set(development).intersection(test):
        raise ValueError('Development and test cohorts overlap')
    return development, test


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
    expected = OmegaConf.merge(defaults, {'evaluation': {'kernel_size': config.evaluation.kernel_size}})
    for key in ('kernels', 'recipes', 'checkpoint_id', 'template_version', 'holdout_seed'):
        if experiment[key] != expected[key]:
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
        if not (directory / filename).is_file():
            raise FileNotFoundError(directory / filename)
    return manifest


def unpack_mask(packed, shape):
    size = int(np.prod(shape))
    if packed.dtype != np.uint8 or packed.shape != ((size + 7) // 8,):
        raise ValueError('Invalid packed template mask')
    return np.unpackbits(packed, count=size).reshape(shape).astype(bool)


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
    identity = calibration_identity(config)
    if any(record.get(key) != value for key, value in identity.items()):
        raise ValueError('Frozen calibration uses a different cohort, score scale or protocol')
    thresholds = np.asarray(record['thresholds'], dtype=np.float32)
    grid = threshold_grid(config)
    if record.get('threshold_grid') != grid.tolist():
        raise ValueError('Frozen calibration grid differs')
    if thresholds.shape != (len(identity['kernels']), len(RULES)) or not np.isin(thresholds, grid).all():
        raise ValueError('Frozen thresholds differ from the calibration grid')
    return record, thresholds


def load_maps(config, conf, subjects, volume_shape):
    root = Path(config.experiment.inputs.anomaly_maps)
    reference = Path(config.experiment.inputs.provenance)
    if reference.resolve() != (root / 'run.json').resolve():
        raise ValueError('Use the run record associated with the author baseline archive')
    run = read_json(reference)
    validated = read_json(root / 'full-output-validation.json')
    verified = validated['status'] == 'passed' and validated['subject_order_matches_original_test_split']
    if not verified or run['status'] != 'completed':
        raise ValueError('Author baseline has no successful output verification')
    if run['subjects'] != list(subjects):
        raise ValueError('Baseline subject order differs from the author test split')
    if run['config'].get('dataset_path') != conf['dataset_path']:
        raise ValueError('Baseline archive dataset path differs from the configured dataset')
    settings_match = all(run['config'][key] == conf[key] for key in INFERENCE_FIELDS)
    if run['checkpoint'] != conf['model'] or not settings_match:
        raise ValueError('Baseline is incompatible with E2 author-protocol replay')
    shape = (len(subjects), *volume_shape)
    maps = read_array(root / 'anomaly_maps.npy', shape, np.float32)
    labels = read_array(root / 'labels.npy', shape, bool)
    if not all(np.isfinite(volume).all() for volume in maps):
        raise ValueError('Nonfinite values in archived raw maps')
    return maps, labels


def read_array(path, shape, dtype):
    array = np.load(path, mmap_mode='c', allow_pickle=False)
    if array.shape != shape or array.dtype != dtype:
        raise ValueError(f'Unexpected archived array shape or dtype: {path}')
    return array
