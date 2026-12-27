import csv
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from andi.runtime.artifacts import read_json
from andi.runtime.configuration import SOURCE, absolute_path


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


def validate_author_kernels(kernels):
    author = OmegaConf.load(SOURCE / 'conf/author_replay/default.yaml').author_replay
    if list(kernels) != list(author.kernels) or any(type(kernel) is not int for kernel in kernels):
        raise ValueError('Use the original raw, MF3 and MF5 filter settings')


def validate_released_checkpoint_id(checkpoint_id):
    author = OmegaConf.load(SOURCE / 'conf/author_replay/default.yaml').author_replay
    if checkpoint_id != author.checkpoint_id:
        raise ValueError('Use the released author checkpoint ID')


def load_author_archive(root, reference, conf, subjects, volume_shape):
    root, reference = Path(root), Path(reference)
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
        raise ValueError('Baseline is incompatible with author-protocol replay')
    shape = (len(subjects), *volume_shape)
    maps = read_array(root / 'anomaly_maps.npy', shape, np.float32)
    labels = read_array(root / 'labels.npy', shape, bool)
    if not all(np.isfinite(volume).all() for volume in maps):
        raise ValueError('Nonfinite values in archived raw maps')
    return run, maps, labels


def read_array(path, shape, dtype):
    array = np.load(path, mmap_mode='c', allow_pickle=False)
    if array.shape != shape or array.dtype != dtype:
        raise ValueError(f'Unexpected archived array shape or dtype: {path}')
    return array
