import math
from pathlib import Path
import re

import numpy as np
from omegaconf import OmegaConf

from andi.objectives.e4 import validate_appearance
from andi.runtime.artifacts import read_json
from andi.runtime.configuration import SOURCE, absolute_path, identifier, validate_author_evaluation
from experiments.e2_inputs import author_split, load_maps, unpack_mask


LEGACY_PROTOCOL = 'archived-derived-8-slices'
STEP_RANGE = range(75, 200)


def ordered_test(config):
    if config.evaluation.path_to_csv != config.data.test_split:
        raise ValueError('E4 replay requires the ordered author test split')
    return author_split(config.data.test_split, 'scans_test.csv', 251)


def validate_replay(config):
    run, experiment, objective = config.run, config.experiment, config.objective
    if run.experiment != 'e4' or experiment.action != 'replay' or config.trainer.backend != 'reference':
        raise ValueError('Use the E4 replay action with the reference configuration')
    if type(experiment.audit_only) is not bool or list(experiment.kernels) != [0, 3, 5]:
        raise ValueError('Use a boolean audit switch and the original raw, MF3 and MF5 settings')
    if config.evaluation.dataset_path != config.data.path or config.evaluation.model != experiment.checkpoint.path:
        raise ValueError('Evaluator paths must agree with the BraTS21 and checkpoint configuration')
    outputs = [Path(config.evaluation[key]).name for key in ('output', 'output_mf')]
    if outputs != ['ANDi.csv', 'ANDi_mf.csv']:
        raise ValueError('Preserve the original evaluation CSV names')
    identifier(experiment.checkpoint.id)
    if objective.get('_target_') != 'andi.objectives.e4.appearance_loss' or objective.get('_partial_') is not True:
        raise ValueError('Use the configured E4 appearance objective')
    absolute_path(experiment.checkpoint.path)
    validate_appearance(objective.variant, objective.augmentation_magnitude, objective.consistency_lambda)
    if run.draw_protocol == LEGACY_PROTOCOL:
        validate_legacy_settings(config)
    else:
        validate_author_evaluation(config)
        if objective.variant != 'baseline' or experiment.checkpoint.id != 'released-ema-232':
            raise ValueError('Only the released author baseline export is supported for author-global replay')


def validate_legacy_settings(config):
    checkpoint = config.experiment.checkpoint
    role = config.run.checkpoint_role
    if role not in ('selected-ema', 'endpoint-ema'):
        raise ValueError('Declare the archived selected or endpoint checkpoint role')
    if not (type(checkpoint.step) is int and type(checkpoint.endpoint_step) is int and
            0 < checkpoint.step <= checkpoint.endpoint_step):
        raise ValueError('Record the evaluated and endpoint update counts')
    if role == 'endpoint-ema' and checkpoint.step != checkpoint.endpoint_step:
        raise ValueError('Endpoint weights must come from the recorded final update')
    if not re.fullmatch(r'[0-9a-f]{64}', checkpoint.recorded_digest or ''):
        raise ValueError('Provide the historical checkpoint identity from evaluation.json')
    if config.evaluation.size_splits != 8:
        raise ValueError('Archived E4 inference used eight-slice batches')
    check_author_settings(config.evaluation, configured=True)


def check_author_settings(values, *, configured):
    author = OmegaConf.load(SOURCE / 'conf/eval.yml')
    ignored = {'model', 'dataset_path', 'path_to_csv', 'output', 'output_mf'}
    overrides = {'size_splits': 8} if configured else {'workers': 0}
    changed = [key for key in author if key not in ignored and values.get(key) != overrides.get(key, author[key])]
    if changed:
        raise ValueError(f'Archived E4 scoring or inference settings differ: {changed}')


def legacy_provenance(config, subjects):
    inputs, checkpoint = config.experiment.inputs, config.experiment.checkpoint
    maps, path = Path(inputs.anomaly_maps), Path(inputs.provenance)
    if path.name != 'evaluation.json' or maps.resolve() != (path.parent / 'test/maps').resolve():
        raise ValueError('Use the archive evaluation record associated with its test/maps directory')
    record = read_json(path)
    expected = dict(subjects=subjects, timesteps=list(STEP_RANGE),
                    checkpoint_sha256=checkpoint.recorded_digest, training_step=checkpoint.step)
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError('Archived evaluation cohort, timesteps or checkpoint differs')
    archived = record['config']
    if archived['model'] != checkpoint.path or archived['dataset_path'] != config.data.path:
        raise ValueError('Archived model or dataset path differs')
    check_author_settings(archived, configured=False)
    selection = read_selection(config, record)
    training = read_training(config, record, selection)
    design = read_json(maps.parent / 'design.json')
    if design['subjects'] != subjects or design['configs'] != {'baseline': list(STEP_RANGE)}:
        raise ValueError('Map design does not cover the ordered test cohort and primary interval')
    return dict(evaluation=record, design=design, training_config=training, selection=selection,
                draw_protocol=LEGACY_PROTOCOL, inference_slice_batch=8)


def read_training(config, record, selection):
    inputs, objective = config.experiment.inputs, config.objective
    if not inputs.training_config:
        raise ValueError('Provide the archived training configuration for this checkpoint')
    path = absolute_path(inputs.training_config)
    if path.name != 'configuration.json' or path.parent.name != Path(selection['checkpoint']).parents[1].name:
        raise ValueError('Archived training configuration must identify the selected training segment')
    training = read_json(path)
    fields = ('variant', 'augmentation_magnitude', 'consistency_lambda')
    if any(training.get(key) != objective[key] for key in fields):
        raise ValueError('Archived training objective differs from the declared arm')
    if objective.variant != 'baseline' and training.get('augmentation_type') != 'gamma':
        raise ValueError('Archived paired-view objective requires gamma augmentation')
    if not record.get('torch') or not record.get('cuda') or not math.isfinite(record['healthy_validation_mse']):
        raise ValueError('Missing archived backend or validation-selection evidence')
    return training


def read_selection(config, record):
    path = config.experiment.inputs.selection
    if not path:
        raise ValueError('Provide the archived validation selection record')
    selection = read_json(absolute_path(path))
    expected = dict(global_step=record['training_step'], validation_mse=record['healthy_validation_mse'])
    if any(selection.get(key) != value for key, value in expected.items()):
        raise ValueError('Archived validation selection differs from the evaluated checkpoint')
    return selection


def load_legacy_maps(root, subjects, shape):
    if {path.stem for path in root.glob('*.npz')} != set(subjects):
        raise ValueError('Archived map coverage differs from the ordered test cohort')
    maps = np.empty((len(subjects), *shape), dtype=np.float32)
    labels = np.empty(maps.shape, dtype=bool)
    times = []
    for index, subject in enumerate(subjects):
        with np.load(root / f'{subject}.npz', allow_pickle=False) as case:
            scores = case['baseline']
            if scores.shape != shape or scores.dtype != np.float32 or not np.isfinite(scores).all() or (scores < 0).any():
                raise ValueError(f'Invalid raw anomaly map for {subject}')
            maps[index], labels[index] = scores, unpack_mask(case['label'], shape)
        timing = read_json(root.parent / f'{subject}.json')
        seconds = timing['inference_s']
        if timing['subject'] != subject or not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f'Invalid archived inference timing for {subject}')
        times.append(seconds)
    return maps, labels, times


def load_replay_inputs(config, conf, subjects, shape):
    inputs = config.experiment.inputs
    if config.run.draw_protocol == LEGACY_PROTOCOL:
        provenance = legacy_provenance(config, subjects)
        maps, labels, times = load_legacy_maps(Path(inputs.anomaly_maps), subjects, shape)
    else:
        provenance = read_json(Path(inputs.provenance))
        maps, labels = load_maps(config, conf, subjects, shape)
        times = [''] * len(subjects)
    return provenance, maps, labels, times
