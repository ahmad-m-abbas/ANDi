import hashlib
import json
import math
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from andi.data.brats import MODALITIES, unpack_mask
from andi.evaluation.archive import valid_checkpoint_digest
from andi.evaluation.author import (
    author_development_test, validate_author_kernels, validate_released_checkpoint_id,
)
from andi.evaluation.score_types import E5_SCORE_TYPES
from andi.runtime.artifacts import read_json
from andi.runtime.configuration import (
    AUTHOR_DRAW_PROTOCOL, SOURCE, absolute_path, identifier,
    validate_author_csv_names, validate_author_evaluation, validate_author_settings,
)
_ARCHIVE_DEFAULTS = OmegaConf.load(SOURCE / 'conf/e5_archive/legacy.yaml')
E5_ARCHIVE_DRAW_PROTOCOL = _ARCHIVE_DEFAULTS.draw_protocol
E5_ARCHIVE_SLICE_BATCH = _ARCHIVE_DEFAULTS.slice_batch


def roles_for_replay(config):
    if config.evaluation.path_to_csv != config.data.test_split:
        raise ValueError('Replay requires the ordered author test split')
    development, test = author_development_test(config)
    held_out = development[::5]
    roles = {'test': test}
    if config.experiment.arm != 'released':
        roles['checkpoint_selection'] = [subject for subject in development if subject not in held_out]
    if config.experiment.variance == 'calibrated':
        roles.update(calibration_fit=held_out[::2], calibration_check=held_out[1::2])
    return roles


def validate_replay(config):
    run, exp, conf = config.run, config.experiment, config.evaluation
    if run.experiment != 'e5' or exp.action != 'replay' or config.trainer.backend != 'reference':
        raise ValueError('Use the E5 replay action with the reference configuration')
    if conf.dataset_path != config.data.path or conf.model != exp.checkpoint.path:
        raise ValueError('Evaluation paths differ from the configured dataset or checkpoint')
    validate_author_kernels(exp.kernels)
    if any(type(exp[key]) is not bool for key in ('audit_only', 'brain_only')):
        raise ValueError('Use boolean replay switches')
    if exp.arm not in ('released', 'mse', 'nll', 'hybrid'):
        raise ValueError('Use one of the recorded E5 arms or the released reference')
    if exp.score not in E5_SCORE_TYPES or exp.variance not in ('raw', 'calibrated'):
        raise ValueError('Declare one archived score and variance variant')
    if exp.arm in ('released', 'mse') and (exp.score, exp.variance) != ('original', 'raw'):
        raise ValueError('The released and matched MSE controls support only the original score')
    identifier(exp.checkpoint.id)
    absolute_path(exp.checkpoint.path)
    if not valid_checkpoint_digest(exp.checkpoint.recorded_digest):
        raise ValueError('Provide the historical checkpoint identity')
    profile_name = f'{exp.arm}_raw' if exp.arm in ('nll', 'hybrid') else exp.arm
    profile = OmegaConf.load(SOURCE / 'conf/e5_archive' / f'{profile_name}.yaml')
    if exp.arm == 'released':
        validate_released_checkpoint_id(exp.checkpoint.id)
        pinned_path = OmegaConf.load(SOURCE / 'conf/data/brats21.yaml').checkpoint
        if (run.checkpoint_role, exp.checkpoint.path, exp.checkpoint.recorded_digest) != (
                profile.checkpoint_role, pinned_path, profile.checkpoint_digest):
            raise ValueError('Use the released checkpoint identity for the released control')
    elif exp.checkpoint.id != profile.checkpoint_id:
        raise ValueError('Checkpoint ID differs from the recorded E5 arm')
    if run.draw_protocol == AUTHOR_DRAW_PROTOCOL:
        validate_author_evaluation(config)
        if exp.arm != 'released' or exp.brain_only or exp.archive.calibration.id is not None:
            raise ValueError('Use the released original-score archive for the author-global control')
        return
    if run.draw_protocol != E5_ARCHIVE_DRAW_PROTOCOL:
        raise ValueError('Declare the E5 archived draw protocol')
    validate_author_csv_names(conf)
    validate_author_settings(conf, overrides={'size_splits': exp.archive.slice_batch})
    if exp.arm != 'released' and (
            run.checkpoint_role != 'selected-ema' or run.selection_rule != exp.archive.selection_rule or
            config.objective.loss_type != exp.arm):
        raise ValueError('Declare the archived E5 objective and selected EMA role')
    calibration_id = exp.archive.calibration.id
    if (exp.variance == 'raw' and calibration_id is not None or
            exp.variance == 'calibrated' and not valid_checkpoint_digest(calibration_id)):
        raise ValueError('Use the calibration identity recorded by the producer, or null for raw maps')


def calibration_record(path, identity, roles, profile, slice_batch):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != profile.id:
        raise ValueError('Archived calibration file differs from its recorded digest')
    record = json.loads(payload)
    if record['identity'] != identity:
        raise ValueError('Calibration checkpoint or diffusion schedule differs')
    for role in ('fit', 'check'):
        if (record[role]['subjects'] != list(roles[f'calibration_{role}']) or
                record[f'{role}_slices'] != min(profile.max_slices, record[role]['slice_count']) or record[f'{role}_slices'] <= 0):
            raise ValueError('Calibration roles or sampled-slice counts differ')
    if (record['seed'], record['slice_batch']) != (profile.seed, slice_batch):
        raise ValueError('Calibration has a different seed or slice layout')
    scale = np.asarray(record['log_variance_scale'], dtype=np.float32)
    if scale.shape != (len(identity['timesteps']), len(MODALITIES)) or not np.isfinite(scale).all():
        raise ValueError('Calibration scale does not cover every timestep and modality')
    with np.errstate(over='ignore', under='ignore'):
        variance = np.exp(scale)
    if not np.isfinite(variance).all() or (variance <= 0).any():
        raise ValueError('Calibration variance multiplier must be finite and positive')
    return record


def verify_selected_checkpoint(experiment, report, storage):
    if experiment.arm == 'released':
        return
    if experiment.arm == 'mse':
        checkpoint_path = storage['checkpoint']
    else:
        checkpoint_path = read_json(report.parent / 'checkpoint-source.json')['checkpoint']
    if checkpoint_path != experiment.checkpoint.path:
        raise ValueError('Checkpoint path differs from the recorded selected weights')


def archived_provenance(config):
    exp, conf = config.experiment, config.evaluation
    path = absolute_path(exp.inputs.provenance)
    report = path.parent
    expected_phase = exp.variance
    if (path.name != 'evaluation.json' or report.name != expected_phase or report.parent.name != exp.arm or
            report.parents[1].name != ('reports' if exp.arm == 'mse' else 'reports-a40')):
        raise ValueError('Use the original archived evaluation report for this arm and variance variant')
    if exp.inputs.storage is None:
        raise ValueError('Provide the original archive storage manifest')
    storage_path = absolute_path(exp.inputs.storage)
    if storage_path.parent != report.parent:
        raise ValueError('Storage manifest is outside the evaluation producer directory')
    storage = read_json(storage_path)
    archive = absolute_path(storage['node_maps']) / expected_phase
    if (absolute_path(exp.inputs.anomaly_maps) != (archive / 'maps').resolve() or
            storage.get('phase', 'raw') != ('released' if exp.arm == 'released' else expected_phase)):
        raise ValueError('Use the recorded node-local map directory for this phase')
    identity = dict(checkpoint_sha256=exp.checkpoint.recorded_digest, timesteps=list(range(conf.start, conf.stop)),
                    noise='gaussian', size=conf.size, modalities=list(MODALITIES), noise_steps=conf.noise_steps,
                    beta_start=conf.beta_start, beta_end=conf.beta_end)
    calibration_profile = exp.archive.calibration
    calibration_id = calibration_profile.id
    expected = identity | dict(subjects=list(config.run.subjects.test), hist=False, shift=False,
                               data=config.data.path, slice_batch=conf.size_splits, calibration_sha256=calibration_id,
                               seed=conf.seed, dilation=[conf.rank, conf.connectivity], variance_maps=False,
                               score_types=['original'] if exp.arm in ('mse', 'released') else
                               list(E5_SCORE_TYPES))
    record = read_json(path)
    if (any(record.get(key) != value for key, value in expected.items()) or
            not record.get('gpu') or not record.get('torch') or record.get('device') != 'cuda:0'):
        raise ValueError('Archived evaluation cohort, checkpoint, calibration or protocol differs')
    verify_selected_checkpoint(exp, report, storage)
    calibration = None
    if calibration_id is not None:
        calibration = calibration_record(report.parent / 'calibration/calibration.json', identity,
                                         config.run.subjects, calibration_profile, conf.size_splits)
    return dict(evaluation=record, calibration=calibration, storage=storage,
                training_recipe_verification='not-applicable' if exp.arm == 'released' else 'deferred',
                draw_protocol=E5_ARCHIVE_DRAW_PROTOCOL, draws='seed + ordered subject row; batch then timestep')


def archived_cases(root, provenance, subjects, shape, score):
    if read_json(root.parent / 'evaluation.json') != provenance:
        raise ValueError('Node-local map manifest differs from the archived evaluation report')
    paths = [root / f'{index:04d}.npz' for index in range(len(subjects))]
    if {path.name for path in root.glob('*.npz')} != {path.name for path in paths}:
        raise ValueError('Node-local map coverage differs from the ordered test cohort')
    for subject, path in zip(subjects, paths):
        with np.load(path, allow_pickle=False) as case:
            values = case[score]
            if (case['shape'].dtype.kind not in 'iu' or
                    not np.array_equal(case['shape'], shape) or values.shape != shape or
                    values.dtype != np.float32 or not np.isfinite(values).all() or
                    (score != 'nll' and (values < 0).any())):
                raise ValueError(f'Invalid archived score shape or values for {subject}')
            labels, brain = (unpack_mask(case[key], shape) for key in ('label', 'brain'))
            seconds = case['seconds'].item()
            if not brain.any() or not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f'Invalid brain mask or timed inference record for {subject}')
            yield values, labels, brain, seconds
