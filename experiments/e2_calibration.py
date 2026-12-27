import json
from pathlib import Path

import numpy as np
from scipy.ndimage import generate_binary_structure, grey_dilation, median_filter
import torch
from omegaconf import OmegaConf

from andi.data.loading import MRI_Volume
from andi.evaluation.evaluate import image_batches, load_model
from andi.runtime.artifacts import read_json
from andi.runtime.records import immutable_json, record_event
from experiments.e1_inference import SHAPE, advance_noise, predict
from experiments.e2 import CHECKPOINT_ID, KERNELS, SCALE, ordered_ids


RECIPES = ('hyper', 'multi', 'patch')
TEMPLATE_VERSION = 'archived-mask-replay-v1'
THRESHOLDS = np.geomspace(1e-6, 1e-3, 61).astype(np.float32)
DILATION = generate_binary_structure(3, 1)


def modified_volume(volume, mask, recipe, parameters):
    if recipe == 'patch':
        shift = parameters['shift']
        if len(shift) != 3 or any(type(value) is not int for value in shift):
            raise ValueError('Patch requires three integer offsets')
        modified = torch.roll(volume, tuple(shift), (1, 2, 3))
    else:
        amplitude = torch.as_tensor(parameters['amp'], dtype=volume.dtype)
        expected = 4 if recipe == 'hyper' else 1
        if amplitude.numel() != expected or not torch.isfinite(amplitude).all():
            raise ValueError(f'Invalid amplitudes for {recipe}')
        modified = (volume + amplitude.reshape(expected, 1, 1, 1)).clamp(0, 1)
    return torch.where(torch.from_numpy(mask)[None], modified, volume)


def unpack_mask(packed):
    if packed.dtype != np.uint8 or packed.shape != ((np.prod(SHAPE) + 7) // 8,):
        raise ValueError('Invalid packed template mask')
    return np.unpackbits(packed, count=np.prod(SHAPE)).reshape(SHAPE).astype(bool)


def synthetic_input(path, volume, healthy, brain, recipe):
    with np.load(path, allow_pickle=False) as saved:
        mask = unpack_mask(saved['mask'])
        ignored = unpack_mask(saved['ignore'])
        slices = saved['z']
        parameters = json.loads(saved['params'].item())
    if (slices.ndim != 1 or slices.dtype.kind not in 'iu' or np.any(slices < 0)
            or np.any(slices >= SHAPE[-1]) or not np.isin(np.flatnonzero(mask.any(axis=(0, 1))), slices).all()):
        raise ValueError(f'Invalid changed-slice support: {path}')
    retained = mask & healthy & ~ignored
    valid = (brain | retained) & healthy & ~ignored
    modified = modified_volume(volume, retained, recipe, parameters)
    if not retained.any() or not (modified != volume).any():
        raise ValueError(f'No eligible changed input on lesion-free slices: {path}')
    return modified, retained, valid, int(mask.sum())


def threshold_dice(scores, truth, valid):
    positive = np.sort(scores[truth])
    eligible = np.sort(scores[valid])
    tp = positive.size - np.searchsorted(positive, THRESHOLDS, side='right')
    predicted = eligible.size - np.searchsorted(eligible, THRESHOLDS, side='right')
    return 2 * tp / (positive.size + predicted)


def curves(scores, truth, valid):
    results = []
    for kernel in KERNELS:
        filtered = median_filter(scores, size=kernel) if kernel else scores
        dilated = grey_dilation(filtered, footprint=DILATION, mode='constant', cval=-np.inf)
        results.append([threshold_dice(filtered, truth, valid), threshold_dice(dilated, truth, valid)])
    return results


def fit(calibration, validation):
    mean_curves = np.asarray(calibration).mean(axis=(0, 1))
    best = mean_curves.argmax(axis=-1)
    heldout = np.asarray(validation).mean(axis=(0, 1))
    return dict(threshold_grid=THRESHOLDS.tolist(), thresholds=THRESHOLDS[best].tolist(),
                calibration_mean_dice_grid=mean_curves.tolist(),
                validation_mean_dice=np.take_along_axis(heldout, best[..., None], axis=-1)[..., 0].tolist())


def subject_curves(volume, label, directory, subject, score):
    healthy = ~label.numpy().any(axis=(0, 1))
    volume = volume.masked_fill(torch.from_numpy(~healthy), 0)
    brain = volume.gt(0).any(dim=0).numpy()
    noise = torch.cuda.get_rng_state()
    clean = score(volume)
    next_noise = torch.cuda.get_rng_state()
    rows = []
    for recipe in RECIPES:
        path = directory / f'{subject}_{recipe}.npz'
        changed, truth, valid, original_count = synthetic_input(path, volume, healthy, brain, recipe)
        torch.cuda.set_rng_state(noise)
        scores = score(changed)
        torch.testing.assert_close(torch.cuda.get_rng_state(), next_noise, rtol=0, atol=0)
        unchanged = ~(changed != volume).any(dim=(0, 1, 2)).numpy()
        np.testing.assert_allclose(scores[..., unchanged], clean[..., unchanged], rtol=1e-5, atol=1e-10)
        rows.append(dict(recipe=recipe, original_voxels=original_count, eligible_voxels=int(truth.sum()),
                         curves=np.asarray(curves(scores, truth, valid)).tolist()))
    return rows


def calibration_identity(config):
    roles = config.run.subjects
    return dict(checkpoint=CHECKPOINT_ID, checkpoint_path=config.evaluation.model,
                draw_protocol=config.run.draw_protocol, inference_seed=config.run.seed,
                holdout_seed=config.experiment.holdout_seed, score_scale=SCALE,
                timesteps=list(range(config.evaluation.start, config.evaluation.stop)),
                kernels=list(KERNELS), rules=['fixed', 'fixed+dilation'], recipes=list(RECIPES),
                support='lesion-free axial slices with archived ignore mask',
                template_version=TEMPLATE_VERSION, template_directory=config.experiment.inputs.templates,
                calibration_subjects=list(roles.calibration), validation_subjects=list(roles.validation),
                preflight=config.experiment.preflight)


def collect(config, attempt, directory):
    conf = OmegaConf.to_container(config.evaluation, resolve=True)
    ids = ordered_ids(config.data.validation_split, 62)
    roles = config.run.subjects
    selected = set(roles.calibration) | set(roles.validation)
    root = attempt.parents[1]
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('E2 synthetic inference requires one allocated CUDA device')
    immutable_json(root / 'cuda.json', dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                                             cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version()))
    torch.manual_seed(conf['seed'])
    torch.cuda.reset_peak_memory_stats()
    model, diffusion = load_model(conf, torch.device('cuda'))
    dataset = MRI_Volume(conf).dataset
    steps = list(range(conf['start'], conf['stop']))

    def score(volume):
        batches = image_batches(volume.unsqueeze(0).to(diffusion.device), conf)
        return predict(conf, model, diffusion, batches, {'baseline': steps})[0]['baseline']

    completed = 0
    last_row = max(ids.index(subject) for subject in selected)
    for row, subject in enumerate(ids):
        path = root / 'calibration-cases' / f'{subject}.json'
        if subject not in selected or path.exists():
            advance_noise(conf, diffusion, 1)
        else:
            volume, label = dataset[row]
            immutable_json(path, subject_curves(volume, label, directory, subject, score))
            completed += 1
            record_event(attempt, 'running', progress={'new_subjects': completed, 'selected_subjects': len(selected)})
        if row == last_row:
            break


def calibrate(config, attempt):
    root = attempt.parents[1]
    directory = Path(config.experiment.inputs.templates)
    templates = read_json(directory / 'manifest.json')
    roles = config.run.subjects
    filenames = {f'{subject}_{recipe}.npz' for subject in [*roles.calibration, *roles.validation] for recipe in RECIPES}
    if templates['version'] != TEMPLATE_VERSION or not filenames <= templates['files'].keys():
        raise ValueError('Archived template coverage does not match the E2 cohort')
    for filename in filenames:
        if not (directory / filename).is_file():
            raise FileNotFoundError(directory / filename)
    immutable_json(root / 'template-manifest.json', templates)
    collect(config, attempt, directory)

    def read_cases(ids):
        return [[row['curves'] for row in read_json(root / 'calibration-cases' / f'{subject}.json')]
                for subject in ids]

    result = fit(read_cases(roles.calibration), read_cases(roles.validation))
    path = root / 'calibration.json'
    identity = calibration_identity(config)
    immutable_json(path, identity | result | {'run_id': config.run.run_id})
    metrics = {f'mf{kernel}/{rule}/synthetic_validation_dice': value
               for kernel, values in zip(KERNELS, result['validation_mean_dice'])
               for rule, value in zip(identity['rules'], values)}
    return dict(calibration=str(path), metrics=metrics, progress={'calibration_subjects': len(roles.calibration),
                                                'validation_subjects': len(roles.validation), 'test_subjects': 0},
                peak_cuda_bytes=torch.cuda.max_memory_allocated())
