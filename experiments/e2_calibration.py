from pathlib import Path

import numpy as np
from scipy.ndimage import grey_dilation
import torch
from omegaconf import OmegaConf

from andi.data.loading import MRI_Volume
from andi.evaluation.evaluate import image_batches, load_model
from andi.runtime.artifacts import read_json
from andi.runtime.allocation import single_cuda_environment
from andi.runtime.records import immutable_json, record_event
from experiments.e1_inference import advance_noise, predict
from experiments.e2_inputs import (
    calibration_identity, dilation, filter_scores, load_template, template_manifest, threshold_grid,
)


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


def synthetic_input(path, volume, healthy, brain, recipe):
    mask, ignored, parameters = load_template(path, tuple(volume.shape[1:]))
    retained = mask & healthy & ~ignored
    valid = (brain | retained) & healthy & ~ignored
    modified = modified_volume(volume, retained, recipe, parameters)
    if not retained.any() or not (modified != volume).any():
        raise ValueError(f'No eligible changed input on lesion-free slices: {path}')
    return modified, retained, valid, int(mask.sum())


def threshold_dice(scores, truth, valid, grid):
    positive = np.sort(scores[truth])
    eligible = np.sort(scores[valid])
    tp = positive.size - np.searchsorted(positive, grid, side='right')
    predicted = eligible.size - np.searchsorted(eligible, grid, side='right')
    return 2 * tp / (positive.size + predicted)


def curves(scores, truth, valid, grid, kernels, structure):
    results = []
    for kernel in kernels:
        filtered = filter_scores(scores, kernel)
        dilated = grey_dilation(filtered, footprint=structure, mode='constant', cval=-np.inf)
        results.append([threshold_dice(values, truth, valid, grid) for values in (filtered, dilated)])
    return results


def fit(calibration, validation, grid):
    mean_curves = np.asarray(calibration).mean(axis=(0, 1))
    best = mean_curves.argmax(axis=-1)
    heldout = np.asarray(validation).mean(axis=(0, 1))
    return dict(threshold_grid=grid.tolist(), thresholds=grid[best].tolist(),
                calibration_mean_dice_grid=mean_curves.tolist(),
                validation_mean_dice=np.take_along_axis(heldout, best[..., None], axis=-1)[..., 0].tolist())


def fit_results(calibration, validation, grid, recipes=()):
    result = fit(calibration, validation, grid)
    if recipes:
        result['technique_fits'] = {
            recipe: fit(calibration[:, index:index + 1], validation, grid)
            for index, recipe in enumerate(recipes)
        }
    return result


def subject_curves(config, volume, label, directory, subject, score, grid, structure):
    healthy = ~label.numpy().any(axis=(0, 1))
    volume = volume.masked_fill(torch.from_numpy(~healthy), 0)
    brain = volume.gt(0).any(dim=0).numpy()
    noise = torch.cuda.get_rng_state()
    clean = score(volume)
    next_noise = torch.cuda.get_rng_state()
    rows = []
    for recipe in config.experiment.recipes:
        path = directory / f'{subject}_{recipe}.npz'
        changed, truth, valid, original_count = synthetic_input(path, volume, healthy, brain, recipe)
        torch.cuda.set_rng_state(noise)
        scores = score(changed)
        torch.testing.assert_close(torch.cuda.get_rng_state(), next_noise, rtol=0, atol=0)
        unchanged = ~(changed != volume).flatten(0, 2).any(dim=0).numpy()
        np.testing.assert_allclose(scores[..., unchanged], clean[..., unchanged], rtol=1e-5, atol=1e-10)
        values = curves(scores, truth, valid, grid, config.experiment.kernels, structure)
        rows.append(dict(recipe=recipe, original_voxels=original_count, eligible_voxels=int(truth.sum()),
                         curves=np.asarray(values).tolist()))
    return rows


def collect(config, attempt, directory, grid):
    conf = OmegaConf.to_container(config.evaluation, resolve=True)
    roles = config.run.subjects
    selected = set(roles.calibration) | set(roles.validation)
    root = attempt.parents[1]
    immutable_json(root / 'cuda.json', single_cuda_environment())
    torch.manual_seed(conf['seed'])
    torch.cuda.reset_peak_memory_stats()
    model, diffusion = load_model(conf, torch.device('cuda'))
    dataset = MRI_Volume(conf).dataset
    ids = dataset.df['BraTS21ID'].tolist()
    steps = list(range(conf['start'], conf['stop']))
    structure = dilation(config)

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
            cases = subject_curves(config, volume, label, directory, subject, score, grid, structure)
            immutable_json(path, cases)
            completed += 1
            record_event(attempt, 'running', progress={'new_subjects': completed, 'selected_subjects': len(selected)})
        if row == last_row:
            break


def calibrate(config, attempt):
    root = attempt.parents[1]
    directory = Path(config.experiment.inputs.templates)
    immutable_json(root / 'template-manifest.json', template_manifest(config, directory))
    roles = config.run.subjects
    grid = threshold_grid(config)
    collect(config, attempt, directory, grid)

    identity = calibration_identity(config)
    recipes = identity['recipes']

    def read_cases(ids):
        data = []
        for subject in ids:
            rows = read_json(root / 'calibration-cases' / f'{subject}.json')
            if [row['recipe'] for row in rows] != recipes:
                raise ValueError(f'Unexpected recipe order or coverage: {subject}')
            data.append([row['curves'] for row in rows])
        values = np.asarray(data)
        shape = (len(ids), len(recipes), len(identity['kernels']), len(identity['rules']), len(grid))
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError('Invalid synthetic calibration curves')
        return values

    recipe_fits = recipes if config.experiment.fit_by_recipe else ()
    result = fit_results(read_cases(roles.calibration), read_cases(roles.validation), grid, recipe_fits)
    path = root / 'calibration.json'
    immutable_json(path, identity | result | {'run_id': config.run.run_id})
    fits = {'': result, **{f'{name}/': fit for name, fit in result.get('technique_fits', {}).items()}}
    metrics = {f'{prefix}mf{kernel}/{rule}/synthetic_validation_dice': value
               for prefix, fit_result in fits.items()
               for kernel, values in zip(identity['kernels'], fit_result['validation_mean_dice'])
               for rule, value in zip(identity['rules'], values)}
    progress = dict(calibration_subjects=len(roles.calibration), validation_subjects=len(roles.validation),
                    test_subjects=0)
    return dict(calibration=str(path), metrics=metrics, progress=progress,
                peak_cuda_bytes=torch.cuda.max_memory_allocated())
