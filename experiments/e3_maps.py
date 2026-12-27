from time import perf_counter

import numpy as np
from omegaconf import OmegaConf
import torch

from andi.data.brats import MODALITIES, VOLUME_SHAPE, unpack_mask
from andi.data.loading import MRI_Volume
from andi.evaluation.evaluate import image_batches, load_model
from andi.evaluation.postprocessing import gmean
from andi.runtime.allocation import single_cuda_environment
from andi.runtime.artifacts import write_maps
from andi.runtime.records import immutable_json, record_event
from experiments.e1_inference import advance_noise
from experiments.e3_inputs import METHODS, array, manifest, stage_root
from experiments.e3_reference import (
    foreground, load_subject_samples, log_residuals, read_fit, sample_coordinates, sample_residuals,
)


def calibrated_maps(deviations, reference, delta):
    slices, _, _, height, width = deviations.shape
    maps = {method: np.empty((height, width, slices), np.float32) for method in METHODS[1:]}
    for first in range(0, slices, 8):
        last = min(first + 8, slices)
        stable = log_residuals(deviations[first:last], delta)
        for family, (center, scale) in reference.items():
            standardized = (stable - center[None, :, :, None, None]) / scale[None, :, :, None, None]
            clipped = np.maximum(standardized, 0).mean(axis=1).max(axis=1)
            np.logaddexp(np.float32(0), standardized, out=standardized)
            softplus = standardized.mean(axis=1).max(axis=1)
            maps[f'{family}_clip'][:, :, first:last] = clipped.transpose(1, 2, 0)
            maps[f'{family}_softplus'][:, :, first:last] = softplus.transpose(1, 2, 0)
    return maps


def map_arrays(config, deviations, brain, lesion, reference):
    baseline = gmean(deviations, dim=1).max(dim=1)[0].permute(1, 2, 0).numpy()
    calibrated = calibrated_maps(deviations.numpy(), reference, config.experiment.reference.delta)
    maps = dict(baseline=baseline, **calibrated)
    if any(not np.isfinite(values).all() for values in maps.values()):
        raise ValueError('E3 produced nonfinite anomaly scores')
    return dict(**maps, brain=np.packbits(brain), label=np.packbits(lesion))


def collection_plan(config, root):
    env = single_cuda_environment(include_capability=True)
    artifact = root / 'artifacts'
    if config.experiment.stage == 'sample':
        subjects = list(config.run.subjects.reference)
        immutable_json(artifact / 'manifest.json', manifest(config, root, subjects, cuda=env))
        return subjects, None
    fit_root = stage_root(config, config.experiment.inputs.fit_run)
    fit_record, reference = read_fit(config, fit_root)
    if fit_record['sample_provenance']['cuda'] != env:
        raise ValueError('Map inference CUDA environment differs from the reference samples')
    subjects = list(config.run.subjects[config.experiment.cohort])
    immutable_json(artifact / 'manifest.json', manifest(config, root, subjects, cuda=env, fit=fit_record, fit_run=str(fit_root)))
    return subjects, reference


def verify_map(path, method=None, shape=VOLUME_SHAPE):
    with np.load(path, allow_pickle=False) as saved:
        label, brain = (unpack_mask(saved[key], shape) for key in ('label', 'brain'))
        seconds = float(array(saved, 'seconds', (), np.float64))
        if seconds < 0:
            raise ValueError(f'Invalid inference time: {path}')
        methods = METHODS if method is None else (method,)
        values = {name: array(saved, name, shape, np.float32) for name in methods}
        if any(np.any(result < 0) for result in values.values()):
            raise ValueError(f'Negative anomaly score: {path}')
    return values, label, brain, seconds


@torch.no_grad()
def infer_case(config, row, subject_data, path, model, diffusion, conf, reference):
    volume, label = subject_data
    brain, lesion = foreground(volume, label)
    if brain.shape != VOLUME_SHAPE or lesion.shape != VOLUME_SHAPE:
        raise ValueError('Unexpected BraTS21 volume shape')
    if reference is None:
        coords = sample_coordinates(config, brain, lesion, row)
    batches = image_batches(volume.unsqueeze(0).to(diffusion.device), conf)
    images, = batches
    started = perf_counter()
    deviations = diffusion.normative_diffusion(model, images, conf['start'], conf['stop'],
                                              conf['pyramid'], conf['discount']).cpu()
    if reference is None:
        result = dict(coordinates=coords, samples=sample_residuals(config, deviations.numpy(), coords),
                      timesteps=np.arange(conf['start'], conf['stop']), modalities=np.asarray(MODALITIES))
    else:
        result = map_arrays(config, deviations, brain, lesion, reference)
    write_maps(path, **result, seconds=np.asarray(perf_counter() - started, dtype=np.float64))


def generate(config, attempt):
    root = attempt.parents[1]
    artifact = root / 'artifacts'
    subjects, reference = collection_plan(config, root)
    conf = OmegaConf.to_container(config.evaluation, resolve=True)
    torch.manual_seed(conf['seed'])
    torch.cuda.reset_peak_memory_stats()
    model, diffusion = load_model(conf, torch.device('cuda'))
    dataset = MRI_Volume(conf).dataset
    ids = dataset.df['BraTS21ID'].tolist()
    if [subject for subject in ids if subject in subjects] != subjects:
        raise ValueError('Dataset order differs from frozen E3 subjects')
    selected = set(subjects)
    completed = 0
    for row, subject in enumerate(ids[:ids.index(subjects[-1]) + 1]):
        path = artifact / f'{subject}.npz'
        if subject in selected and not path.exists():
            infer_case(config, row, dataset[row], path, model, diffusion, conf, reference)
        else:
            if subject in selected and reference is None:
                load_subject_samples(config, path, dataset[row], row)
            elif subject in selected:
                verify_map(path)
            advance_noise(conf, diffusion, 1)
        if subject in selected:
            completed += 1
            record_event(attempt, 'running', progress={'subjects': completed, 'expected': len(subjects)})
    immutable_json(artifact / 'complete.json', {'subjects': subjects})
    return dict(artifacts=str(artifact), progress={'subjects': completed},
                peak_cuda_bytes=torch.cuda.max_memory_allocated())
