import csv
from time import perf_counter

import numpy as np
import torch

from andi.data.brats import VOLUME_SHAPE as SHAPE
from andi.data.loading import MRI_Volume
from andi.evaluation.evaluate import image_batches
from andi.evaluation.postprocessing import gmean
from andi.runtime.artifacts import ensure_json, read_json, write_json, write_maps


def subject_ids(conf, split):
    with open(conf['split_csvs'][split]) as stream:
        ids = [row['BraTS21ID'] for row in csv.DictReader(stream)]
    if len(ids) != {'val': 62, 'test': 251}[split] or len(set(ids)) != len(ids):
        raise ValueError('Unexpected subject split')
    return ids


@torch.no_grad()
def predict(conf, model, diffusion, batches, configs, sparse=False):
    steps = sorted({t for selected in configs.values() for t in selected}) if sparse else list(range(conf['start'], conf['stop']))
    maps = {name: np.empty(SHAPE, np.float32) for name in configs}
    torch.cuda.synchronize()
    started = perf_counter()
    deviations = torch.cat([
        diffusion.normative_diffusion(model, images, conf['start'], conf['stop'],
                                      conf['pyramid'], conf['discount'],
                                      timesteps=steps if sparse else None).cpu()
        for images in batches
    ], dim=0)
    for name, selected in configs.items():
        values = deviations if selected == steps else deviations[:, [steps.index(t) for t in selected]]
        result = gmean(values, dim=1).max(dim=1)[0].permute(1, 2, 0)
        maps[name][:] = result.numpy()
    torch.cuda.synchronize()
    seconds = perf_counter() - started
    if any(not np.isfinite(values).all() for values in maps.values()):
        raise ValueError('Nonfinite anomaly map')
    return maps, seconds, deviations


def advance_noise(conf, diffusion, subjects):
    template = torch.empty((1, 4, *SHAPE), device=diffusion.device)
    batches = image_batches(template, conf)
    for _ in range(subjects):
        for images in batches:
            for _ in reversed(range(conf['start'], conf['stop'])):
                torch.randn_like(images)


def sample_logs(deviations, volume, row):
    rng = np.random.default_rng(4813 + row)
    rng.choice(np.prod(SHAPE), 32768, replace=False)
    brain = volume.gt(0).any(dim=0).numpy()
    coords = rng.choice(np.flatnonzero(brain), 8192, replace=False)
    x, y, z = np.unravel_index(coords, SHAPE)
    return deviations[z, :, :, x, y].log().permute(1, 2, 0).numpy()


def infer(conf, model, diffusion, root, split, ids, configs, calibration=False, sparse=False):
    all_ids = subject_ids(conf, split)
    loader = MRI_Volume(conf).dataset
    design = dict(subjects=ids, configs=configs)
    ensure_json(root / 'design.json', design)
    for row, subject in enumerate(all_ids):
        if subject in ids:
            infer_subject(conf, model, diffusion, root, loader, row, subject, configs, calibration, sparse)
        else:
            advance_noise(conf, diffusion, 1)
        if subject == ids[-1]:
            break


def infer_subject(conf, model, diffusion, root, dataset, row, subject, configs, calibration, sparse):
    path = root / f'{subject}.npz'
    if path.exists():
        verify_saved_maps(path, configs, calibration)
        advance_noise(conf, diffusion, 1)
        return
    volume, label = dataset[row]
    batches = image_batches(volume.unsqueeze(0).to(diffusion.device), conf)
    maps, seconds, deviations = predict(conf, model, diffusion, batches, configs, sparse=sparse)
    if calibration:
        write_maps(path, logs=sample_logs(deviations, volume, row))
    else:
        write_maps(path, **maps, label=np.packbits(label.numpy()))
    del deviations
    write_json(root / f'{subject}.json', dict(subject=subject, inference_s=seconds))
    print(f'{subject}: {seconds:.2f} s', flush=True)


def verify_saved_maps(path, configs, calibration=False):
    with np.load(path, allow_pickle=False) as saved:
        verify_map_arrays(saved, configs, path, calibration)


def verify_map_arrays(saved, configs, path, calibration=False):
    if calibration:
        if saved['logs'].shape != (len(configs['baseline']), 4, 8192):
            raise ValueError(f'Incomplete calibration sample: {path}')
    else:
        if set(saved.files) != set(configs) | {'label'}:
            raise ValueError(f'Incomplete schedule coverage: {path}')
        for name in configs:
            if saved[name].shape != SHAPE or saved[name].dtype != np.float32 or not np.isfinite(saved[name]).all():
                raise ValueError(f'Invalid map: {path}, {name}')
        if saved['label'].shape != ((np.prod(SHAPE) + 7) // 8,):
            raise ValueError(f'Incomplete label: {path}')


def preflight(conf, model, diffusion, output):
    volume, _ = MRI_Volume(conf).dataset[0]
    batches = image_batches(volume.unsqueeze(0).to(diffusion.device), conf)
    state = torch.cuda.get_rng_state()
    base = list(range(conf['start'], conf['stop']))
    configs = {'baseline': base, 'subset': base[::5]}
    maps, seconds, deviations = predict(conf, model, diffusion, batches, configs)
    after = torch.cuda.get_rng_state()
    expected = gmean(deviations, dim=1).max(dim=1)[0].permute(1, 2, 0).numpy()
    np.testing.assert_array_equal(maps['baseline'], expected)
    del deviations
    torch.cuda.set_rng_state(state)
    sparse, _, deviations = predict(conf, model, diffusion, batches, {'subset': configs['subset']}, sparse=True)
    np.testing.assert_allclose(sparse['subset'], maps['subset'], atol=1e-10, rtol=1e-5)
    torch.testing.assert_close(torch.cuda.get_rng_state(), after, atol=0, rtol=0)
    del deviations
    torch.cuda.set_rng_state(state)
    advance_noise(conf, diffusion, 1)
    torch.testing.assert_close(torch.cuda.get_rng_state(), after, atol=0, rtol=0)
    write_json(output / 'preflight.json', dict(subject=subject_ids(conf, 'val')[0], seconds=seconds,
               sparse_max_abs=float(np.abs(sparse['subset'] - maps['subset']).max()),
               author_stream_end_state_matches=True))


def time_schedule(conf, model, diffusion, batches, name, steps, state, after, expected):
    torch.cuda.set_rng_state(state)
    torch.cuda.reset_peak_memory_stats()
    maps, seconds, deviations = predict(conf, model, diffusion, batches, {name: steps}, sparse=True)
    del deviations
    torch.testing.assert_close(torch.cuda.get_rng_state(), after, atol=0, rtol=0)
    np.testing.assert_allclose(maps[name], expected, rtol=1e-5, atol=1e-10)
    return seconds, torch.cuda.max_memory_allocated(), float(np.abs(maps[name] - expected).max())


def timing(conf, model, diffusion, output, configs, ids):
    if conf['timing_subjects'] != 8 or conf['timing_warmups'] != 1 or conf['timing_repetitions'] != 3 or len(configs) != 5:
        raise ValueError('Controlled benchmark requires eight subjects, five frozen schedules, one warm-up and three repeats')
    panel = [ids[i] for i in np.linspace(0, len(ids) - 1, conf['timing_subjects'], dtype=int)]
    ensure_json(output / 'timing/protocol.json', dict(subjects=panel, configs=configs,
                warmups_per_schedule=1, measured_repetitions=3,
                timing_boundary='synchronized model calls, skipped noise draws, CPU transfer and temporal/modality aggregation; excludes input preparation, output writes, parity assertions and scoring',
                parameter_dtype=str(next(model.parameters()).dtype), tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                tf32_cudnn=torch.backends.cudnn.allow_tf32, seed=conf['seed'],
                references='transient in-memory dense125 reference maps; never persisted'))
    dataset = MRI_Volume(conf).dataset
    for row, subject in enumerate(ids):
        path = output / 'timing' / f'{subject}.json'
        if subject not in panel or path.exists():
            advance_noise(conf, diffusion, 1)
        else:
            started = perf_counter()
            volume, _ = dataset[row]
            batches = image_batches(volume.unsqueeze(0).to(diffusion.device), conf)
            torch.cuda.synchronize()
            preparation = perf_counter() - started
            state = torch.cuda.get_rng_state()
            reference, _, deviations = predict(conf, model, diffusion, batches, configs)
            after = torch.cuda.get_rng_state()
            del deviations
            results = {name: dict(samples_s=[], peaks=[], max_abs=0.0) for name in configs}
            methods = list(configs)
            for repetition in range(1 + conf['timing_repetitions']):
                order = np.roll(np.arange(len(methods)), panel.index(subject) + repetition)
                for index in order:
                    name = methods[index]
                    seconds, peak, difference = time_schedule(conf, model, diffusion, batches, name,
                                               configs[name], state, after, reference[name])
                    results[name]['max_abs'] = max(results[name]['max_abs'], difference)
                    if repetition:
                        results[name]['samples_s'].append(seconds)
                        results[name]['peaks'].append(peak)
            for result in results.values():
                result['inference_s'] = float(np.median(result['samples_s']))
                result['total_s'] = result['inference_s'] + preparation
                result['peak_cuda_bytes'] = max(result.pop('peaks'))
            del reference
            torch.cuda.set_rng_state(after)
            write_json(path, dict(subject=subject, results=results, rng_end_state_matches=True))
            print(f'Controlled timing complete: {subject}', flush=True)
        if subject == panel[-1]:
            break
    summarize_timing(output, configs, panel)


def summarize_timing(output, configs, panel):
    rows = [read_json(output / 'timing' / f'{subject}.json')['results'] for subject in panel]
    results = {}
    for name in configs:
        seconds = np.array([row[name]['inference_s'] for row in rows])
        results[name] = dict(median_inference_s=float(np.median(seconds)),
                             inference_iqr_s=np.quantile(seconds, [.25, .75]).tolist(),
                             median_total_s=float(np.median([row[name]['total_s'] for row in rows])),
                             median_peak_cuda_gib=float(np.median([row[name]['peak_cuda_bytes'] for row in rows]) / 2**30))
        results[name]['inference_speedup'] = results['baseline']['median_inference_s'] / results[name]['median_inference_s']
    write_json(output / 'timing/results.json', dict(subjects=panel, results=results))


@torch.no_grad()
def candidate_preflight(conf, model, diffusion, output):
    from andi.evaluation.evaluate import score_saved_maps

    design = read_json(output / 'candidates.json')
    configs = {name: design['configs'][name] for name in ('baseline', 'k25_random73', 'k75_t')}
    subject = subject_ids(conf, 'val')[0]
    volume, label = MRI_Volume(conf).dataset[0]
    batches = image_batches(volume.unsqueeze(0).to(diffusion.device), conf)
    state = torch.cuda.get_rng_state()
    dense, _, deviations = predict(conf, model, diffusion, batches, configs)
    after = torch.cuda.get_rng_state()
    del deviations
    differences = {}
    for name, steps in configs.items():
        torch.cuda.set_rng_state(state)
        sparse, _, deviations = predict(conf, model, diffusion, batches, {name: steps}, sparse=True)
        del deviations
        np.testing.assert_allclose(sparse[name], dense[name], rtol=1e-5, atol=1e-10)
        torch.testing.assert_close(torch.cuda.get_rng_state(), after, atol=0, rtol=0)
        differences[name] = float(np.abs(sparse[name] - dense[name]).max())
    root = output / 'candidate-preflight'
    write_maps(root / f'{subject}.npz', **dense, label=np.packbits(label.numpy()))
    results = score_saved_maps(conf, root, [subject], configs, root / 'metrics', SHAPE)
    write_json(root / 'passed.json', dict(subject=subject, max_abs=differences,
               rng_matches=True, results=results, test_subjects_processed=0))
    (root / f'{subject}.npz').unlink()
