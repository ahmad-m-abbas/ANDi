from contextlib import contextmanager
import os
from time import perf_counter

import numpy as np
import torch
from scipy.ndimage import generate_binary_structure
from skimage.filters import threshold_yen

from andi.data.loading import MRI_Volume
from andi.evaluation.evaluate import image_batches
from andi.evaluation.postprocessing import median_filter_3D, norm_tensor, bin_dilation
from andi.runtime.artifacts import ensure_json, read_json, write_json, write_maps
from experiments.e1_inference import advance_noise, predict


def postprocess(raw, conf):
    filtered = norm_tensor(median_filter_3D(torch.from_numpy(raw).unsqueeze(0).clone(), kernelsize=5))
    threshold = threshold_yen(filtered[0].numpy())
    mask = torch.where(filtered > threshold, 1.0, 0.0)
    mask = bin_dilation(mask, generate_binary_structure(conf['rank'], conf['connectivity']))
    return filtered[0].numpy(), np.packbits(mask.numpy().astype(bool))


def event_pair():
    return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


@contextmanager
def component_profile(model, diffusion, stats):
    unet, noise, stack = [], [], []
    original_noise = diffusion.noise_images
    original_diffusion = diffusion.normative_diffusion

    def before(module, args):
        pair = event_pair()
        pair[0].record()
        stack.append(pair)

    def after(module, args, output):
        pair = stack.pop()
        pair[1].record()
        unet.append(pair)

    def noise_images(*args, **kwargs):
        pair = event_pair()
        pair[0].record()
        value = original_noise(*args, **kwargs)
        pair[1].record()
        noise.append(pair)
        return value

    def normative(*args, **kwargs):
        torch.cuda.synchronize()
        started = perf_counter()
        pair = event_pair()
        pair[0].record()
        value = original_diffusion(*args, **kwargs)
        pair[1].record()
        pair[1].synchronize()
        stats['diffusion_wall_s'] = stats.get('diffusion_wall_s', 0) + perf_counter() - started
        stats['diffusion_stream_span_s'] = stats.get('diffusion_stream_span_s', 0) + pair[0].elapsed_time(pair[1]) / 1000
        return value

    pre = model.register_forward_pre_hook(before)
    post = model.register_forward_hook(after)
    diffusion.noise_images = noise_images
    diffusion.normative_diffusion = normative
    try:
        yield
        torch.cuda.synchronize()
        stats['unet_cuda_s'] = sum(a.elapsed_time(b) for a, b in unet) / 1000
        stats['noise_cuda_s'] = sum(a.elapsed_time(b) for a, b in noise) / 1000
        stats['unet_calls'] = len(unet)
        stats['other_diffusion_stream_s'] = stats['diffusion_stream_span_s'] - stats['unet_cuda_s'] - stats['noise_cuda_s']
    finally:
        pre.remove()
        post.remove()
        diffusion.noise_images = original_noise
        diffusion.normative_diffusion = original_diffusion


@torch.no_grad()
def execute(conf, model, diffusion, dataset, row, name, steps, path):
    torch.cuda.synchronize()
    started = perf_counter()
    volume, _ = dataset[row]
    loaded = perf_counter()
    batches = image_batches(volume.unsqueeze(0).to(diffusion.device), conf)
    torch.cuda.synchronize()
    transferred = perf_counter()
    maps, prediction, deviations = predict(conf, model, diffusion, batches, {name: steps}, sparse=True)
    del deviations
    predicted = perf_counter()
    filtered, mask = postprocess(maps[name], conf)
    processed = perf_counter()
    write_maps(path, raw=maps[name], mf5=filtered, mask=mask)
    with path.open('rb') as stream:
        os.fsync(stream.fileno())
    finished = perf_counter()
    metrics = dict(total_s=finished-started, input_loading_preprocessing_s=loaded-started,
                   input_h2d_s=transferred-loaded, prediction_s=prediction,
                   mf5_normalization_yen_dilation_s=processed-predicted,
                   compression_write_fsync_s=finished-processed)
    path.unlink()
    return maps[name], mask, metrics


@torch.no_grad()
def run_components(args, conf):
    from experiments.e1_pipeline import load_frozen_test_design, prepare_inference

    ids, configs = load_frozen_test_design(conf, args.output)
    if len(configs) != 5 or conf['timing_subjects'] != 8:
        raise ValueError('Benchmark requires five frozen schedules and eight subjects')
    panel = [ids[i] for i in np.linspace(0, len(ids)-1, 8, dtype=int)]
    ensure_json(args.output / 'component-protocol.json', dict(subjects=panel, configs=configs, seed=73,
                warmups=1, repetitions=3, passes='uninstrumented total, then paired instrumented breakdown',
                total_boundary='existing MRI loader (including unused label I/O), preprocessing, H2D, prediction, per-volume MF5 normalization/Yen/dilation, compressed output and file fsync; excludes model startup and label-dependent evaluation',
                cache_policy='warm-cache repeated deployment benchmark; reference pass precedes warm-up',
                normalization='per-volume deployment postprocessing; does not replace cohort-normalized accuracy evaluation',
                component_boundary='CUDA event U-Net/noise spans; remaining diffusion stream span includes host launch gaps; prediction residual combines transfer and aggregation; component medians are not summed',
                reference_policy='in memory only; one scratch output removed after each execution'))
    started = perf_counter()
    model, diffusion = prepare_inference(conf, args.output)
    torch.cuda.synchronize()
    write_json(args.output / 'startup.json', dict(model_startup_s=perf_counter()-started))
    dataset = MRI_Volume(conf).dataset
    methods = list(configs)
    scratch = args.output / 'scratch' / 'output.npz'
    for row, subject in enumerate(ids):
        if subject not in panel:
            advance_noise(conf, diffusion, 1)
            continue
        state = torch.cuda.get_rng_state()
        volume, _ = dataset[row]
        batches = image_batches(volume.unsqueeze(0).to(diffusion.device), conf)
        reference, _, deviations = predict(conf, model, diffusion, batches, configs)
        after = torch.cuda.get_rng_state()
        del deviations, batches, volume
        masks = {name: postprocess(raw, conf)[1] for name, raw in reference.items()}
        results = {name: [] for name in configs}
        for repetition in range(4):
            for index in np.roll(np.arange(5), panel.index(subject)+repetition):
                name = methods[index]
                torch.cuda.set_rng_state(state)
                raw, mask, total = execute(conf, model, diffusion, dataset, row, name, configs[name], scratch)
                torch.testing.assert_close(torch.cuda.get_rng_state(), after, atol=0, rtol=0)
                np.testing.assert_allclose(raw, reference[name], rtol=1e-5, atol=1e-10)
                np.testing.assert_array_equal(mask, masks[name])
                torch.cuda.set_rng_state(state)
                components = {}
                with component_profile(model, diffusion, components):
                    raw, mask, detailed = execute(conf, model, diffusion, dataset, row, name, configs[name], scratch)
                torch.testing.assert_close(torch.cuda.get_rng_state(), after, atol=0, rtol=0)
                np.testing.assert_allclose(raw, reference[name], rtol=1e-5, atol=1e-10)
                np.testing.assert_array_equal(mask, masks[name])
                components['transfer_aggregation_other_s'] = max(0.0, detailed['prediction_s']-components['diffusion_wall_s'])
                if components['unet_calls'] != len(configs[name]):
                    raise ValueError('Unexpected U-Net call count')
                if repetition:
                    results[name].append(dict(uninstrumented=total, instrumented=dict(**detailed, **components)))
        torch.cuda.set_rng_state(after)
        write_json(args.output / 'subjects' / f'{subject}.json', dict(results=results, parity_passed=True, rng_passed=True))
        del reference, masks, raw, mask
        print(f'Components complete: {subject}', flush=True)
    summary = {}
    for name in configs:
        records = [read_json(args.output / 'subjects' / f'{subject}.json')['results'][name] for subject in panel]
        metrics = {}
        for group in ['uninstrumented', 'instrumented']:
            metrics[group] = {key: float(np.median([np.median([trial[group][key] for trial in record]) for record in records])) for key in records[0][0][group]}
        summary[name] = metrics
    for name, metrics in summary.items():
        metrics['overall_speedup'] = summary['baseline']['uninstrumented']['total_s'] / metrics['uninstrumented']['total_s']
        metrics['unet_speedup'] = summary['baseline']['instrumented']['unet_cuda_s'] / metrics['instrumented']['unet_cuda_s']
    write_json(args.output / 'results.json', dict(subjects=panel, results=summary, all_parity_checks_passed=True))
