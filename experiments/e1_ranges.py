from pathlib import Path
import resource

import numpy as np
import torch

from andi.evaluation.evaluate import cached_scores, score_saved_maps
from andi.runtime.artifacts import ensure_json, read_json, write_json
from experiments.e1_inference import SHAPE, infer, subject_ids, verify_saved_maps
from experiments.e1_selection import uniform


def pilot_design(conf):
    if conf['range_pilot_subjects'] != 2 or conf['range_windows'].get('original') != [75, 200]:
        raise ValueError('Pilot requires two selection subjects and original control')
    subjects = subject_ids(conf, 'val')[conf['calibration_subjects']:][:2]
    windows = {}
    for name, (start, stop) in conf['range_windows'].items():
        if not name.isidentifier() or not 1 <= start < stop <= conf['noise_steps'] or stop - start != 125:
            raise ValueError('Range must contain exactly 125 supported timesteps')
        base = list(range(start, stop))
        windows[name] = dict(start=start, stop=stop, configs=dict(
            baseline=base, uniform25=uniform(base, 25, np.arange(conf['noise_steps']))))
    return dict(subjects=subjects, windows=windows,
                noise_pairing='author seed73; relative descending position, not absolute timestep')


def verify_control(root, reference, subjects):
    differences = {}
    for subject in subjects:
        with np.load(root / f'{subject}.npz', allow_pickle=False) as actual, np.load(reference / f'{subject}.npz', allow_pickle=False) as old:
            np.testing.assert_array_equal(actual['label'], old['label'])
            for name, previous in [('baseline', 'baseline'), ('uniform25', 'k25_t')]:
                np.testing.assert_allclose(actual[name], old[previous], rtol=1e-5, atol=1e-10)
                differences[f'{subject}/{name}'] = float(np.abs(actual[name] - old[previous]).max())
    return differences


def run_range_pilot_gpu(args, conf):
    from experiments.e1_pipeline import prepare_inference

    design = pilot_design(conf)
    ensure_json(args.output / 'range-design.json', design)
    states, peaks = [], {}
    for name, window in design['windows'].items():
        local = conf | dict(start=window['start'], stop=window['stop'])
        root = args.output / name
        model, diffusion = prepare_inference(local, root)
        torch.cuda.reset_peak_memory_stats()
        infer(local, model, diffusion, root / 'maps', 'val', design['subjects'], window['configs'])
        states.append(torch.cuda.get_rng_state())
        peaks[name] = torch.cuda.max_memory_allocated()
        del model, diffusion
    for state in states[1:]:
        torch.testing.assert_close(state, states[0], atol=0, rtol=0)
    differences = verify_control(args.output / 'original/maps', Path(conf['range_reference_maps']), design['subjects'])
    write_json(args.output / 'gpu-passed.json', dict(design=design, control_max_abs=differences,
               rng_end_states_match=True, peak_cuda_bytes=peaks,
               host_max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               test_subjects_processed=0))


def run_range_pilot_cpu(args, conf):
    design = pilot_design(conf)
    gpu = read_json(args.output / 'gpu-passed.json')
    if gpu['design'] != design or not gpu['rng_end_states_match']:
        raise ValueError('GPU pilot evidence differs')
    results = {}
    for name, window in design['windows'].items():
        root = args.output / name
        configs = window['configs']
        if read_json(root / 'maps/design.json') != dict(subjects=design['subjects'], configs=configs):
            raise ValueError('Pilot map design differs')
        for subject in design['subjects']:
            verify_saved_maps(root / 'maps' / f'{subject}.npz', configs)
        results[name] = score_saved_maps(conf, root / 'maps', design['subjects'], configs, root / 'metrics', SHAPE)
        for candidate in configs:
            if cached_scores(conf, root / 'metrics' / candidate, (3, 5)) != results[name][candidate]:
                raise ValueError('Incomplete scores; pilot maps retained')
    write_json(args.output / 'cpu-passed.json', dict(design=design, results=results,
               host_max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               test_subjects_processed=0))
    for name in design['windows']:
        for subject in design['subjects']:
            (args.output / name / 'maps' / f'{subject}.npz').unlink()
    write_json(args.output / 'maps-discarded.json', dict(subjects=design['subjects'], windows=list(design['windows'])))


def main_range_design(args, conf):
    design = pilot_design(conf)
    if args.candidate not in design['windows']:
        raise ValueError('Choose an approved range name')
    subjects = subject_ids(conf, 'val')[conf['calibration_subjects']:]
    if len(subjects) != 54:
        raise ValueError('Main range study requires the existing 54 selection subjects')
    return subjects, design['windows'][args.candidate]


def run_range_gpu(args, conf):
    from experiments.e1_pipeline import prepare_inference

    subjects, window = main_range_design(args, conf)
    root = args.output / args.candidate
    local = conf | dict(start=window['start'], stop=window['stop'])
    model, diffusion = prepare_inference(local, root)
    torch.cuda.reset_peak_memory_stats()
    infer(local, model, diffusion, root / 'maps', 'val', subjects, window['configs'])
    differences = verify_control(root / 'maps', Path(conf['range_reference_maps']), subjects) if args.candidate == 'original' else {}
    write_json(root / 'gpu-passed.json', dict(subjects=subjects, window=window,
               control_max_abs=differences, peak_cuda_bytes=torch.cuda.max_memory_allocated(),
               host_max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def run_range_cpu(args, conf):
    subjects, window = main_range_design(args, conf)
    root = args.output / args.candidate
    gpu = read_json(root / 'gpu-passed.json')
    if gpu['subjects'] != subjects or gpu['window'] != window:
        raise ValueError('Range inference evidence differs')
    configs = window['configs']
    if read_json(root / 'maps/design.json') != dict(subjects=subjects, configs=configs):
        raise ValueError('Range map design differs')
    for subject in subjects:
        verify_saved_maps(root / 'maps' / f'{subject}.npz', configs)
    results = score_saved_maps(conf, root / 'maps', subjects, configs, root / 'metrics', SHAPE)
    for name in configs:
        if cached_scores(conf, root / 'metrics' / name, (3, 5)) != results[name]:
            raise ValueError('Incomplete scores; range maps retained')
    write_json(root / 'complete.json', dict(subjects=subjects, window=window, results=results))
    for subject in subjects:
        (root / 'maps' / f'{subject}.npz').unlink()
    write_json(root / 'maps-discarded.json', dict(subjects=subjects))
