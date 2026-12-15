import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import yaml

from andi.data.loading import MRI_Volume
from andi.evaluation.evaluate import image_batches, load_model, score_maps
from andi.evaluation.postprocessing import gmean
from experiments.e1_selection import candidates

REPO = Path(__file__).resolve().parents[1]
SHAPE = (128, 128, 155)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix('.partial')
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def write_maps(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix('.partial')
    with pending.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    pending.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def subject_ids(split):
    with (REPO / f'splits/BraTS21/scans_{split}.csv').open() as stream:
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


def infer(conf, model, diffusion, root, split, ids, configs, calibration=False):
    all_ids = subject_ids(split)
    loader = MRI_Volume(conf).dataset
    design = dict(subjects=ids, configs=configs)
    design_path = root / 'design.json'
    if design_path.exists() and read_json(design_path) != design:
        raise ValueError('Output belongs to a different subject/schedule design')
    write_json(design_path, design)
    for row, subject in enumerate(all_ids):
        path = root / f'{subject}.npz'
        if subject not in ids or path.exists():
            if subject in ids:
                load_maps(path, configs, calibration)
            advance_noise(conf, diffusion, 1)
        else:
            volume, label = loader[row]
            batches = image_batches(volume.unsqueeze(0).to(diffusion.device), conf)
            maps, seconds, deviations = predict(conf, model, diffusion, batches, configs)
            if calibration:
                write_maps(path, logs=sample_logs(deviations, volume, row))
            else:
                write_maps(path, **maps, label=np.packbits(label.numpy()))
            del deviations
            write_json(root / f'{subject}.json', dict(subject=subject, inference_s=seconds))
            print(f'{split} {subject}: {seconds:.2f} s', flush=True)
        if subject == ids[-1]:
            break


def load_maps(path, configs, calibration=False):
    with np.load(path, allow_pickle=False) as saved:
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


def score(conf, root, ids, configs, destination, kernels=(3, 5)):
    labels = np.empty((len(ids), *SHAPE), dtype=bool)
    for i, subject in enumerate(ids):
        with np.load(root / f'{subject}.npz', allow_pickle=False) as saved:
            labels[i] = np.unpackbits(saved['label']).reshape(SHAPE)
    results = {}
    for name in configs:
        maps = np.empty((len(ids), *SHAPE), np.float32)
        for i, subject in enumerate(ids):
            with np.load(root / f'{subject}.npz', allow_pickle=False) as saved:
                maps[i] = saved[name]
        output = destination / name
        output.mkdir(parents=True, exist_ok=True)
        results[name] = {}
        for kernel in kernels:
            scoring = conf | dict(kernel_size=kernel, output=str(output / 'ANDi.csv'),
                                  output_mf=str(output / f'ANDi_mf{kernel}.csv'))
            score_maps(torch.from_numpy(maps), torch.from_numpy(labels), scoring)
            for key, path in [(0, output / 'ANDi.csv'), (kernel, output / f'ANDi_mf{kernel}.csv')]:
                table = pd.read_csv(path, index_col='thr')['value']
                thresholds = table.drop(['AUPRC', 'yen'])
                results[name][str(key)] = dict(auprc=float(table['AUPRC']), dice=float(table['yen']),
                                               ceiling_dice=float(thresholds.max()))
        del maps
    write_json(destination / 'results.json', results)
    return results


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
    write_json(output / 'preflight.json', dict(subject=subject_ids('val')[0], seconds=seconds,
               sparse_max_abs=float(np.abs(sparse['subset'] - maps['subset']).max()),
               author_stream_end_state_matches=True))


def timing(conf, model, diffusion, output, configs, ids):
    panel = [ids[i] for i in np.linspace(0, len(ids) - 1, conf['timing_subjects'], dtype=int)]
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
            after = None
            results = {}
            methods = list(configs)
            for index in np.roll(np.arange(len(methods)), panel.index(subject)):
                name = methods[index]
                torch.cuda.set_rng_state(state)
                torch.cuda.reset_peak_memory_stats()
                maps, seconds, deviations = predict(conf, model, diffusion, batches, {name: configs[name]}, sparse=True)
                del deviations
                current = torch.cuda.get_rng_state()
                if after is not None:
                    torch.testing.assert_close(current, after, atol=0, rtol=0)
                after = current
                with np.load(output / 'test' / f'{subject}.npz', allow_pickle=False) as saved:
                    np.testing.assert_allclose(maps[name], saved[name], rtol=1e-5, atol=1e-10)
                results[name] = dict(inference_s=seconds, total_s=seconds + preparation,
                                     peak_cuda_bytes=torch.cuda.max_memory_allocated())
            write_json(path, dict(subject=subject, results=results))
        if subject == panel[-1]:
            break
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['preflight', 'calibrate', 'validate', 'select', 'test', 'score', 'timing'])
    parser.add_argument('--config', type=Path, default=REPO / 'conf/e1.yml')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('/home/s92aabba/ANDi/data/BraTS21'))
    parser.add_argument('--checkpoint', type=Path, default=Path('/home/s92aabba/ANDi/pyramid/232_ema_ckpt.pt'))
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    args = parser.parse_args()
    output = args.output.resolve()
    if output == REPO or REPO in output.parents:
        parser.error('Output must be outside the source checkout')
    conf = yaml.safe_load((REPO / 'conf/eval.yml').read_text())
    conf.update(yaml.safe_load(args.config.read_text()))
    if not 1 <= conf['start'] < conf['stop'] <= conf['noise_steps']:
        parser.error('Range must stay within supported t=1..999')
    if any(not 2 <= k <= conf['stop'] - conf['start'] for k in conf['budgets']):
        parser.error('Invalid subset budget')
    if conf['seed'] != 73 or conf['size_splits'] != SHAPE[-1] or conf['pyramid'] or conf['simplex']:
        parser.error('E1 uses author global seed73, full-volume slice batch and Gaussian inference noise')
    if not 1 <= conf['calibration_subjects'] < 62 or not 1 <= conf['timing_subjects'] <= 251:
        parser.error('Invalid subject count')
    if not 0 <= args.shard < args.shards:
        parser.error('Invalid shard')
    conf.update(dataset_path=str(args.data.resolve()), model=str(args.checkpoint.resolve()), workers=0)
    protocol = dict(config=conf, rng='author global seed73; ordered split; descending timesteps; original full-volume strides')
    path = output / 'protocol.json'
    if path.exists() and read_json(path) != protocol:
        raise ValueError('Use a new output directory for a changed protocol')
    if not path.exists():
        write_json(path, protocol)
    torch.set_num_threads(4)
    split = 'test' if args.stage in ('test', 'score', 'timing') else 'val'
    ids = subject_ids(split)
    conf['path_to_csv'] = str(REPO / f'splits/BraTS21/scans_{split}.csv')
    base = list(range(conf['start'], conf['stop']))
    if args.stage in ('select', 'score'):
        model = diffusion = None
    else:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required')
        torch.manual_seed(conf['seed'])
        model, diffusion = load_model(conf, torch.device('cuda', 0))
        backend = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                       cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
        path = output / 'backend.json'
        if path.exists() and read_json(path) != backend:
            raise ValueError('Backend differs from prior stages')
        if not path.exists():
            write_json(path, backend)
    if args.stage == 'preflight':
        preflight(conf, model, diffusion, output)
    elif args.stage == 'calibrate':
        chosen = ids[:conf['calibration_subjects']]
        infer(conf, model, diffusion, output / 'calibration', split, chosen, {'baseline': base}, True)
        logs = []
        for subject in chosen:
            with np.load(output / 'calibration' / f'{subject}.npz', allow_pickle=False) as saved:
                logs.append(saved['logs'].reshape(len(base), -1))
        logs = np.maximum(np.concatenate(logs, axis=1), np.log(1e-30))
        correlation = np.corrcoef(logs)
        if not np.isfinite(correlation).all():
            raise ValueError('Nonfinite residual correlation')
        alpha = diffusion.alpha_hat.cpu().numpy().astype(np.float64)
        configs, groups = candidates(conf, alpha, correlation)
        write_json(output / 'candidates.json', dict(configs=configs, groups=groups, fitting_subjects=chosen))
    elif args.stage in ('validate', 'select'):
        design = read_json(output / 'candidates.json')
        chosen = ids[conf['calibration_subjects']:]
        if args.stage == 'validate':
            infer(conf, model, diffusion, output / 'validation', split, chosen, design['configs'])
        else:
            results = score(conf, output / 'validation', chosen, design['configs'], output / 'validation/metrics', (5,))
            winners = {group: max(names, key=lambda n: (results[n]['5']['auprc'], results[n]['5']['dice']))
                       for group, names in design['groups'].items()}
            configs = {'baseline': base}
            for name in winners.values():
                if design['configs'][name] not in configs.values():
                    configs[name] = design['configs'][name]
            frozen = dict(selection='Maximum validation MF5 AP, then Yen+dilation mean Dice',
                          validation_subjects=chosen, fitting_subjects=design['fitting_subjects'],
                          winners=winners, configs=configs)
            path = output / 'frozen.json'
            if path.exists() and read_json(path) != frozen:
                raise ValueError('Existing frozen selection differs')
            write_json(path, frozen)
    else:
        frozen = read_json(output / 'frozen.json')
        configs = frozen['configs']
        if set(ids) & set(frozen['validation_subjects'] + frozen['fitting_subjects']):
            raise ValueError('Overlapping fit/selection/test subjects')
        if args.stage == 'test':
            chosen = np.array_split(ids, args.shards)[args.shard].tolist()
            if not chosen:
                raise ValueError('Empty shard')
            infer(conf, model, diffusion, output / f'test-shard-{args.shard}-of-{args.shards}', split, chosen, configs)
        elif args.stage == 'timing':
            timing(conf, model, diffusion, output, configs, ids)
        else:
            paths = list(output.glob('test-shard-*-of-*'))
            seen = set()
            for root in paths:
                design = read_json(root / 'design.json')
                if design['configs'] != configs or seen.intersection(design['subjects']):
                    raise ValueError('Incompatible or overlapping test shards')
                for subject in design['subjects']:
                    if subject not in ids:
                        raise ValueError('Unexpected test subject')
                    load_maps(root / f'{subject}.npz', configs)
                    target = output / 'test' / f'{subject}.npz'
                    target.parent.mkdir(exist_ok=True)
                    if target.exists() or target.is_symlink():
                        if not target.is_symlink() or target.resolve() != (root / f'{subject}.npz').resolve():
                            raise ValueError('Existing test link points to another shard')
                    else:
                        target.symlink_to(root / f'{subject}.npz')
                seen.update(design['subjects'])
            if seen != set(ids):
                raise ValueError('Incomplete test coverage')
            score(conf, output / 'test', ids, configs, output / 'test/metrics')


if __name__ == '__main__':
    main()
