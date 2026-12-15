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
from andi.diffusion.process import Diffusion
from andi.evaluation.evaluate import score_maps
from andi.models.unet import UNet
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


class Inference:
    def __init__(self, conf, split):
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required')
        self.conf, self.split = conf, split
        self.device = torch.device('cuda', 0)
        torch.cuda.set_device(self.device)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        self.model = UNet(device=self.device).to(self.device).eval()
        self.model.load_state_dict(torch.load(conf['model'], map_location='cpu', weights_only=True), strict=True)
        self.diffusion = Diffusion(conf['noise_steps'], conf['size'], conf['beta_start'], conf['beta_end'], self.device)

    def batches(self, volume):
        slices = ((volume * 2) - 1).permute(3, 0, 1, 2).contiguous()
        return [batch.to(self.device) for batch in slices.split(self.conf['slice_batch'])]

    def residual(self, images, step, row, batch_index):
        offset = 1 << 40 if self.split == 'test' else 0
        torch.cuda.manual_seed(offset + ((self.conf['seed'] + row) * 1000 + step) * 32 + batch_index)
        t = torch.full((len(images),), step, dtype=torch.long, device=self.device)
        x_t, noise = self.diffusion.noise_images(images, t)
        prediction = self.model(x_t, t)
        return (self.diffusion.ddpm_mu_t(x_t, noise, t)
                - self.diffusion.ddpm_mu_t(x_t, prediction, t)).square()

    @torch.inference_mode()
    def predict(self, batches, row, configs, observe=None):
        steps = sorted({t for selected in configs.values() for t in selected})
        offsets = {t: col for col, t in enumerate(steps)}
        columns = {name: [offsets[t] for t in ts] for name, ts in configs.items()}
        maps = {name: np.empty(SHAPE, np.float32) for name in configs}
        torch.cuda.synchronize()
        started = perf_counter()
        for batch_index, images in enumerate(batches):
            residuals = torch.empty((len(images), len(steps), *images.shape[1:]), device=self.device)
            for step in reversed(steps):
                residuals[:, offsets[step]] = self.residual(images, step, row, batch_index)
            logs = residuals.cpu().log_()
            del residuals
            first = batch_index * self.conf['slice_batch']
            last = first + len(images)
            if observe is not None:
                observe(steps, logs, first, last)
            for name, cols in columns.items():
                chosen = logs if len(cols) == len(steps) else logs[:, cols]
                result = chosen.mean(dim=1).exp_().amax(dim=1).permute(1, 2, 0)
                maps[name][:, :, first:last] = result.numpy()
        torch.cuda.synchronize()
        if any(not np.isfinite(values).all() for values in maps.values()):
            raise ValueError('Nonfinite anomaly map')
        return maps, perf_counter() - started


class StepSamples:
    def __init__(self, label, brain, row, count):
        rng = np.random.default_rng(4813 + row)
        rng.choice(label.size, 32768, replace=False)
        self.coords = rng.choice(np.flatnonzero(brain), 8192, replace=False)
        self.logs = np.empty((count, 4, len(self.coords)), np.float32)

    def __call__(self, steps, logs, first, last):
        x, y, z = np.unravel_index(self.coords, SHAPE)
        use = (z >= first) & (z < last)
        sampled = logs[z[use] - first, :, :, x[use], y[use]].numpy()
        self.logs[:, :, use] = sampled.transpose(1, 2, 0)


def infer(conf, engine, root, split, ids, configs, calibration=False):
    all_ids = subject_ids(split)
    loader = MRI_Volume(conf).dataset
    design = dict(subjects=ids, configs=configs)
    design_path = root / 'design.json'
    if design_path.exists() and read_json(design_path) != design:
        raise ValueError('Output belongs to a different subject/schedule design')
    write_json(design_path, design)
    for subject in ids:
        path = root / f'{subject}.npz'
        if path.exists():
            load_maps(path, configs, calibration)
            continue
        row = all_ids.index(subject)
        volume, label = loader[row]
        batches = engine.batches(volume)
        samples = StepSamples(label.numpy(), volume.gt(0).any(dim=0).numpy(), row,
                              conf['stop'] - conf['start']) if calibration else None
        maps, seconds = engine.predict(batches, row, configs, samples)
        if samples:
            write_maps(path, logs=samples.logs)
        else:
            write_maps(path, **maps, label=np.packbits(label.numpy()))
        write_json(root / f'{subject}.json', dict(subject=subject, inference_s=seconds))
        print(f'{split} {subject}: {seconds:.2f} s', flush=True)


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


def preflight(conf, engine, output):
    volume, _ = MRI_Volume(conf).dataset[0]
    batches = engine.batches(volume)
    baseline = list(range(conf['start'], conf['stop']))
    maps, seconds = engine.predict(batches, 0, {'baseline': baseline})
    direct = []
    noise_images = engine.diffusion.noise_images
    with torch.inference_mode():
        for batch_index, images in enumerate(batches):
            def paired_noise(images, timesteps, **kwargs):
                step = int(timesteps[0])
                torch.cuda.manual_seed(((conf['seed']) * 1000 + step) * 32 + batch_index)
                return noise_images(images, timesteps, **kwargs)
            engine.diffusion.noise_images = paired_noise
            try:
                values = engine.diffusion.normative_diffusion(engine.model, images, conf['start'], conf['stop']).cpu()
            finally:
                engine.diffusion.noise_images = noise_images
            direct.append(values.log().mean(dim=1).exp().amax(dim=1))
        original = torch.cat(direct).permute(1, 2, 0).numpy()
    np.testing.assert_allclose(maps['baseline'], original, atol=1e-10, rtol=1e-5)
    with torch.inference_mode():
        first = engine.residual(batches[0], baseline[0], 0, 0)
        torch.testing.assert_close(first, engine.residual(batches[0], baseline[0], 0, 0), atol=0, rtol=0)
    write_json(output / 'preflight.json', dict(subject=subject_ids('val')[0], seconds=seconds,
               max_abs=float(np.abs(maps['baseline'] - original).max()), paired_repeat_exact=True))


def timing(conf, engine, output, configs, ids):
    panel = [ids[i] for i in np.linspace(0, len(ids) - 1, conf['timing_subjects'], dtype=int)]
    dataset = MRI_Volume(conf).dataset
    for subject in panel:
        path = output / 'timing' / f'{subject}.json'
        if path.exists():
            continue
        row = ids.index(subject)
        started = perf_counter()
        volume, _ = dataset[row]
        batches = engine.batches(volume)
        torch.cuda.synchronize()
        preparation = perf_counter() - started
        results = {}
        methods = list(configs)
        for index in np.roll(np.arange(len(methods)), panel.index(subject)):
            name = methods[index]
            torch.cuda.reset_peak_memory_stats()
            maps, seconds = engine.predict(batches, row, {name: configs[name]})
            with np.load(output / 'test' / f'{subject}.npz', allow_pickle=False) as saved:
                np.testing.assert_allclose(maps[name], saved[name], rtol=1e-5, atol=1e-10)
            results[name] = dict(inference_s=seconds, total_s=seconds + preparation,
                                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
        write_json(path, dict(subject=subject, results=results))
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
    parser.add_argument('stage', choices=['preflight', 'calibrate', 'validate', 'select', 'test', 'score', 'timing', 'noise'])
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
    if not 1 <= conf['slice_batch'] <= 155 or (155 + conf['slice_batch'] - 1) // conf['slice_batch'] > 32:
        parser.error('Slice batch must use at most 32 seed slots')
    if not 1 <= conf['calibration_subjects'] < 62 or not 1 <= conf['timing_subjects'] <= 251:
        parser.error('Invalid subject count')
    if not 0 <= args.shard < args.shards:
        parser.error('Invalid shard')
    conf.update(dataset_path=str(args.data.resolve()), model=str(args.checkpoint.resolve()), workers=0)
    protocol = dict(config=conf, rng='paired CUDA: split/original-row/timestep/axial-batch')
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
        engine = None
    else:
        engine = Inference(conf, split)
        backend = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                       cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
        path = output / 'backend.json'
        if path.exists() and read_json(path) != backend:
            raise ValueError('Backend differs from prior stages')
        if not path.exists():
            write_json(path, backend)
    if args.stage == 'preflight':
        preflight(conf, engine, output)
    elif args.stage == 'calibrate':
        chosen = ids[:conf['calibration_subjects']]
        infer(conf, engine, output / 'calibration', split, chosen, {'baseline': base}, True)
        logs = []
        for subject in chosen:
            with np.load(output / 'calibration' / f'{subject}.npz', allow_pickle=False) as saved:
                logs.append(saved['logs'].reshape(len(base), -1))
        logs = np.maximum(np.concatenate(logs, axis=1), np.log(1e-30))
        correlation = np.corrcoef(logs)
        if not np.isfinite(correlation).all():
            raise ValueError('Nonfinite residual correlation')
        alpha = engine.diffusion.alpha_hat.cpu().numpy().astype(np.float64)
        configs, groups = candidates(conf, alpha, correlation)
        write_json(output / 'candidates.json', dict(configs=configs, groups=groups, fitting_subjects=chosen))
    elif args.stage in ('validate', 'select'):
        design = read_json(output / 'candidates.json')
        chosen = ids[conf['calibration_subjects']:]
        if args.stage == 'validate':
            infer(conf, engine, output / 'validation', split, chosen, design['configs'])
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
        if args.stage == 'noise':
            chosen = ids[:conf['noise_subjects']]
            name = frozen['winners']['k25']
            for seed in conf['noise_seeds']:
                engine.conf = conf | dict(seed=seed)
                selected = {'baseline': base, name: configs.get(name, base)}
                root = output / 'noise' / str(seed)
                infer(conf, engine, root, split, chosen, selected)
                score(conf, root, chosen, selected, root / 'metrics', (5,))
        else:
            if set(ids) & set(frozen['validation_subjects'] + frozen['fitting_subjects']):
                raise ValueError('Overlapping fit/selection/test subjects')
            if args.stage == 'test':
                chosen = ids[args.shard::args.shards]
                if not chosen:
                    raise ValueError('Empty shard')
                infer(conf, engine, output / f'test-shard-{args.shard}-of-{args.shards}', split, chosen, configs)
            elif args.stage == 'timing':
                timing(conf, engine, output, configs, ids)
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
