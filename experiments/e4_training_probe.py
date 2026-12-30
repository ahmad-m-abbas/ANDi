import copy
import csv
import getpass
from pathlib import Path
from shutil import disk_usage
from time import perf_counter
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from hydra.utils import instantiate
import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from andi.data.loading import LMDBDataset
from andi.diffusion.process import Diffusion
from andi.runtime.allocation import single_cuda_environment
from andi.runtime.records import immutable_json, record_event
from andi.training.e4_reference import ReferenceUpdate, random_state, restore_random_state
from split_healthy import split_and_save


def author_batches(config, settings, attempt, scratch):
    started = perf_counter()
    if settings.full_loader and disk_usage(scratch).free < 32 * 1024**3:
        raise ValueError('Full-loader pilot needs at least 32 GiB of node-local free storage')
    ordered = list(config.run.subjects.train)
    for subject in ordered:
        (scratch / subject).symlink_to(Path(config.data.path) / subject, target_is_directory=True)
    split, slices = scratch / 'train.csv', scratch / 'slices.csv'
    with split.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['BraTS21ID'])
        writer.writerows((subject,) for subject in ordered)
    split_and_save(SimpleNamespace(data_set=str(scratch), input_file=str(split), output_file=str(slices),
                                  resolution=config.training.size,
                                  minimum_map_size=64 * 1024**3 if settings.full_loader else 0))
    dataset = LMDBDataset(str(scratch / 'healthy_slices'), transforms.Compose([]))
    batch, tail = config.training.batch_size, settings.tail_batch
    if len(dataset) < batch + tail:
        raise ValueError(f'Preflight needs {batch + tail} eligible slices, found {len(dataset)}')
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(settings.order_seed))
    if settings.full_loader:
        if len(dataset) != settings.expected_training_slices or len(dataset) % batch != tail:
            raise ValueError(f'Full-loader count or tail differs from the planned schedule: {len(dataset)} slices')
        order = order[-(batch + tail):]
    else:
        order = order[:batch + tail]
    with slices.open(newline='') as stream:
        manifest = list(csv.DictReader(stream))
    if settings.full_loader:
        loader = DataLoader(Subset(dataset, order.tolist()), batch_size=batch, num_workers=config.training.workers)
        full, final = loader
        images = torch.cat((full, final))
    else:
        images = torch.stack([dataset[int(row)] for row in order])
    if not torch.isfinite(images).all() or len(manifest) != len(dataset):
        raise ValueError('Preflight slice preparation produced invalid data')
    immutable_json(attempt / 'slices.json', {'eligible': len(dataset), 'order': order.tolist(),
                                            'selected': [manifest[row] for row in order.tolist()],
                                            'seconds': perf_counter() - started, 'full_loader': settings.full_loader})
    return images, order


def assert_rng(actual, expected):
    assert actual[0] == expected[0]
    np.testing.assert_equal(actual[1], expected[1])
    torch.testing.assert_close(actual[2:], expected[2:], rtol=0, atol=0)


def check_views(trainer, images, arm):
    draw = torch.Generator().set_state(trainer.augmentation.get_state())
    calls = []
    hook = trainer.model.register_forward_pre_hook(lambda module, args: calls.append(args))
    try:
        summary, (noisy, noise, steps) = trainer.update(images)
    finally:
        hook.remove()
    count = 1 if arm.variant == 'baseline' else 2
    if len(calls) != count:
        raise ValueError(f'Expected {count} model views, got {len(calls)}')
    torch.testing.assert_close(calls[0], (noisy, steps), rtol=0, atol=0)
    if count == 2:
        gamma = 1 + arm.augmentation_magnitude * (2 * torch.rand((*images.shape[:2], 1, 1), generator=draw) - 1)
        transformed = torch.where(images > 0, images.clamp_min(torch.finfo(images.dtype).tiny).pow(
            gamma.to(images.device)), images)
        alpha = trainer.diffusion.alpha_hat[steps][:, None, None, None]
        expected = alpha.sqrt() * (transformed * 2 - 1) + (1 - alpha).sqrt() * noise
        torch.testing.assert_close(calls[1], (expected, steps), rtol=0, atol=0)
    return summary, (steps.cpu(), noise.cpu())


def recovery_probe(trainer, fresh_trainer, images, order, batch, path, atol):
    saved = copy.deepcopy(trainer.state())
    trainer.save(path, order, batch)
    tail = images[batch:]
    uninterrupted, original_inputs = trainer.update(tail)
    next_state = copy.deepcopy(trainer.state())
    resumed = fresh_trainer()
    state_order, cursor = resumed.restore(path)
    torch.testing.assert_close(state_order, order, rtol=0, atol=0)
    if cursor != batch:
        raise ValueError('Checkpoint restored a different batch cursor')
    restored = resumed.state()
    assert_rng(restored.pop('rng'), saved.pop('rng'))
    torch.testing.assert_close(restored, saved, rtol=0, atol=0)
    replayed, replay_inputs = resumed.update(images[cursor:])
    torch.testing.assert_close(replay_inputs, original_inputs, rtol=0, atol=0)
    final = resumed.state()
    assert_rng(final.pop('rng'), next_state.pop('rng'))
    torch.testing.assert_close(final, next_state, rtol=0, atol=atol)
    torch.testing.assert_close({k: v for k, v in replayed.items() if k != 'seconds'},
                               {k: v for k, v in uninterrupted.items() if k != 'seconds'}, rtol=0, atol=atol)
    return uninterrupted, (original_inputs[2].cpu(), original_inputs[1].cpu())


def make_trainer(config, initial, diffusion, conf, steps, arm):
    model = instantiate(config.model)
    model.load_state_dict(initial, strict=True)
    torch.testing.assert_close(model.state_dict(), initial, rtol=0, atol=0)
    objective = instantiate(config.objective, **dict(arm))
    return ReferenceUpdate(model, diffusion, conf, steps, objective, config.experiment.preflight.augmentation_seed)


def probe(config, attempt, tracking):
    settings = config.experiment.preflight
    env = single_cuda_environment(include_capability=True)
    if not torch.__version__.startswith('2.1.2') or torch.version.cuda != '12.1' or 'A100' not in env['device']:
        raise ValueError(f'Wrong E4 preflight environment: {env}')
    device = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    scratch = Path('/local/nvme') / getpass.getuser()
    if not scratch.parent.is_mount():
        raise ValueError('E4 preprocessing requires the node-local NVMe mount')
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix='andi-e4-', dir=scratch) as temporary:
        images, order = author_batches(config, settings, attempt, Path(temporary))
    images = images.to(device)
    conf = OmegaConf.to_container(config.training, resolve=True)
    batch = conf['batch_size']
    steps = conf['epochs'] * ((settings.expected_training_slices + batch - 1) // batch)
    if settings.expected_training_slices % batch != settings.tail_batch:
        raise ValueError('Preflight tail differs from the planned author batch schedule')
    diffusion = Diffusion(conf['noise_steps'], conf['size'], conf['beta_start'], conf['beta_end'], device)
    random.seed(settings.training_seed)
    np.random.seed(settings.training_seed)
    torch.manual_seed(settings.training_seed)
    initial = instantiate(config.model).state_dict()
    starting_rng = random_state()
    metrics, common = {}, None
    for name, arm in settings.arms.items():
        def fresh_trainer():
            return make_trainer(config, initial, diffusion, conf, steps, arm)

        trainer = fresh_trainer()
        restore_random_state(starting_rng)
        torch.cuda.reset_peak_memory_stats()
        first, first_draw = check_views(trainer, images[:batch], arm)
        path = attempt / f'{name}-step-1.pt'
        tail, tail_draw = recovery_probe(trainer, fresh_trainer, images, order, batch, path, settings.replay_atol)
        if common is None:
            common = (first_draw, tail_draw)
        torch.testing.assert_close((first_draw, tail_draw), common, rtol=0, atol=0)
        metrics[name] = dict(full=first, tail=tail, peak_cuda_bytes=torch.cuda.max_memory_allocated())
        scalars = {f'{name}/{batch_name}/{key}': value
                   for batch_name, summary in (('full', first), ('tail', tail)) for key, value in summary.items()}
        scalars[f'{name}/peak_cuda_bytes'] = metrics[name]['peak_cuda_bytes']
        tracking.log(scalars, step=len(metrics), commit=True)
        record_event(attempt, 'running', progress={'verified_arms': list(metrics)}, recovery_checkpoint=str(path))
        del trainer
        torch.cuda.empty_cache()
    immutable_json(attempt / 'preflight.json', dict(cuda=env, steps=steps, full_batch=batch,
                   tail_batch=settings.tail_batch, replay_atol=settings.replay_atol, arms=metrics))
    return metrics
