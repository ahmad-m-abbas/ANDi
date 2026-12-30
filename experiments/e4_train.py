import fcntl
import getpass
import os
import random
import sys
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4

from andi.evaluation.author import author_split
from andi.runtime.artifacts import read_json, write_json
from andi.runtime.configuration import validate, validate_inputs
from andi.runtime.entrypoint import experiment_main, freeze_subject_roles
from andi.runtime.records import attempt_execution, immutable_json, prepare_run, record_event, resolve_source
from andi.runtime.tracking import Tracking


def run(config, overrides, allocation):
    start = monotonic()
    if (config.run.experiment != 'e4' or config.experiment.action != 'training' or
            config.trainer.backend != 'reference' or config.training.train_continue or
            config.training.batch_size != 64 or config.training.epochs != 233 or
            config.training.workers != 4 or config.experiment.arm not in config.experiment.preflight.arms):
        raise ValueError('Use the approved E4 reference recipe')
    ids = author_split(config.data.train_split, 'scans_train.csv', 938)
    freeze_subject_roles(config, {'train': ids})
    config = validate(config, check_inputs=False)
    source, patch = resolve_source(config, None, '')
    if source['dirty'] or patch:
        raise ValueError('Deploy a reviewed clean revision')
    command = [sys.executable, '-u', '-m', 'experiments.e4_train', *sys.argv[1:]]
    attempt = prepare_run(config, overrides, source=source, allocation=allocation, command=command)
    with attempt_execution(attempt) as outcome:
        validate_inputs(config, check_inputs=True)
        with (attempt.parents[1] / 'training.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            outcome.update(train(config, attempt, start + config.experiment.segment_seconds))


def prepare_dataset(config, scratch, attempt):
    from torchvision import transforms
    from andi.data.loading import LMDBDataset
    from split_healthy import split_and_save

    for subject in config.run.subjects.train:
        (scratch / subject).symlink_to(Path(config.data.path) / subject, target_is_directory=True)
    manifest = scratch / 'slices.csv'
    split_and_save(SimpleNamespace(data_set=str(scratch), input_file=config.data.train_split,
                                  output_file=str(manifest), resolution=config.training.size,
                                  minimum_map_size=64 * 1024**3))
    manifest_bytes = manifest.read_bytes()
    shared = attempt.parents[1] / 'training-slices.csv'
    from andi.runtime.records import immutable_text
    immutable_text(shared, manifest_bytes.decode())
    return LMDBDataset(str(scratch / 'healthy_slices'), transforms.Compose([]))


def train(config, attempt, deadline):
    settings = config.experiment.preflight
    tracking = Tracking('online', f'{config.run.run_id}-{config.run.attempt_id}', attempt,
                        {'arm': config.experiment.arm, 'batch_size': 64, 'epochs': 233,
                         'training_seed': settings.training_seed}, project='andi-e4')
    success = False
    try:
        if tracking.run is None or tracking.run.settings.mode != 'online':
            raise RuntimeError('E4 requires an online W&B run')
        immutable_json(attempt / 'wandb-run.json', {'url': tracking.run.url})
        scratch = Path('/local/nvme') / getpass.getuser()
        if not scratch.parent.is_mount() or disk_usage(scratch.parent).free < 32 * 1024**3:
            raise ValueError('Training needs 32 GiB of node-local NVMe space')
        scratch.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix='andi-e4-train-', dir=scratch) as temporary:
            dataset = prepare_dataset(config, Path(temporary), attempt)
            outcome = train_segment(config, dataset, attempt, tracking, deadline)
        success = True
        return outcome
    finally:
        tracking.finish(success)


def train_segment(config, dataset, attempt, tracking, deadline):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from andi.diffusion.process import Diffusion
    from andi.runtime.allocation import single_cuda_environment
    from andi.training.e4_reference import ReferenceUpdate

    root, settings = attempt.parents[1], config.experiment.preflight
    if (root / 'completed.json').exists():
        raise ValueError('This E4 arm already completed')
    if len(dataset) != settings.expected_training_slices:
        raise ValueError(f'Unexpected training slice count: {len(dataset)}')
    env = single_cuda_environment(include_capability=True)
    if not env['torch'].startswith('2.1.2') or env['cuda'] != '12.1' or 'A100' not in env['device']:
        raise ValueError(f'Wrong E4 training environment: {env}')
    immutable_json(attempt / 'cuda.json', env)
    torch.backends.cudnn.benchmark = True
    random.seed(settings.training_seed)
    np.random.seed(settings.training_seed)
    torch.manual_seed(settings.training_seed)
    conf = OmegaConf.to_container(config.training, resolve=True)
    batch = conf['batch_size']
    per_pass = (len(dataset) + batch - 1) // batch
    target = per_pass * conf['epochs']
    device = torch.device('cuda')
    diffusion = Diffusion(conf['noise_steps'], conf['size'], conf['beta_start'], conf['beta_end'], device)
    objective = instantiate(config.objective, **dict(settings.arms[config.experiment.arm]))
    trainer = ReferenceUpdate(instantiate(config.model), diffusion, conf, target, objective,
                              settings.augmentation_seed)
    progress = root / 'progress.json'
    step = 0
    if progress.is_file():
        previous = read_json(progress)
        _, step = trainer.restore(Path(previous['checkpoint']))
        if step != previous['step'] or trainer.ema.step != step or trainer.scheduler.scheduler.last_epoch != step:
            raise ValueError('Recovery cursor and optimizer schedule disagree')
    initial = step
    for epoch in range(step // per_pass, conf['epochs']):
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(settings.order_seed + epoch))
        offset = (step % per_pass) * batch
        loader = DataLoader(Subset(dataset, order[offset:].tolist()), batch_size=batch, num_workers=conf['workers'],
                            generator=torch.Generator().manual_seed(settings.order_seed + epoch))
        for images in loader:
            if monotonic() >= deadline:
                if step <= initial:
                    raise RuntimeError('Segment ended without advancing training')
                del loader
                return finish_segment(trainer, attempt, order, step, initial, target)
            metrics, _ = trainer.update(images.to(device))
            step += 1
            if step == initial + 1 or step % config.experiment.log_every == 0:
                tracking.log(metrics | {'pass': epoch + 1, 'update': step}, step=step, commit=True)
            if step % config.experiment.checkpoint_every == 0:
                checkpoint(trainer, attempt, order, step, target)
        checkpoint(trainer, attempt, order, step, target)
    return finish_segment(trainer, attempt, order, step, initial, target)


def checkpoint(trainer, attempt, order, step, target):
    slot = attempt / 'recovery.pt'
    pending = attempt / f'recovery-{uuid4().hex}.partial'
    try:
        trainer.save(pending, order, step)
        os.replace(pending, slot)
    finally:
        pending.unlink(missing_ok=True)
    write_json(attempt.parents[1] / 'progress.json', {'step': step, 'target': target, 'checkpoint': str(slot)})
    record_event(attempt, 'running', progress={'step': step, 'target': target})


def finish_segment(trainer, attempt, order, step, initial, target):
    checkpoint(trainer, attempt, order, step, target)
    result = {'step': step, 'previous_step': initial, 'target': target, 'finished': step == target}
    if step == target:
        import torch

        root = attempt.parents[1]
        final = root / 'final-ema.pt'
        pending = attempt / 'final-ema.partial'
        with pending.open('xb') as stream:
            torch.save(trainer.ema_model.state_dict(), stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(pending, final)
        pending.unlink()
        immutable_json(root / 'completed.json', result | {'checkpoint': str(final)})
    immutable_json(attempt / 'segment.json', result)
    return {'progress': result}


main = experiment_main('e4_train', run)
if __name__ == '__main__':
    main()
