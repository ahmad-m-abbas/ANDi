import fcntl
import getpass
import json
import os
from pathlib import Path
import random
from shutil import disk_usage
from tempfile import TemporaryDirectory
from time import monotonic

from andi.runtime.artifacts import read_json, write_json
from andi.runtime.configuration import validate
from andi.runtime.entrypoint import experiment_main, freeze_subject_roles
from andi.runtime.records import (
    immutable_json, prepare_experiment_attempt, record_event, validated_attempt,
)
from experiments.e5_fresh_inputs import healthy_dataset, require_fresh_config, roles


def run(config, overrides, allocation):
    require_fresh_config(config, 'training')
    if min(config.experiment.segment_seconds, config.experiment.checkpoint_every,
           config.experiment.log_every, config.experiment.selection_slices) < 1:
        raise ValueError('Training intervals and selection size must be positive')
    freeze_subject_roles(config, roles(config, 'training'))
    config = validate(config, check_inputs=False)
    attempt = prepare_experiment_attempt(config, overrides, allocation, module='experiments.e5_train')
    deadline = monotonic() + config.experiment.segment_seconds
    with validated_attempt(config, attempt) as outcome:
        with (attempt.parents[1] / 'training.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            root = Path('/local/nvme')
            if not root.is_mount() or disk_usage(root).free < 32 * 1024**3:
                raise ValueError('E5 training needs 32 GiB of node-local NVMe space')
            scratch = root / getpass.getuser()
            scratch.mkdir(exist_ok=True)
            with TemporaryDirectory(prefix='andi-e5-train-', dir=scratch) as temporary:
                dataset = healthy_dataset(config, 'train', Path(temporary) / 'train', attempt)
                selection = healthy_dataset(config, 'selection', Path(temporary) / 'selection', attempt)
                outcome['progress'] = train_segment(config, dataset, selection, attempt, deadline)


def selection_mse(trainer, dataset, exp, device):
    import numpy as np
    import torch

    from andi.diffusion.uncertainty import noise_prediction
    from andi.objectives.ddpm import diffusion_inputs
    from andi.training.e4_reference import random_state, restore_random_state

    rng = random_state()
    try:
        torch.manual_seed(exp.selection_seed)
        random.seed(exp.selection_seed)
        indices = np.linspace(0, len(dataset) - 1, min(len(dataset), exp.selection_slices), dtype=int)
        if not len(indices):
            raise ValueError('No healthy slices available for checkpoint selection')
        total = count = 0
        with torch.inference_mode():
            for offset in range(0, len(indices), exp.slice_batch):
                batch = torch.stack([dataset[int(i)] for i in indices[offset:offset + exp.slice_batch]]).to(device)
                noisy, noise, timesteps = diffusion_inputs(trainer.diffusion, batch, trainer.conf)
                mean, _ = noise_prediction(trainer.ema_model, noisy, timesteps, trainer.conf)
                total += (mean - noise).square().sum(dtype=torch.float64).item()
                count += noise.numel()
        mse = total / count
        if not np.isfinite(mse):
            raise ValueError('Nonfinite healthy selection MSE')
        return mse
    finally:
        restore_random_state(rng)


def train_segment(config, dataset, selection, attempt, deadline):
    import numpy as np
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader, Subset

    from andi.diffusion.process import Diffusion
    from andi.runtime.allocation import single_cuda_environment
    from andi.training.e4_reference import ReferenceUpdate

    root, exp = attempt.parents[1], config.experiment
    if (root / 'completed.json').exists() or len(dataset) != exp.expected_training_slices:
        raise ValueError('E5 run is complete or training slice count differs from the frozen recipe')
    environment = single_cuda_environment(include_capability=True)
    if not environment['torch'].startswith('2.1.2') or environment['cuda'] != '12.1' or 'A100' not in environment['device']:
        raise ValueError(f'Wrong E5 training environment: {environment}')
    immutable_json(attempt / 'cuda.json', environment)
    torch.manual_seed(exp.training_seed)
    random.seed(exp.training_seed)
    np.random.seed(exp.training_seed)
    conf = OmegaConf.to_container(config.training, resolve=True)
    conf.update(log_variance_min=config.objective.log_variance_min, log_variance_max=config.objective.log_variance_max)
    device = torch.device('cuda')
    diffusion = Diffusion(conf['noise_steps'], conf['size'], conf['beta_start'], conf['beta_end'], device)
    objective = instantiate(config.objective)
    per_pass = (len(dataset) + conf['batch_size'] - 1) // conf['batch_size']
    target = per_pass * conf['epochs']

    def loss(model, _diffusion, _images, inputs, _conf, _rng):
        return objective(model, inputs)

    trainer = ReferenceUpdate(instantiate(config.model), diffusion, conf, target, loss, exp.order_seed)
    step, best = resume_progress(trainer, attempt, target)
    initial = step
    for epoch in range(step // per_pass, conf['epochs']):
        seed = exp.order_seed + epoch
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))
        offset = (step % per_pass) * conf['batch_size']
        loader = DataLoader(Subset(dataset, order[offset:].tolist()), batch_size=conf['batch_size'],
                            num_workers=conf['workers'], generator=torch.Generator().manual_seed(seed))
        for images in loader:
            if monotonic() >= deadline:
                if step <= initial:
                    raise RuntimeError('E5 segment ended without advancing training')
                return finish_segment(trainer, attempt, step, initial, target, best)
            metrics, _ = trainer.update(images.to(device))
            step += 1
            if (step == initial + 1 or step % exp.log_every == 0):
                print(json.dumps(metrics | {'step': step, 'target': target}, allow_nan=False), flush=True)
            if step % exp.checkpoint_every == 0 and step % per_pass:
                save_progress(trainer, attempt, step, target, best)
        mse = selection_mse(trainer, selection, exp, device)
        if best is None or mse < best['mse']:
            best = {'step': step, 'mse': mse, 'weights': {key: value.detach().cpu().clone()
                                                        for key, value in trainer.ema_model.state_dict().items()}}
        record_event(attempt, 'running', metrics={'selection_mse': mse}, progress={'step': step, 'target': target})
        if step < target:
            save_progress(trainer, attempt, step, target, best)
    return finish_segment(trainer, attempt, step, initial, target, best)


def resume_progress(trainer, attempt, target):
    import torch

    from andi.training.e4_reference import restore_random_state

    root = attempt.parents[1]
    progress = root / 'progress.json'
    if not progress.is_file():
        return 0, None
    previous = read_json(progress)
    path = Path(previous['checkpoint']).resolve()
    if (previous['target'] != target or not path.is_relative_to((root / 'attempts').resolve()) or
            path.name != 'recovery.pt' or path.parent == attempt.resolve()):
        raise ValueError('Recovery record differs from the frozen E5 run')
    state = torch.load(path, map_location='cpu', weights_only=False)
    for name in ('model', 'ema_model', 'optimizer', 'scheduler'):
        getattr(trainer, name).load_state_dict(state[name])
    trainer.ema.step = state['ema_step']
    trainer.augmentation.set_state(state['augmentation'])
    restore_random_state(state['rng'])
    step, best = state['cursor'], state['best']
    if not (0 < step == previous['step'] == trainer.ema.step == trainer.scheduler.scheduler.last_epoch <= target):
        raise ValueError('Recovery cursor and optimizer schedule disagree')
    return step, best


def write_checkpoint(path, state, *, replace=False):
    import torch

    pending = path.with_suffix('.partial')
    try:
        with pending.open('xb') as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(pending, path)
        else:
            os.link(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def save_progress(trainer, attempt, step, target, best):
    slot = attempt / 'recovery.pt'
    write_checkpoint(slot, dict(**trainer.state(), cursor=step, best=best), replace=True)
    write_json(attempt.parents[1] / 'progress.json', {'step': step, 'target': target, 'checkpoint': str(slot)})


def finish_segment(trainer, attempt, step, initial, target, best):
    root = attempt.parents[1]
    save_progress(trainer, attempt, step, target, best)
    record = {'previous_step': initial, 'step': step, 'target': target, 'finished': step == target}
    if step == target:
        if best is None or not 0 < best['step'] <= target:
            raise ValueError('No selected EMA at the end of training')
        path = root / 'selected-ema.pt'
        write_checkpoint(path, best['weights'])
        immutable_json(root / 'completed.json', record | {'checkpoint': str(path), 'selected_step': best['step'],
                                                          'validation_mse': best['mse']})
    immutable_json(attempt / 'segment.json', record)
    return record


main = experiment_main('e5_train', run)
if __name__ == '__main__':
    main()
