import copy
import os
import random
from time import perf_counter

from accelerate import Accelerator
import numpy as np
import torch

from andi.objectives.ddpm import diffusion_inputs
from andi.models.unet import EMA, LRWarmupCosineDecay


def random_state():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())


def restore_random_state(state):
    python, numpy, cpu, cuda = state
    random.setstate(python)
    np.random.set_state(numpy)
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state_all(cuda)


class ReferenceUpdate:
    def __init__(self, model, diffusion, conf, steps, objective, augmentation_seed):
        self.accelerator = Accelerator(mixed_precision='no', cpu=diffusion.device.type == 'cpu')
        if self.accelerator.num_processes != 1 or self.accelerator.device.type != diffusion.device.type:
            raise ValueError('E4 preflight requires a single reference training process')
        self.diffusion, self.conf, self.objective = diffusion, conf, objective
        self.augmentation = torch.Generator().manual_seed(augmentation_seed)
        self.ema = EMA(conf['ema_decay'])
        ema_model = copy.deepcopy(model).eval().requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1)
        scheduler = LRWarmupCosineDecay(optimizer, int(conf['warmup_steps'] * steps), steps,
                                       conf['start_lr'], conf['target_lr'])
        self.model, self.ema_model, self.optimizer, self.scheduler = self.accelerator.prepare(
            model, ema_model, optimizer, scheduler)

    def update(self, images):
        started = perf_counter()
        inputs = diffusion_inputs(self.diffusion, images, self.conf)
        loss, terms = self.objective(self.model, self.diffusion, images, inputs, self.conf, self.augmentation)
        self.optimizer.zero_grad()
        self.accelerator.backward(loss)
        if not torch.isfinite(loss) or any(p.grad is None or not torch.isfinite(p.grad).all()
                                           for p in self.model.parameters() if p.requires_grad):
            raise ValueError('E4 update produced a missing or nonfinite gradient/loss')
        self.optimizer.step()
        self.scheduler.step()
        self.ema.step_ema(self.ema_model, self.model)
        return {'total': loss.item(), **{key: value.item() for key, value in terms.items()},
                'lr': self.optimizer.param_groups[0]['lr'], 'seconds': perf_counter() - started}, inputs

    def state(self):
        return dict(model=self.model.state_dict(), ema_model=self.ema_model.state_dict(),
                    optimizer=self.optimizer.state_dict(), scheduler=self.scheduler.state_dict(),
                    ema_step=self.ema.step, augmentation=self.augmentation.get_state(), rng=random_state())

    def save(self, path, order, cursor):
        with path.open('xb') as stream:
            torch.save(dict(**self.state(), order=order, cursor=cursor), stream)
            stream.flush()
            os.fsync(stream.fileno())

    def restore(self, path):
        state = torch.load(path, map_location='cpu', weights_only=False)
        for name in ('model', 'ema_model', 'optimizer', 'scheduler'):
            getattr(self, name).load_state_dict(state[name])
        self.ema.step = state['ema_step']
        self.augmentation.set_state(state['augmentation'])
        restore_random_state(state['rng'])
        return state['order'], state['cursor']
