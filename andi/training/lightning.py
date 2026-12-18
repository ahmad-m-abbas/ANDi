import copy
import random

import numpy as np
import pytorch_lightning as pl
import torch

from andi.models.unet import EMA
from andi.objectives.ddpm import diffusion_inputs


def capture_rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None:
        if not torch.cuda.is_available() or len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('Checkpoint CUDA RNG topology differs')
        torch.cuda.set_rng_state_all(state['cuda'])


class DiffusionModule(pl.LightningModule):
    def __init__(self, model, objective, diffusion_factory, objective_config,
                 optimizer_factory, scheduler_factory, ema_decay=0.995,
                 augmentation_seed=2028, ema_warmup=2000, recovery_config=None):
        super().__init__()
        self.recovery_config = copy.deepcopy(recovery_config)
        self.model = model
        self.objective = objective
        self.diffusion_factory = diffusion_factory
        self.objective_config = dict(objective_config)
        self.optimizer_factory = optimizer_factory
        self.scheduler_factory = scheduler_factory
        self.ema_model = copy.deepcopy(model).eval().requires_grad_(False)
        self.ema = EMA(ema_decay)
        self.ema_warmup = ema_warmup
        self.augmentation_rng = torch.Generator().manual_seed(augmentation_seed)
        self.progress = {'updates': 0, 'examples': 0}
        self.pending_rng = None
        self.automatic_optimization = False

    def forward(self, images, timesteps):
        return self.model(images, timesteps)

    def on_fit_start(self):
        if self.trainer.world_size != 1 or self.trainer.accumulate_grad_batches != 1:
            raise ValueError('Only single-device, full logical batches are supported')
        if self.trainer.precision != '32-true' or self.trainer.gradient_clip_val:
            raise ValueError('Only unclipped FP32 is supported')
        self.diffusion = self.diffusion_factory(device=self.device)

    def restore_pending_rng(self):
        if self.pending_rng is not None:
            restore_rng(self.pending_rng)
            self.pending_rng = None

    def on_train_start(self):
        self.restore_pending_rng()

    def objective_values(self, images):
        self.ema_model.eval()
        inputs = diffusion_inputs(self.diffusion, images, self.objective_config)
        loss, components = self.objective(self.model, self.diffusion, images, inputs,
                                          self.objective_config, self.augmentation_rng)
        if not torch.isfinite(loss) or any(not torch.isfinite(v).all() for v in components.values()):
            raise ValueError('Nonfinite objective')
        return loss, components

    def update_parameters(self, loss):
        optimizer = self.optimizers()
        optimizer.zero_grad(set_to_none=True)
        self.manual_backward(loss)
        optimizer.step()
        self.lr_schedulers().step()
        self.ema.step_ema(self.ema_model, self.model, self.ema_warmup)

    def commit_batch(self, images):
        self.progress['updates'] += 1
        self.progress['examples'] += len(images)
        self.trainer.datamodule.batches.commit(len(images))

    def training_step(self, batch, batch_idx):
        images = batch[0] if isinstance(batch, (tuple, list)) else batch
        self.restore_pending_rng()
        loss, components = self.objective_values(images)
        self.update_parameters(loss)
        self.commit_batch(images)
        self.log_dict({'loss': loss.detach(), **{k: v.detach() for k, v in components.items()}},
                      on_step=True, on_epoch=False, batch_size=len(images))
        return loss.detach()

    def configure_optimizers(self):
        optimizer = self.optimizer_factory(self.model.parameters())
        scheduler = self.scheduler_factory(optimizer)
        return [optimizer], [{'scheduler': scheduler, 'interval': 'step'}]

    def on_save_checkpoint(self, checkpoint):
        checkpoint['andi'] = dict(format='lightning-adapter-v1', objective_config=self.objective_config,
                                 recovery_config=self.recovery_config,
                                 ema_step=self.ema.step, ema_decay=self.ema.beta, ema_warmup=self.ema_warmup,
                                 augmentation_rng=self.augmentation_rng.get_state(),
                                 progress=self.progress.copy(), rng=capture_rng(),
                                 checkpoint_role='recovery')

    def on_load_checkpoint(self, checkpoint):
        state = checkpoint['andi']
        if state['format'] != 'lightning-adapter-v1' or state['objective_config'] != self.objective_config:
            raise ValueError('Changed objective protocol')
        if state['recovery_config'] != self.recovery_config:
            raise ValueError('Changed adapter/model/data/optimizer protocol')
        if state['ema_decay'] != self.ema.beta or state['ema_warmup'] != self.ema_warmup:
            raise ValueError('Changed EMA protocol')
        self.ema.step = state['ema_step']
        self.progress = state['progress'].copy()
        self.augmentation_rng.set_state(state['augmentation_rng'].cpu())
        self.pending_rng = state['rng']
