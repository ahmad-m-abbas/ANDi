import os
from pathlib import Path

from pytorch_lightning import Callback

from andi.runtime.records import record_event


class RecoveryCheckpoint(Callback):
    def __init__(self, attempt, every_n_steps):
        if not isinstance(every_n_steps, int) or isinstance(every_n_steps, bool) or every_n_steps < 1:
            raise ValueError('Recovery interval must be a positive number of optimizer updates')
        self.attempt = Path(attempt)
        self.every_n_steps = every_n_steps
        self.latest = None
        self.saved_step = None

    def save(self, trainer, module):
        step = trainer.global_step
        if step == self.saved_step:
            return
        destination = self.attempt / 'checkpoints' / f'recovery-{step:09d}.ckpt'
        destination.parent.mkdir(parents=True, exist_ok=True)
        pending = destination.with_suffix('.partial')
        trainer.save_checkpoint(pending)
        with pending.open('rb') as stream:
            os.fsync(stream.fileno())
        try:
            os.link(pending, destination)
        finally:
            pending.unlink()
        self.latest, self.saved_step = str(destination), step
        record_event(self.attempt, 'running', progress=module.progress.copy(),
                     recovery_checkpoint=self.latest, checkpoint_role='recovery')

    def on_train_start(self, trainer, pl_module):
        if trainer.global_step == 0:
            self.save(trainer, pl_module)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step % self.every_n_steps == 0:
            self.save(trainer, pl_module)

    def on_train_end(self, trainer, pl_module):
        if not trainer.interrupted:
            self.save(trainer, pl_module)
