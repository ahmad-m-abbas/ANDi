import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from andi.data.sampling import CursorBatches


class SliceDataModule(pl.LightningDataModule):
    def __init__(self, train_dataset, batch_size, shuffle_seed, workers=0, shuffle=True):
        super().__init__()
        if batch_size < 1 or len(train_dataset) < 1 or workers != 0:
            raise ValueError('The recovery adapter requires nonempty data, positive batch size and workers=0')
        self.dataset = train_dataset
        self.batches = CursorBatches(train_dataset, batch_size, shuffle_seed, shuffle)
        self.loader_rng = torch.Generator().manual_seed(shuffle_seed)

    def train_dataloader(self):
        return DataLoader(self.dataset, batch_sampler=self.batches, num_workers=0,
                          generator=self.loader_rng)

    def state_dict(self):
        return {'batches': self.batches.state_dict(), 'loader_rng': self.loader_rng.get_state()}

    def load_state_dict(self, state_dict):
        self.batches.load_state_dict(state_dict['batches'])
        self.loader_rng.set_state(state_dict['loader_rng'])
