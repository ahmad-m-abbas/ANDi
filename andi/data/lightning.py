import math

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Sampler


class CursorBatches(Sampler):
    def __init__(self, dataset, batch_size, seed, shuffle):
        self.size = len(dataset)
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0
        self.cursor = 0
        self.order = self.make_order()

    def make_order(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        return torch.randperm(self.size, generator=generator) if self.shuffle else torch.arange(self.size)

    def __iter__(self):
        if self.cursor == self.size:
            self.epoch += 1
            self.cursor = 0
            self.order = self.make_order()
        for start in range(self.cursor, self.size, self.batch_size):
            yield self.order[start:start + self.batch_size].tolist()

    def __len__(self):
        return math.ceil(self.size / self.batch_size)

    def commit(self, count):
        self.cursor += count
        if self.cursor > self.size:
            raise ValueError('Data cursor exceeded dataset')

    def state_dict(self):
        return dict(size=self.size, batch_size=self.batch_size, seed=self.seed,
                    shuffle=self.shuffle, epoch=self.epoch, cursor=self.cursor, order=self.order)

    def load_state_dict(self, state):
        for key in ('size', 'batch_size', 'seed', 'shuffle'):
            if state[key] != getattr(self, key):
                raise ValueError(f'Changed data protocol: {key}')
        if not 0 <= state['cursor'] <= self.size or sorted(state['order'].tolist()) != list(range(self.size)):
            raise ValueError('Invalid data cursor/order')
        self.epoch, self.cursor, self.order = state['epoch'], state['cursor'], state['order'].clone()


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
