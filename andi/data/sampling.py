import math

import torch
from torch.utils.data import Sampler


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


