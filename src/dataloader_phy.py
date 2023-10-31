#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Ting Fung Lam, Yony Bresler, Ahmed Khorshid, Khalid Eidoo
@license: Crater Labs (C)
"""
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import pytorch_lightning as pl
import h5py
import numpy as np

output_dtype = torch.float32


class ODEDataset(Dataset):

    def __init__(self, data_set='data/physionet.h5',
                 test_validation_split=0.2, train_set=True, test_set=False,
                 device='cpu', diff=True):
        super(ODEDataset, self).__init__()

        h5f = h5py.File(data_set, 'r')
        self.time = h5f['time'][:]
        self.data = h5f['data'][:]
        self.mask = h5f['mask'][:]
        h5f.close()

        self.total_len = self.time.shape[0]  # 8000 by default
        self.time_steps = self.time.shape[1]  # 203 by default
        self.dim = self.data.shape[-1]  # 41 by default
        self.device = device

        # Normalize time to [0, 1] (I forgot to do it during export)
        self.time /= np.max(self.time)
        # Convert the time to time differences for ode_rnn
        if diff:
            self.time = np.diff(self.time, prepend=self.time[:, 0, np.newaxis], axis=1)

        assert self.time.shape == (self.total_len, self.time_steps)

        # Concat everything in the order of data, mask, time_steps in the last axis
        all_dataset = np.concatenate([self.data, self.mask, self.time[:, :, np.newaxis]], axis=-1)
        assert all_dataset.shape == (self.total_len, self.time_steps, self.dim * 2 + 1)  # [8000, 203, 83]

        self.store = None
        # Perform 80:10:10 split for train/val/test datasets
        train_dataset, test_val_dataset = train_test_split(all_dataset, test_size=test_validation_split, random_state=0)
        val_dataset, test_dataset = train_test_split(test_val_dataset, test_size=0.5, random_state=0)

        if test_set:
            self.store = torch.tensor(test_dataset, device=device)
        else:
            self.store = torch.tensor(train_dataset, device=device) if train_set else  \
                torch.tensor(val_dataset, device=device)
        self.len = self.store.shape[0]  # num_samples out of 8000

    def __getitem__(self, index):
        x = self.store[index, 0:self.store.shape[1] - 1, :]  # Included x_jumps as well
        x_jumps = self.store[index, 0:self.store.shape[1] - 1, self.store.shape[2] - 1]
        final_jump = self.store[index, self.store.shape[1] - 1, self.store.shape[2] - 1]
        y = self.store[index, self.store.shape[1] - 1, 0:self.store.shape[2] - 1]
        # Return the 'static' tensor as a zero tensor just to force the model to work
        return x.to(output_dtype), x_jumps.to(output_dtype), final_jump.to(output_dtype),  \
            y.to(output_dtype), torch.zeros(3).to(self.device)

    def __len__(self):
        return self.len


class PhysionetDataModule(pl.LightningDataModule):
    def __init__(self, batch_size, data_set, diff):
        super().__init__()
        self.data_set = data_set
        self.batch_size = batch_size
        self.diff = diff

    def setup(self, stage=None):
        # Using stage == 'test' will use less memory when testing the model
        if stage == 'test':
            self.data_test = ODEDataset(data_set=self.data_set, train_set=False, test_set=True, diff=self.diff)
        else:
            self.data_train = ODEDataset(data_set=self.data_set, train_set=True, diff=self.diff)
            self.data_val = ODEDataset(data_set=self.data_set, train_set=False, diff=self.diff)

    def train_dataloader(self):
        return DataLoader(self.data_train, batch_size=self.batch_size, shuffle=True, num_workers=5)

    def val_dataloader(self):
        return DataLoader(self.data_val, batch_size=self.batch_size, shuffle=False, num_workers=5)

    def test_dataloader(self):
        return DataLoader(self.data_test, batch_size=self.batch_size, shuffle=False, num_workers=5)


if __name__ == '__main__':
    dataset = ODEDataset(train_set=True, test_set=False, diff=True)
    print(f"Sample size: {dataset.__len__()}")
    x, x_jumps, final_jump, y, _ = dataset.__getitem__(0)

    print(f"x shape: {x.shape}")  # [202, 83]
    print(f"jumps shape: {x_jumps.shape}")  # [202]
    print(f"final_jump shape: {final_jump.shape}")  # scalar
    print(f"y shape: {y.shape}")  # [82]

    assert (x[:, -1] == x_jumps).all()  # Last dim of x should be x_jumps
    print()
