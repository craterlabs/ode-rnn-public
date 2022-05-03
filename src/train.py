#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Ahmed Khorshid, Ting Fung Lam, Yony Bresler, Khalid Eidoo
@license: Crater Labs (C)
"""
import os
import json

import time
from datetime import datetime

from argparse import ArgumentParser

import pytorch_lightning as pl

from model import Model
from dataloader import MujocoDataModule
from dataloader_syn import SynDataModule
from dataloader_phy import PhysionetDataModule
from dataloader_spiral import SpiralDataModule
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks.early_stopping import EarlyStopping


def main(hparams):
    
    # Deterministicly fix random seeds
    pl.utilities.seed.seed_everything(0)

    # init module
    if hparams.experiment == "mujoco":
        dm = MujocoDataModule(data_set=hparams.data_set, batch_size=hparams.batch_size)
    elif hparams.experiment == "syn":
        dm = SynDataModule(data_set=hparams.data_set, batch_size=hparams.batch_size, diff=True)
    elif hparams.experiment == "spiral":
        dm = SpiralDataModule(data_set=hparams.data_set, batch_size=hparams.batch_size, diff=True)
    elif hparams.experiment == "physionet":
        dm = PhysionetDataModule(data_set=hparams.data_set, batch_size=hparams.batch_size, diff=True)
    else:
        raise Exception('Invalid experiment!')

    # Pass hyperparameters:
    model = Model(hparams)
    print(f"Hyperparameters: {hparams}")
      
    # monitor tracks the lowest val_loss to save model (best_loss)    
    checkpoint_callback = ModelCheckpoint(
        dirpath='lightning_logs',
        filename='ode_rnn_weights.ckpt',
        verbose=True,
        monitor='val_loss',
        mode='min'
    )
    early_stopping_callback = EarlyStopping(
        monitor='val_loss',
        mode='min',
        verbose=True,
        patience=10,
        min_delta=0.00
    )

    # Enabled multi-GPU
    gpus = list(map(int, hparams.gpus.split(',')))  # cast string to list of ints
    if hparams.multi_gpu == True:
        print("#######Training on multi-gpu")
        assert len(gpus) > 1, "Number of GPUs should be greater than 1"
        trainer = pl.Trainer(callbacks=[checkpoint_callback, early_stopping_callback],
                             min_epochs=50,
                             max_epochs=hparams.num_epochs, 
                             gpus=gpus,
                             strategy='ddp')
    else:
        assert len(gpus) == 1,  "Number of GPUs should be equal to 1"
        trainer = pl.Trainer(callbacks=[checkpoint_callback, early_stopping_callback],
                             min_epochs=50,
                             max_epochs=hparams.num_epochs, 
                             gpus=gpus)
    
    # Train model
    trainer.fit(model, datamodule=dm) 
    trainer.test(model, datamodule=dm, ckpt_path='best')
    return model
    
if __name__ == '__main__':
    start_time = time.time()
    print(f"Run started at {datetime.now()}")

    parser = ArgumentParser(add_help=False)
    parser.add_argument('--experiment', type=str)  # Find out what experiment to do
    hparams, unknown = parser.parse_known_args()

    if hparams.experiment == 'mujoco':
        params_file = 'params.json'
    elif hparams.experiment == 'syn':
        params_file = 'params_syn.json'
    elif hparams.experiment == 'spiral':
        params_file = 'params_spiral.json'
    elif hparams.experiment == 'physionet':
        params_file = 'params_phy.json'
    else:
        raise Exception('Invalid/unspecified experiment! Please check again (mujoco or syn)')
    
    with open(os.path.join('params', params_file), 'r') as f:
        params = json.load(f)
        f.close()
    
    input_size: int = params['input_size']
    hidden_size: int = params['hidden_size']
    output_size: int = params['output_size']
    dropout: bool = params['dropout'] 
    data_set: str = params['data_set']
    batch_size: int = params['batch_size']  # Remember to divide the batch_size by num_gpu yourself if using multi_gpu
    sequence_length: int = params['sequence_length']
    step_size: float = params['step_size']
    rescale_all: bool = params['rescale_all']
    multi_gpu: bool = params['multi_gpu']
    num_epochs: int = params['num_epochs']
    learning_rate: float = params['learning_rate']
    mode: str = params['mode']
    # For RNN only baseline. If not specified it will be False
    bypass_evolver: bool = params['bypass_evolver'] if 'bypass_evolver' in params else False
    gpus: str = params['gpus'] if 'gpus' in params else '0'  # Specifying what GPUs you want to use, otherwise use gpu 0

    parser.add_argument('--input_size', type=int, default=input_size)
    parser.add_argument('--step_size', type=float, default=step_size)
    parser.add_argument('--hidden_size', type=int, default=hidden_size)
    parser.add_argument('--output_size', type=int, default=output_size)
    parser.add_argument('--dropout', type=bool, default=dropout)
    parser.add_argument('--data_set', type=str, default=data_set)
    parser.add_argument('--batch_size', type=int, default=batch_size)
    parser.add_argument('--sequence_length', type=int, default=sequence_length)
    parser.add_argument('--rescale_all', type=bool, default=rescale_all)
    parser.add_argument('--multi_gpu', type=bool, default=multi_gpu)
    parser.add_argument('--num_epochs', type=int, default=num_epochs)
    parser.add_argument('--learning_rate', type=float, default=learning_rate)
    parser.add_argument('--mode', type=str, default=mode)
    parser.add_argument('--bypass_evolver', type=bool, default=bypass_evolver)
    parser.add_argument('--gpus', type=str, default=gpus)

    # parse params
    hparams, unknown = parser.parse_known_args()
    
    model = main(hparams)
    
    print(f"Run finished at {datetime.now()}")
    print(f"Training completed, total time: {time.time() - start_time} sec")
