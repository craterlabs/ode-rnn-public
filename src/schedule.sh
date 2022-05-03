#!/usr/bin/bash

# @author: Ahmed Khorshid, Ting Fung Lam, Yony Bresler, Khalid Eidoo
# @license: Crater Labs (C)

# Commands to run experiment for our model. Please uncomment the commands for the experiment you want to run
# Use nohup on this to avoid interruptions
# nohup sh schedule.sh > nohup.out &

# If you want to switch datasets, add the corresponding flags to the experiments you want to run.
# See the last experiment for Mujoco/Synthetic below for examples

mkdir lightning_logs

# echo "Mujoco Run 0: Default"
# python train.py --experiment mujoco &> lightning_logs/v0.out &&
# echo "Mujoco Run 1: adaptive_fixed"  &&
# python train.py --experiment mujoco --mode adaptive_fixed &> lightning_logs/v1.out  &&
# echo "Mujoco Run 2: adaptive_geometric" &&
# python train.py --experiment mujoco --mode adaptive_geometric &> lightning_logs/v2.out &&
# echo "Mujoco Run 3: Default, multi-gpu" &&
# python train.py --experiment mujoco --batch_size 25 --multi_gpu True --gpus 0,1 &> lightning_logs/v3.out &&
# echo "Mujoco Run 4: adaptive_fixed, multi-gpu" &&
# python train.py --experiment mujoco --mode adaptive_fixed --batch_size 25 --multi_gpu True --gpus 0,1 &> lightning_logs/v4.out &&
# echo "Mujoco Run 5: adaptive_geometric, multi-gpu" &&
# python train.py --experiment mujoco --mode adaptive_geometric --batch_size 25 --multi_gpu True --gpus 0,1 &> lightning_logs/v5.out &&
# echo "Mujoco Run 6: RNN bypass evolver" &&
# python train.py --experiment mujoco --bypass_evolver True &> lightning_logs/v5.out &&
# echo "Mujoco Run 0/10: Default Mujoco 10" &&
# python train.py --experiment mujoco --data_set "data/Mujoco_10.h5" --sequence_length 9 &> lightning_logs/v010.out &&

# echo "Synthetic Run 0: Default"
# python train.py --experiment syn &> lightning_logs/synv0.out &&
# echo "Synthetic Run 1: adaptive_fixed"  &&
# python train.py --experiment syn --mode adaptive_fixed &> lightning_logs/synv1.out  &&
# echo "Synthetic Run 2: adaptive_geometric" &&
# python train.py --experiment syn --mode adaptive_geometric &> lightning_logs/synv2.out &&
# echo "Synthetic Run 3: Default, multi-gpu" &&
# python train.py --experiment syn --batch_size 25 --multi_gpu True --gpus 0,1 &> lightning_logs/synv3.out &&
# echo "Synthetic Run 4: adaptive_fixed, multi-gpu" &&
# python train.py --experiment syn --mode adaptive_fixed --batch_size 25 --multi_gpu True --gpus 0,1 &> lightning_logs/synv4.out &&
# echo "Synthetic Run 5: adaptive_geometric, multi-gpu" &&
# python train.py --experiment syn --mode adaptive_geometric --batch_size 25 --multi_gpu True --gpus 0,1 &> lightning_logs/synv5.out &&
# echo "Synthetic Run 6: RNN bypass evolver" &&
# python train.py --experiment syn --bypass_evolver True &> lightning_logs/synv6.out &&
# echo "Synthetic Run 0/0001: Default synthetic data 0.001"
# python train.py --experiment syn --data_set "0.001" &> lightning_logs/synv00001.out &&

# echo "Physionet Run 0: Default"
# python train.py --experiment physionet &> lightning_logs/phyv0.out &&
# echo "Physionet Run 1: adaptive_fixed"  &&
# python train.py --experiment physionet --mode adaptive_fixed &> lightning_logs/phyv1.out  &&
# echo "Physionet Run 2: adaptive_geometric" &&
# python train.py --experiment physionet --mode adaptive_geometric &> lightning_logs/phyv2.out &&
# echo "Physionet Run 3: Default, multi-gpu" &&
# python train.py --experiment physionet --batch_size 25 --multi_gpu True --gpus 0,1 &> lightning_logs/phyv3.out &&
# echo "Physionet Run 4: adaptive_fixed, multi-gpu" &&
# python train.py --experiment physionet --mode adaptive_fixed --batch_size 25 --multi_gpu True --gpus 0,1 &> lightning_logs/phyv4.out &&
# echo "Physionet Run 5: adaptive_geometric, multi-gpu" &&
# python train.py --experiment physionet --mode adaptive_geometric --batch_size 25 --multi_gpu True --gpus 0,1 &> lightning_logs/phyv5.out &&
# echo "Physionet Run 6: RNN bypass evolver" &&
# python train.py --experiment physionet --bypass_evolver True &> lightning_logs/phyv6.out &&

# Spiral Tests
# python train.py --experiment spiral &> lightning_logs/spiralv01.out &&
# python train.py --experiment spiral --bypass_evolver True &> lightning_logs/spiralv61.out &&

echo "Finished!"
