#!/usr/bin/bash

# @author: Ahmed Khorshid, Ting Fung Lam, Yony Bresler, Khalid Eidoo
# @license: Crater Labs (C)

# Commands to run experiment for our model. Please comment the commands for the experiment you want to skip running
# Use nohup on this to avoid interruptions
# nohup sh schedule_int.sh > nohup.out &

# If you want to switch to dopri5 solver: add --solver dopri5

mkdir lightning_logs

echo "Run 0: Mujuco 50" &&
python train_int.py --experiment mujoco &> lightning_logs/intv0.out &&
echo "Run 1: Mujoco 10" &&
python train_int.py --experiment mujoco --data_set "../data/Mujoco_10_int.h5" --sequence_length 9 &> lightning_logs/intv1.out &&

echo "Run 2: Syn 0.1" &&
python train_int.py --experiment syn &> lightning_logs/synintv0.out &&
echo "Run 3: Syn 0.001" &&
python train_int.py --experiment syn --data_set "0.001" &> lightning_logs/synintv1.out &&

echo "Run physionet" &&
python train_int.py --experiment physionet &> lightning_logs/phyintv0.out &&

echo "Run MIMIC" &&
python train_int.py --experiment mimic &> lightning_logs/mimicintv0.out &&
echo "Finished!"