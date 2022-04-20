# Crater Labs ODE_RNN

## Installation

First install pytorch stuff then install the rest of `requirements.txt`.
```bash
pip3 install torch==1.10.2+cu113 torchvision==0.11.3+cu113 torchaudio==0.10.2+cu113 -f https://download.pytorch.org/whl/cu113/torch_stable.html
pip3 install -r requirements.txt
```

## Running
Run `train.py` for our model and `train_int`.py for odeint model. Please specify which experiment (`syn` or `mujoco`) you want to run with `--experiment` flag  
Or run `my_run_schedule.sh` for our model or `schedule.sh` scripts for odeint to run the experiments you want.

## Contents
`train.py` and `train_int.py` are execution files for our model and odeint respectively.  
`model.py` and `model_int.py` are the model files.  
`my_run_schedule.sh` and `schedule.sh` are scripts to run sample experiments for our model and odeint respectively.  
`evaluation*.ipynb` are notebooks to evaluate the models after training. `syn` means for synthetic data experiments or else it means for MuJoCo experiments.  
`dataloader.py` and `dataloader_syn.py` are the dataloaders for training the models.
`data` folder contains the data for MuJoCo experiments.  
`params` folder contains the default hyperparameters for the experiments. 