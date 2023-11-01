# Crater Labs ODE_RNN
Please install and use git-lfs to clone this repo to obtain the datasets with it

## Installation

First install pytorch stuff then install the rest of `requirements.txt`.
Note: Must use Python 3.6 - 3.9 and CUDA 11.3 for this version of pytorch to work
```bash
pip install --upgrade pip wheel
pip3 install torch==1.10.2+cu113 torchvision==0.11.3+cu113 torchaudio==0.10.2+cu113 -f https://download.pytorch.org/whl/torch/ -f https://download.pytorch.org/whl/torchvision -f https://download.pytorch.org/whl/torchaudio/
pip3 install -r requirements.txt
```

## Running
First change directory to `src` using `cd src` command.  
Run `train.py` for our model. Please specify which experiment (`syn` or `mujoco`) you want to run with `--experiment` flag  
For the odeint model, please `cd src/odeint` and run `train_int.py`
Or run `my_run_schedule.sh` for our model or `schedule.sh` scripts for odeint to run the experiments you want.
The test result after training will be recorded in the `.out` output file  
We are using Nvidia PyTorch Release 21.10 Docker container image for our experiemnts.
MIMIC experiments requires 163 GB of CPU memory for our environment.

## Contents
`train.py` and `odeint/train_int.py` are execution files for our model and odeint respectively.  
`model.py` and `odeint/model_int.py` are the model files.  
`schedule.sh` and `odeint/schedule_int.sh` are scripts to run sample experiments for our model and odeint respectively.  
`dataloader.py` and `dataloader_syn.py` are the dataloaders for training the models.
`data` folder contains the data for MuJoCo experiments.  
`params` folder contains the default hyperparameters for the experiments. 

## Data processing for MIMIC-IV
* Request access to MIMIC-IV data and download MIMIC-IV v1.0 files  
https://physionet.org/content/mimiciv/1.0/

* Run the notebooks from the following repo, finally run datamerging.ipynb to yield `full_dataset.csv`
https://github.com/mbilos/neural-flows-experiments/tree/master/nfe/experiments/gru_ode_bayes/data_preproc

* Modify `get_data.py` at line 64 and insert a line to save `full_data` as a csv
```
full_data.to_csv('data/MIMIC-IV-intercepted.csv')
```
https://github.com/mbilos/neural-flows-experiments/blob/master/nfe/experiments/gru_ode_bayes/lib/get_data.py

* Run the python script `MIMIC-IV_processing.py` from this repo using the csv file from above

Reference:  
Marin Biloˇs, Johanna Sommer, Syama Sundar Rangapuram, Tim Januschowski, and Stephan G¨unnemann. Neural flows: Efficient alternative to neural ODEs. Advances in Neural Information Processing Systems, 2021.