#!/home/xqding/apps/miniconda3/envs/jop/bin/python
#SBATCH --job-name=contact
#SBATCH --time=00:20:00
#SBATCH --partition=gpu
#SBATCH --array=0-49
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --nodes=1
#SBATCH --output=./slurm_output/contact_%A_%a.out
#SBATCH --open-mode=truncate

import mdtraj
import numpy as np
import tomllib
import pandas as pd
from dltoolbox.aa_code import aa_code_123
import os
import pickle
import time

time.sleep(np.random.rand() * 50)

with open("/home/xqding/projects/PAR_FUS/Kd/data/seq.toml", "rb") as file_handle:
    seq = tomllib.load(file_handle)
protein_seq = seq['FUS']

stride = 10
T = 430
idx = 0
N_protein = 100
N_PAR = 10
name = 'WT'
output_dir = f"./{name}/output/N_protein_{N_protein}_N_PAR_{N_PAR}/"

top = mdtraj.load_psf(f"{output_dir}/topology.psf")
traj = mdtraj.load_dcd(
    f"{output_dir}/traj/llps_production_T_{T:.2f}_idx_{idx}_stride_{stride}.dcd", top
)
traj = traj[len(traj) // 2 :]

L_protein = len(protein_seq)
L_PAR = 16

idx_PAR = range(N_protein*L_protein, N_protein*L_protein+N_PAR*L_PAR)
idx_pair = np.zeros((len(idx_PAR), 2))
idx_pair[:,1] = idx_PAR

r_cut = 1.2
freq_contact = []

idx_task = int(os.environ["SLURM_ARRAY_TASK_ID"])


for idx in range(L_protein*idx_task*2, L_protein*(idx_task + 1)*2):
    idx_pair[:,0] = idx
    dist = mdtraj.compute_distances(traj, idx_pair)
    f = np.mean(np.sum(dist < r_cut, axis = 1))
    freq_contact.append(f)
    print(f"{idx}/{L_protein*2}", flush = True)

freq_contact = np.array(freq_contact).reshape((2, L_protein))

os.makedirs(f"{output_dir}/contact", exist_ok = True)
with open(f"{output_dir}/contact/freq_contact_{idx_task}.pkl", "wb") as file_handle:
    pickle.dump(freq_contact, file_handle)
