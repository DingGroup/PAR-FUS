#!/cluster/tufts/dinglab/shared_apps/miniconda3/envs/xd/bin/python
#SBATCH --job-name=contact
#SBATCH --time=02:00:00
#SBATCH --partition=dinglab
#SBATCH --array=0-99
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=5G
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
from sys import exit

time.sleep(np.random.rand() * 50)

with open(
    "/cluster/tufts/dinglab/xding07/projects/PAR_FUS_PNAS_FF/data/seq.toml", "rb"
) as file_handle:
    seq = tomllib.load(file_handle)
protein_seq = seq["FUS"]

stride = 10
T = 400
idx_pos = 0
N_protein = 100
N_PAR = 10
name = "Ymut"
output_dir = f"./{name}/output/N_protein_{N_protein}_N_PAR_{N_PAR}/"

top = mdtraj.load_psf(f"{output_dir}/topology.psf")
traj = mdtraj.load_dcd(
    f"{output_dir}/traj/llps_production_T_{T:.2f}_idx_{idx_pos}_stride_{stride}.dcd",
    top,
)
traj = traj[len(traj) // 2 :]

L_protein = len(protein_seq)
L_PAR = 16


idx_task = int(os.environ["SLURM_ARRAY_TASK_ID"])
idx_protein = idx_task


idx_target = np.arange(0, L_protein * N_protein)
r_cut = 1.0

intra_contact = np.zeros((L_protein, L_protein))
inter_contact = np.zeros((L_protein, L_protein))
total_contact = np.zeros((L_protein, L_protein))

if N_PAR > 0:
    ## compute the distances between the ith protein and all PARs
    ## find out the frames that the protein is in contact with any PAR
    idx_PAR = range(N_protein * L_protein, N_protein * L_protein + N_PAR * L_PAR)
    distances = []
    for idx_pos in range(L_protein):
        pairs = np.zeros((len(idx_PAR), 2), dtype=int)
        pairs[:, 0] = idx_pos + L_protein * idx_protein
        pairs[:, 1] = idx_PAR
        dist = mdtraj.compute_distances(traj, pairs).min(axis=1)
        distances.append(dist)
        print("idx_pos:", idx_pos, flush=True)

    distances = np.array(distances)
    frame_in_contact = np.any(distances < 1.2, axis=0)
    traj = traj[frame_in_contact]

for idx_pos in range(L_protein):
    pairs = np.zeros((len(idx_target), 2), dtype=int)
    pairs[:, 0] = idx_pos + L_protein * idx_protein
    pairs[:, 1] = idx_target

    dist = mdtraj.compute_distances(traj, pairs)
    dist = dist.reshape((dist.shape[0], N_protein, L_protein))
    contact = dist < r_cut
    
    
    intra_contact[idx_pos] = np.mean(contact[:, idx_protein, :], 0)
    inter_contact[idx_pos] = np.any(np.delete(contact, idx_protein, axis=1), axis=1).mean(0)
    total_contact[idx_pos] = np.any(contact, axis=1).mean(0)


    # contact = np.mean(dist < r_cut, 0)
    # contact = contact.reshape((N_protein, L_protein))

    # intra_contact[idx_pos] = contact[idx_protein, :]
    # inter_contact[idx_pos] = np.sum(np.delete(contact, idx_protein, axis=0), axis=0)
    # total_contact[idx_pos] = contact.sum(axis=0)

    print("idx_pos:", idx_pos, flush=True)

os.makedirs(f"{output_dir}/contact", exist_ok=True)

with open(
    f"{output_dir}/contact/contact_T_{T}_idx_protein_{idx_protein}.pkl", "wb"
) as file_handle:
    pickle.dump(
        {"intra": intra_contact, "inter": inter_contact, "total": total_contact},
        file_handle,
    )
