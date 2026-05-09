#!/home/xqding/apps/miniconda3/envs/jop/bin/python
#SBATCH --job-name=density
#SBATCH --time=00:20:00
#SBATCH --partition=gpu
#SBATCH --array=0-9
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --nodes=1
##SBATCH --gres=gpu:gtx1080:1
#SBATCH --output=./slurm_output/density_%A_%a.out
#SBATCH --open-mode=truncate

import mdtraj
import numpy as np
import argparse
import tomllib
import pandas as pd
from dltoolbox.aa_code import aa_code_123
from sys import exit
import os
import pickle

parser = argparse.ArgumentParser()
parser.add_argument("--name", type=str, default="RGG3PY") 
parser.add_argument("--N_protein", type=int, default=150)
parser.add_argument("--N_PAR", type=int, default=15)
parser.add_argument("--idx", type=int, default=0)

args = parser.parse_args()
name = args.name
N_protein = args.N_protein
N_PAR = args.N_PAR
idx = args.idx
PAR_length = 16

output_dir = f"./{name}/output/N_protein_{N_protein}_N_PAR_{N_PAR}/"

with open("/home/xqding/projects/PAR_FUS/Kd/data/seq.toml", "rb") as file_handle:
    seq = tomllib.load(file_handle)
if name == 'WT':
    protein_seq = seq['FUS']
else:
    protein_seq = seq[name]    


params = pd.read_csv(
    "/home/xqding/projects/PAR_FUS/Kd/data/params_hps_Urry.csv",
    header=0,
    index_col=0,
)

top = mdtraj.load_psf(f"{output_dir}/topology.psf")
masses = np.array([params.loc[aa_code_123[aa], "mass"] for aa in protein_seq])
masses = np.tile(masses, N_protein)
masses = np.concatenate([masses, np.ones(N_PAR*PAR_length)*params.loc['PAR', 'mass']])

particle_index = np.concatenate(
    [
        np.arange(i * len(protein_seq), (i + 1) * len(protein_seq))
        for i in range(N_protein)
    ]
)

top = mdtraj.load_psf(f"{output_dir}/topology.psf")
#Ts = np.linspace(250, 380, 14)
Ts = np.linspace(380, 470, 10)

idx_task = int(os.environ["SLURM_ARRAY_TASK_ID"])
#idx_task = 0

T = Ts[idx_task]

stride = 10
traj = mdtraj.load_dcd(
    f"{output_dir}/traj/llps_production_T_{T:.2f}_idx_{idx}_stride_{stride}.dcd", top
)
traj = traj[len(traj) // 2 :]

x_length, y_length, z_length = traj.unitcell_lengths[0]

zs = np.linspace(-z_length / 2, z_length / 2, 61)
density = []
for i, z in enumerate(zs[:-1]):
    z_left = z
    z_right = zs[i + 1]
    flag = (traj.xyz[:, :, 2] > z_left) & (
        traj.xyz[:, :, 2] <= z_right
    )
    m = np.mean(np.sum(flag * masses, -1))

    v = x_length * y_length * (z_right - z_left) * 1e-21  # ml
    rho = m * 1.66054e-24 * 1e3 / v  # mg/ml

    density.append(rho)

    print(i, z, rho)

z_left, z_right = -5, 5
flag = (traj.xyz[:, :, 2] > z_left) & (
    traj.xyz[:, :, 2] <= z_right
)
m = np.mean(np.sum(flag * masses, -1))
v = x_length * y_length * (z_right - z_left) * 1e-21  # ml
rho_high = m * 1.66054e-24 * 1e3 / v  # mg/ml

z_left, z_right = -50, 50
flag = (traj.xyz[:, :, 2] < z_left) | (
    traj.xyz[:, :, 2] > z_right
)
m = np.mean(np.sum(flag * masses, -1))
v = x_length * y_length * (z_length - (z_right - z_left)) * 1e-21  # ml
rho_low = m * 1.66054e-24 * 1e3 / v  # mg/ml

os.makedirs(f"{output_dir}/density", exist_ok=True)
with open(
    f"{output_dir}/density/density_T_{T:.2f}_idx_{idx}.pkl", "wb"
) as file_handle:
    pickle.dump(
        {
            "z": 0.5 * (zs[0:-1] + zs[1:]),
            "density": density,
            "rho_high": rho_high,
            "rho_low": rho_low,
        },
        file_handle,
    )
