#!/cluster/tufts/dinglab/shared_apps/miniconda3/envs/xd/bin/python
#SBATCH --job-name=center
#SBATCH --time=02:00:00
#SBATCH --partition=dinglab
#SBATCH --mem=60G
#SBATCH --array=0,2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
##SBATCH --gres=gpu:gtx1080:1
#SBATCH --output=./slurm_output/center_%A_%a.out
#SBATCH --open-mode=truncate

import mdtraj
import numpy as np
import argparse
import tomllib
import pandas as pd
import scipy.cluster.hierarchy as sch
from dltoolbox.aa_code import aa_code_123
import os

parser = argparse.ArgumentParser()
parser.add_argument("--name", type=str, default="WT") 
parser.add_argument("--N_protein", type=int, default=100)
parser.add_argument("--N_PAR", type=int, default=10)
parser.add_argument("--idx", type=int, default=0)

args = parser.parse_args()
name = args.name
N_protein = args.N_protein
N_PAR = args.N_PAR
idx = args.idx

with open("/cluster/tufts/dinglab/xding07/projects/PAR_FUS_PNAS_FF/data/seq.toml", "rb") as file_handle:
    seq = tomllib.load(file_handle)    
if name == 'WT':
    protein_seq = seq['FUS']
else:
    protein_seq = seq[name]

params = pd.read_csv(
    "/cluster/home/xding07/dinglab/xding07/projects/PAR_FUS_PNAS_FF/data/params_hps_M1.csv",
    header=0,
    index_col=0,
)

output_dir = f"./{name}/output/N_protein_{N_protein}_N_PAR_{N_PAR}/"
masses = np.array([params.loc[aa_code_123[aa], "mass"] for aa in protein_seq])

top = mdtraj.load_psf(f"{output_dir}/topology.psf")
#Ts = np.linspace(250, 380, 14)
Ts = np.linspace(380, 470, 10)

idx_task = int(os.environ["SLURM_ARRAY_TASK_ID"])
T = Ts[idx_task]

stride = 10
traj = mdtraj.load_dcd(
    f"{output_dir}/traj/llps_production_T_{T:.2f}_idx_{idx}.dcd", top, stride=stride
)


center_of_mass = []
for i in range(N_protein):
    xyz = traj.xyz[:,len(protein_seq)*i:len(protein_seq)*(i+1),:]
    c = np.sum(xyz * masses[None, :, None], 1) / masses.sum()
    center_of_mass.append(c)

center_of_mass = np.stack(center_of_mass, axis=1)

for idx_frame in range(len(traj)):
    box_lengh = traj.unitcell_lengths[idx_frame]
    d = center_of_mass[idx_frame, :, None, :] - center_of_mass[idx_frame, None,:,:]
    d = d - np.round(d / box_lengh) * box_lengh
    d = np.sqrt(np.sum(d**2, axis=2))

    d = d[np.triu_indices(N_protein, 1)]
    Z = sch.linkage(d, method="single")
    clusters = sch.fcluster(Z, 5, criterion='distance')
    cluster_size = np.bincount(clusters)

    largest_cluster_index = np.argmax(cluster_size)
    largest_cluster_chain_idx = np.where(clusters == largest_cluster_index)[0]
    cm_list = []
    for i in largest_cluster_chain_idx:
        xyz = traj.xyz[idx_frame, len(protein_seq)*i:len(protein_seq)*(i+1), :]
        cm = np.sum(xyz * masses[:,None], 0) / masses.sum()
        if cm[2] > box_lengh[2] / 2:
            cm[2] -= box_lengh[2]
        cm_list.append(cm)
    cm = np.stack(cm_list, axis=0)
    cm = cm.mean(0)

    # particle_index = np.concatenate([np.arange(i*len(protein_seq), (i+1)*len(protein_seq)) for i in largest_cluster_chain_idx])
    # xyz = traj.xyz[idx_frame, particle_index, :]
    # masses = np.concatenate([masses for i in range(N_protein)])
    # masses = masses[particle_index]
    # cm = np.sum(xyz * masses[:,None], 0) / masses.sum()

    xyz = traj.xyz[idx_frame, :, :]

    xyz = xyz - cm[None, :]
    z = xyz[:, 2]
    z[z >= box_lengh[2] / 2] -= box_lengh[2]
    xyz[:, 2] = z
    traj.xyz[idx_frame, :, :] = xyz

    print(idx_frame)

traj.save_dcd(f"{output_dir}/traj/llps_production_T_{T:.2f}_idx_{idx}_stride_{stride}.dcd")