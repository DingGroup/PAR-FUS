#!/cluster/tufts/dinglab/shared_apps/miniconda3/envs/xd/bin/python
#SBATCH --job-name=contact
#SBATCH --time=01:00:00
#SBATCH --partition=dinglab
#SBATCH --array=0-99
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=./slurm_output/contact_%A_%a.out
#SBATCH --open-mode=truncate

import os, sys, time, shutil
import mdtraj, pickle, tomllib
import numpy as np
import pandas as pd
from sys import exit
from dltoolbox.aa_code import aa_code_123


name, N_protein, N_PAR, idx = 'WT', 100, 0, 0
T = 380

dir_go_model = "/cluster/tufts/dinglab/kyue02/Kun_FUS_PAR/0_Go_model/"
with open(f"{dir_go_model}/seq.toml", "rb") as file_handle:
    seq = tomllib.load(file_handle)
protein_seq = seq['FUS'] #if name == 'WT' else seq[name]

params = pd.read_csv(
    "/cluster/tufts/dinglab/xding07/projects/PAR_FUS_PNAS_FF/data/params_hps_M1.csv",
    header=0,
    index_col=0,
)

sigmas = np.array([params.loc[aa_code_123[aa], "sigma"] for aa in protein_seq])
#cutoffs = (sigmas + params.loc['PAR', 'sigma']) / 2 * 2**(1/6)
cutoffs = (sigmas + params.loc['PAR', 'sigma']) / 2 * 2

top_dir = f"/cluster/tufts/dinglab/kyue02/PAR_FUS_PNAS_FF/LLPS/{name}/output/N_protein_{N_protein}_N_PAR_{N_PAR}"

if N_PAR != 0:
    top_path = "/cluster/tufts/dinglab/kyue02/PAR_FUS_PNAS_FF/LLPS/WT/output/N_protein_100_N_PAR_10/topology.psf"
else:
    top_path = "/cluster/tufts/dinglab/kyue02/PAR_FUS_PNAS_FF/LLPS/WT/output/N_protein_100_N_PAR_0/topology.psf"

top = mdtraj.load_psf(top_path)

# top_path = f"./topology_WT.psf" if N_PAR == 0 else f"./topology_PAR.psf"
# if not os.path.isfile(top_path):
#    shutil.copyfile(f"{top_dir}/topology.psf", top_path)


# if name == 'Ymut':
#     mut_residue = [41, 113]
#     print(f"Ymut residue position: {mut_residue}", flush=True)
#     mut_dir = "/cluster/tufts/dinglab/kyue02/Kun_FUS_PAR/2_LLPS_Tc/3_Ymut"
#     top_path = f"{mut_dir}/1_traj_{mut_residue[0]}_{mut_residue[1]}/topology.psf"
#     top = mdtraj.load_psf(top_path)
# elif name == 'org_Ymut':
#     mut_dir = "/cluster/tufts/dinglab/kyue02/Kun_FUS_PAR/2_LLPS_Tc/4_YmutS161"
#     top_path = f"/cluster/tufts/dinglab/kyue02/PAR_FUS_PNAS_FF/LLPS/Ymut/output/N_protein_100_N_PAR_10/topology.psf"
#     top = mdtraj.load_psf(top_path)

stride = 5
if N_PAR != 0:
    traj_dir = f"/cluster/tufts/dinglab/kyue02/Kun_FUS_PAR/2_LLPS_Tc/1_FUS/1_traj/llps_production_T_{T:.2f}_idx_0.dcd"
    #traj_dir = f"{mut_dir}/2_prod_traj_{mut_residue[0]}_{mut_residue[1]}/llps_production_T_{T:.2f}_idx_0.dcd"
    #traj_dir = f"/cluster/tufts/dinglab/kyue02/Kun_FUS_PAR/2_LLPS_Tc/4_YmutS161/1_traj/llps_production_T_{T:.2f}_idx_0.dcd"
else:
    traj_dir = f'/cluster/tufts/dinglab/kyue02/Kun_FUS_PAR/2_LLPS_Tc/2_WT/1_traj/llps_production_T_{T:.2f}_idx_0.dcd'
traj = mdtraj.load_dcd(traj_dir, top, stride=stride)
traj = traj[len(traj) // 2 :]


L_protein = len(protein_seq)
L_PAR = 16

idx_task = int(os.environ["SLURM_ARRAY_TASK_ID"])

idx_protein = idx_task


idx_target = np.arange(0, L_protein * N_protein)
r_cut = 1.2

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
    frame_in_contact = np.any(distances < cutoffs[idx_pos], axis=0)
    traj = traj[frame_in_contact]


for idx_pos in range(L_protein):
    pairs = np.zeros((len(idx_target), 2), dtype=int)
    pairs[:, 0] = idx_pos + L_protein * idx_protein
    pairs[:, 1] = idx_target

    dist = mdtraj.compute_distances(traj, pairs)
    dist = dist.reshape((dist.shape[0], N_protein, L_protein))

    r_cut = (sigmas[idx_pos] + sigmas) / 2 * 2**(1/6)
    contact = dist < r_cut
    
    intra_contact[idx_pos] = np.mean(contact[:, idx_protein, :], 0)
    #print(intra_contact[idx_pos].shape, np.max(intra_contact[idx_pos]), np.min(intra_contact[idx_pos]))
    inter_contact[idx_pos] = np.any(np.delete(contact, idx_protein, axis=1), axis=1).mean(0)
    #print(inter_contact[idx_pos].shape, np.max(inter_contact[idx_pos]), np.min(inter_contact[idx_pos]))
    total_contact[idx_pos] = np.any(contact, axis=1).mean(0)

    print("idx_pos:", idx_pos, flush=True)

if name == 'Ymut':
    outdir = f"contact_{name}_{mut_residue[0]}_{mut_residue[1]}_N_PAR_{N_PAR}"
elif name == 'org_Ymut':
    outdir = f"contact_{name}"

outdir = f"contact_{name}_N_PAR_{N_PAR}"
os.makedirs(outdir, exist_ok=True)

with open(
    f"./{outdir}/contact_T_{T}_idx_protein_{idx_protein}.pkl", "wb"
) as file_handle:
    pickle.dump(
        {"intra": intra_contact, "inter": inter_contact, "total": total_contact},
        file_handle,
    )
