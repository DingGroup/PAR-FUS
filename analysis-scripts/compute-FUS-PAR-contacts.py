#!/cluster/tufts/dinglab/shared_apps/miniconda3/envs/xd/bin/python
#SBATCH --job-name=FUS-PAR-contact
#SBATCH --partition=batch
#SBATCH --time=00:10:00
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --array=0-99
#SBATCH --mem=48G
#SBATCH --output=./slurm_output/%A_%a_contact.out

import os
import mdtraj, pickle, tomllib
import numpy as np
from sys import exit
import pandas as pd
from dltoolbox.aa_code import aa_code_123

dir_go_model = "/cluster/tufts/dinglab/kyue02/Kun_FUS_PAR/0_Go_model/"
with open(f"{dir_go_model}/seq.toml", "rb") as file_handle:
    seq = tomllib.load(file_handle)
protein_seq = seq['FUS']


params = pd.read_csv(
    "/cluster/tufts/dinglab/xding07/projects/PAR_FUS_PNAS_FF/data/params_hps_M1.csv",
    header=0,
    index_col=0,
)

sigmas = np.array([params.loc[aa_code_123[aa], "sigma"] for aa in protein_seq])
cutoffs = (sigmas + params.loc['PAR', 'sigma']) / 2 * 2**(1/6)
#cutoffs = (sigmas + params.loc['PAR', 'sigma']) / 2 * 2
#cutoffs = np.ones(len(cutoffs)) * 1.2


name, N_protein, N_PAR, idx = 'WT', 100, 10, 0
stride = 1
T = 380
idx_task = int(os.environ["SLURM_ARRAY_TASK_ID"])


wkdir = "/cluster/tufts/dinglab/kyue02/Kun_FUS_PAR/4_analyse/contact"

if N_PAR != 0:
    top = mdtraj.load_psf("/cluster/tufts/dinglab/kyue02/PAR_FUS_PNAS_FF/LLPS/WT/output/N_protein_100_N_PAR_10/topology.psf")
else:
    top = mdtraj.load_psf(f"./topology_WT.psf")
recenter_traj_dir = f"{wkdir}/1_traj_CoM"
recenter_dcd = f"llps_prod_{name}_N_protein_{N_protein}_N_PAR_{N_PAR}_T_{T:.2f}_second_half.dcd"
traj = mdtraj.load_dcd(f"{recenter_traj_dir}/{recenter_dcd}", top)

L_protein = len(protein_seq)
L_PAR = 16

idx_PAR = range(N_protein*L_protein, N_protein*L_protein+N_PAR*L_PAR)
idx_pair = np.zeros((len(idx_PAR), 2))
idx_pair[:,1] = idx_PAR

r_cut = 1.2
#r_cut = 1.0

os.makedirs("./output/2_freq_data", exist_ok = True)
contact_dict = {}

freq_contact = []
for idx in range(L_protein*idx_task, L_protein*(idx_task + 1)):
    # pairwise matrix: shape = (N_PAR*16, 2)
    idx_pair[:,0] = idx
    # distance between ith atom and PAR atoms: shape = (nframe, N_PAR*16)
    dist = mdtraj.compute_distances(traj, idx_pair)
    # boolean value: dist < r_cut, shape = (nframe, N_PAR*16)
    # the contact frequency between ith atom and all PAR atoms
    # np.sum(dist < r_cut, axis = 1): shape = (nframe) 
    # f is the average frequency
    f = np.mean(np.sum(dist < cutoffs[idx - L_protein*idx_task], axis = 1))
    freq_contact.append(f)
# freq_contact: average freq. for ith protein
# len(freq_contact) = 526

    
with open(
    f"./output/2_freq_data/{name}_N_protein_{N_protein}_N_PAR_{N_PAR}_T_{T:.2f}_protein_{idx_task}_new_cutoff.pkl", "wb"
    ) as file_handle:
    pickle.dump(freq_contact, file_handle)
