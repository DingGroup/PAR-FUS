#!/cluster/tufts/dinglab/shared_apps/miniconda3/envs/xd/bin/python
# fmt: off
#SBATCH --job-name=rg
#SBATCH --time=01:00:00
#SBATCH --partition=batch
#SBATCH --array=0-99
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --output=./slurm_output/rg_%A_%a.out
#SBATCH --open-mode=truncate
# fmt: on

import os, tomllib, pickle
import mdtraj
import numpy as np
import pandas as pd
from dltoolbox.aa_code import aa_code_123

name, N_protein, N_PAR = "WT", 100, 10
T = 380

dir_go_model = "/cluster/tufts/dinglab/kyue02/Kun_FUS_PAR/0_Go_model/"
with open(f"{dir_go_model}/seq.toml", "rb") as f:
    seq = tomllib.load(f)
protein_seq = seq["FUS"]
L_protein = len(protein_seq)
L_PAR = 16

params = pd.read_csv(
    "/cluster/tufts/dinglab/xding07/projects/PAR_FUS_PNAS_FF/data/params_hps_M1.csv",
    header=0,
    index_col=0,
)
sigmas = np.array([params.loc[aa_code_123[aa], "sigma"] for aa in protein_seq])
cutoffs_PAR = (sigmas + params.loc["PAR", "sigma"]) / 2 * 2 ** (1 / 6)
cutoffs_PAR[:] = 1.2


top_path = "/cluster/tufts/dinglab/kyue02/PAR_FUS_PNAS_FF/LLPS/WT/output/N_protein_100_N_PAR_10/topology.psf"
top = mdtraj.load_psf(top_path)
traj_path = f"/cluster/tufts/dinglab/kyue02/Kun_FUS_PAR/2_LLPS_Tc/1_FUS/1_traj/llps_production_T_{T:.2f}_idx_0.dcd"

stride = 5
traj = mdtraj.load_dcd(traj_path, top, stride=stride)
traj = traj[len(traj) // 2 :]

idx_protein = int(os.environ["SLURM_ARRAY_TASK_ID"])
print(f"Protein {idx_protein}, {len(traj)} frames", flush=True)

idx_PAR = np.arange(N_protein * L_protein, N_protein * L_protein + N_PAR * L_PAR)

# Minimum distance from each residue to any PAR bead, shape (L_protein, n_frames)
min_dist_to_PAR = np.zeros((L_protein, len(traj)))
for idx_pos in range(L_protein):
    pairs = np.zeros((len(idx_PAR), 2), dtype=int)
    pairs[:, 0] = idx_pos + L_protein * idx_protein
    pairs[:, 1] = idx_PAR
    min_dist_to_PAR[idx_pos] = mdtraj.compute_distances(traj, pairs).min(axis=1)
    print(f"idx_pos: {idx_pos}", flush=True)

# Frame is "bound" if any residue is within its per-residue PAR cutoff
frame_bound = np.any(min_dist_to_PAR < cutoffs_PAR[:, None], axis=0)

# Rg of this protein for all frames
protein_atoms = np.arange(idx_protein * L_protein, (idx_protein + 1) * L_protein)
rg = mdtraj.compute_rg(traj.atom_slice(protein_atoms))  # nm, shape (n_frames,)

n_bound = frame_bound.sum()
print(f"bound: {n_bound}/{len(traj)} frames", flush=True)
print(
    f"Rg_bound={rg[frame_bound].mean():.3f} nm  Rg_unbound={rg[~frame_bound].mean():.3f} nm",
    flush=True,
)

outdir = f"output/rg_{name}_N_PAR_{N_PAR}"
os.makedirs(outdir, exist_ok=True)
outfile = f"{outdir}/rg_T_{T}_idx_protein_{idx_protein}.pkl"
with open(outfile, "wb") as f:
    pickle.dump({"bound": rg[frame_bound], "unbound": rg[~frame_bound]}, f)

print(f"Saved to {outfile}", flush=True)
