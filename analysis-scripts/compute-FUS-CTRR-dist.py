#!/cluster/tufts/dinglab/shared_apps/miniconda3/envs/xd/bin/python
# fmt: off
#SBATCH --job-name=ctrr_dist
#SBATCH --time=02:00:00
#SBATCH --partition=batch
#SBATCH --array=0-99
#SBATCH --ntasks=1
#SBATCH --mem=16G
#SBATCH --output=./slurm_output/ctrr_dist_%A_%a.out
#SBATCH --open-mode=truncate
# fmt: on

import os, pickle
import mdtraj
import numpy as np

name, N_protein, N_PAR = "WT", 100, 10
T = 380
L_protein = 526
L_PAR = 16

# Domain boundaries (0-indexed within a single protein)
PRLD_END = 370    # residues 0–369
CTRR_START = 370  # residues 370–525

top_path = "/cluster/tufts/dinglab/kyue02/PAR_FUS_PNAS_FF/LLPS/WT/output/N_protein_100_N_PAR_10/topology.psf"
traj_path = f"/cluster/tufts/dinglab/kyue02/Kun_FUS_PAR/2_LLPS_Tc/1_FUS/1_traj/llps_production_T_{T:.2f}_idx_0.dcd"

stride = 5
top = mdtraj.load_psf(top_path)
traj = mdtraj.load_dcd(traj_path, top, stride=stride)
traj = traj[len(traj) // 2 :]
n_frames = len(traj)

idx_protein = int(os.environ["SLURM_ARRAY_TASK_ID"])
print(f"Protein {idx_protein}, {n_frames} frames", flush=True)

offset = idx_protein * L_protein
idx_ctrr = np.arange(offset + CTRR_START, offset + L_protein)  # global atom indices
idx_prld = np.arange(offset, offset + PRLD_END)
idx_PAR = np.arange(N_protein * L_protein, N_protein * L_protein + N_PAR * L_PAR)

# --- CTRR–PAR: minimum distance from any CTRR residue to any PAR bead ---
min_dist_ctrr_par = np.full(n_frames, np.inf)
for res_idx in idx_ctrr:
    pairs = np.zeros((len(idx_PAR), 2), dtype=int)
    pairs[:, 0] = res_idx
    pairs[:, 1] = idx_PAR
    d = mdtraj.compute_distances(traj, pairs).min(axis=1)
    min_dist_ctrr_par = np.minimum(min_dist_ctrr_par, d)
print("CTRR-PAR done", flush=True)

# --- CTRR–PrLD: COM-COM distance (intra-protein; PBC not a concern) ---
pos_ctrr = traj.xyz[:, idx_ctrr, :].mean(axis=1)  # (n_frames, 3) nm
pos_prld = traj.xyz[:, idx_prld, :].mean(axis=1)
dist_ctrr_prld = np.linalg.norm(pos_ctrr - pos_prld, axis=1)
print("CTRR-PrLD done", flush=True)

outdir = f"output/ctrr_dist_{name}_N_PAR_{N_PAR}"
os.makedirs(outdir, exist_ok=True)
outfile = f"{outdir}/ctrr_dist_T_{T}_idx_protein_{idx_protein}.pkl"
with open(outfile, "wb") as f:
    pickle.dump({"dist_ctrr_par": min_dist_ctrr_par, "dist_ctrr_prld": dist_ctrr_prld}, f)

print(f"Saved to {outfile}", flush=True)
