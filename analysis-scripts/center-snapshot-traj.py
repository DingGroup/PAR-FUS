#!/cluster/tufts/dinglab/shared_apps/miniconda3/envs/xd/bin/python
# fmt: off
#SBATCH --job-name=center_snap
#SBATCH --time=02:00:00
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --output=./slurm_output/center_snap_%A.out
#SBATCH --open-mode=truncate
# fmt: on
"""
Re-center the FUS+PAR slab snapshot trajectory so the condensate sits at the
middle of the box (z=0), suitable for rendering a figure in VMD.

Replicates the centering scheme from
Kun_FUS_PAR/4_analyse/2_Tc/1_step_center_traj.py: for every frame, cluster the
protein chains by center-of-mass distance (under PBC), take the largest cluster
as the condensate, and shift all atoms so that cluster's COM is at z=0.
Operates on the already-strided snapshot DCD; output is a new DCD.
"""

import tomllib

import mdtraj
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch

aa_code_123 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP",
    "C": "CYS", "Q": "GLN", "E": "GLU", "G": "GLY",
    "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS",
    "M": "MET", "F": "PHE", "P": "PRO", "S": "SER",
    "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}

# ---------------------------------------------------------------- configuration
NAME, N_PROTEIN, N_PAR = "WT", 100, 10
SNAP_DIR = "output/traj_for_snapshot"
IN_DCD = f"{SNAP_DIR}/llps_production_T_380.00_idx_0_stride_100.dcd"
PSF = f"{SNAP_DIR}/topology_PAR.psf"
OUT_DCD = f"{SNAP_DIR}/llps_production_T_380.00_idx_0_stride_100_centered.dcd"

GO_MODEL = "/cluster/tufts/dinglab/kyue02/Kun_FUS_PAR/0_Go_model"

# ----------------------------------------------------------- protein masses
with open(f"{GO_MODEL}/seq.toml", "rb") as f:
    seq = tomllib.load(f)
protein_seq = seq["FUS"] if NAME == "WT" else seq[NAME]
L_protein = len(protein_seq)
params = pd.read_csv(f"{GO_MODEL}/params_hps_M1.csv", header=0, index_col=0)
masses = np.array([params.loc[aa_code_123[aa], "mass"] for aa in protein_seq])

# ------------------------------------------------------------------ load traj
top = mdtraj.load_psf(PSF)
traj = mdtraj.load_dcd(IN_DCD, top)
print(f"Loaded {traj.n_frames} frames, {traj.n_atoms} atoms", flush=True)

# per-protein center of mass: shape (n_frame, n_protein, 3)
center_of_mass = []
for i in range(N_PROTEIN):
    xyz = traj.xyz[:, L_protein * i : L_protein * (i + 1), :]
    c = np.sum(xyz * masses[None, :, None], 1) / masses.sum()
    center_of_mass.append(c)
center_of_mass = np.stack(center_of_mass, axis=1)

for idx_frame in range(traj.n_frames):
    box_length = traj.unitcell_lengths[idx_frame]

    # pairwise protein-protein COM distances under the minimum-image convention
    d = center_of_mass[idx_frame, :, None, :] - center_of_mass[idx_frame, None, :, :]
    d = d - np.round(d / box_length) * box_length
    d = np.sqrt(np.sum(d**2, axis=2))
    d = d[np.triu_indices(N_PROTEIN, 1)]

    # single-linkage cluster the proteins; largest cluster = the condensate
    Z = sch.linkage(d, method="single")
    clusters = sch.fcluster(Z, 5, criterion="distance")
    cluster_size = np.bincount(clusters)
    largest_cluster_index = np.argmax(cluster_size)
    largest_cluster_chain_idx = np.where(clusters == largest_cluster_index)[0]

    # COM of the condensate (unwrap z onto a single image before averaging)
    cm_list = []
    for i in largest_cluster_chain_idx:
        xyz = traj.xyz[idx_frame, L_protein * i : L_protein * (i + 1), :]
        cm = np.sum(xyz * masses[:, None], 0) / masses.sum()
        if cm[2] > box_length[2] / 2:
            cm[2] -= box_length[2]
        cm_list.append(cm)
    cm = np.stack(cm_list, axis=0).mean(0)

    # shift condensate COM to z=0 and wrap z back into the box
    xyz = traj.xyz[idx_frame, :, :]
    xyz = xyz - cm[None, :]
    z = xyz[:, 2]
    z[z >= box_length[2] / 2] -= box_length[2]
    xyz[:, 2] = z
    traj.xyz[idx_frame, :, :] = xyz

    if idx_frame % 50 == 0:
        print(f"centered frame {idx_frame}/{traj.n_frames}", flush=True)

# The per-frame z-wrap above splits any chain straddling the box boundary.
# Reassemble each chain using the bond graph so no molecule is broken.
print("making molecules whole...", flush=True)
traj.make_molecules_whole(inplace=True)

traj.save_dcd(OUT_DCD)
print(f"Saved centered trajectory -> {OUT_DCD}", flush=True)
