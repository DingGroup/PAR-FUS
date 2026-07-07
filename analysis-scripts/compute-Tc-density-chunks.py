#!/cluster/tufts/dinglab/shared_apps/miniconda3/envs/xd/bin/python
# fmt: off
#SBATCH --job-name=Tc_chunks
#SBATCH --time=02:00:00
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --output=./slurm_output/Tc_chunks_%A.out
#SBATCH --open-mode=truncate
# fmt: on
"""
Recompute the FUS LLPS coexistence densities (rho_low / rho_high) with an
uncertainty estimate, by splitting each trajectory into N_CHUNKS contiguous
chunks and taking the mean and std across chunks.

The density definitions (slab geometry, mass weighting) reproduce
Kun_FUS_PAR/4_analyse/2_Tc/2_step_calculate_density.py exactly, so the chunk
means are directly comparable to the original Tc_60 data.
Read-only inputs from the Kun_FUS_PAR folder; all output goes to ./output.
"""

import os
import pickle

import mdtraj
import numpy as np
import pandas as pd
import tomllib

aa_code_123 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP",
    "C": "CYS", "Q": "GLN", "E": "GLU", "G": "GLY",
    "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS",
    "M": "MET", "F": "PHE", "P": "PRO", "S": "SER",
    "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}

# ---------------------------------------------------------------- configuration
N_CHUNKS = 5
N_PROTEIN = 100
PAR_LENGTH = 16
NAME = "WT"

KUN = "/cluster/home/xding07/dinglab/kyue02/Kun_FUS_PAR/4_analyse/2_Tc"
GO_MODEL = "/cluster/tufts/dinglab/kyue02/Kun_FUS_PAR/0_Go_model"

# (N_PAR, [temperatures]) -- same temperature sets used by the original Tc_60 plot
SYSTEMS = {
    0: [330, 340, 350, 360, 370, 380, 390],
    10: [330, 340, 350, 360, 370, 380, 390, 400, 410],
}

# --------------------------------------------------------------------- masses
with open(f"{GO_MODEL}/seq.toml", "rb") as f:
    seq = tomllib.load(f)
params = pd.read_csv(f"{GO_MODEL}/params_hps_M1.csv", header=0, index_col=0)
protein_seq = seq["FUS"] if NAME == "WT" else seq[NAME]


def build_masses(n_par):
    m = np.array([params.loc[aa_code_123[aa], "mass"] for aa in protein_seq])
    m = np.tile(m, N_PROTEIN)
    m = np.concatenate([m, np.ones(n_par * PAR_LENGTH) * params.loc["PAR", "mass"]])
    return m


def slab_density(xyz, masses, z_left, z_right, x_length, y_length):
    """Mean mass density (mg/ml) inside the slab z in (z_left, z_right]."""
    flag = (xyz[:, :, 2] > z_left) & (xyz[:, :, 2] <= z_right)
    m = np.mean(np.sum(flag * masses, -1))
    v = x_length * y_length * (z_right - z_left) * 1e-21  # ml
    return m * 1.66054e-24 * 1e3 / v  # mg/ml


def dilute_density(xyz, masses, z_left, z_right, x_length, y_length, z_length):
    """Mean mass density (mg/ml) outside the slab (|z| beyond the dense region)."""
    flag = (xyz[:, :, 2] < z_left) | (xyz[:, :, 2] > z_right)
    m = np.mean(np.sum(flag * masses, -1))
    v = x_length * y_length * (z_length - (z_right - z_left)) * 1e-21  # ml
    return m * 1.66054e-24 * 1e3 / v  # mg/ml


for n_par, temperatures in SYSTEMS.items():
    masses = build_masses(n_par)
    top_file = "topology_PAR.psf" if n_par != 0 else "topology_WT.psf"
    top = mdtraj.load_psf(f"{KUN}/{top_file}")

    outdir = f"output/Tc_density_chunks_N_PAR_{n_par}"
    os.makedirs(outdir, exist_ok=True)

    for T in temperatures:
        dcd = (
            f"llps_prod_{NAME}_N_protein_{N_PROTEIN}_N_PAR_{n_par}"
            f"_T_{T:.2f}_second_half.dcd"
        )
        traj = mdtraj.load_dcd(f"{KUN}/1_center_traj/{dcd}", top)
        x_length, y_length, z_length = traj.unitcell_lengths[0]

        # split frames into N_CHUNKS contiguous chunks
        bounds = np.linspace(0, traj.n_frames, N_CHUNKS + 1).astype(int)

        rho_low_chunks, rho_high_chunks = [], []
        for c in range(N_CHUNKS):
            xyz = traj.xyz[bounds[c] : bounds[c + 1]]
            rho_high_chunks.append(
                slab_density(xyz, masses, -5, 5, x_length, y_length)
            )
            rho_low_chunks.append(
                dilute_density(xyz, masses, -50, 50, x_length, y_length, z_length)
            )

        rho_low_chunks = np.array(rho_low_chunks)
        rho_high_chunks = np.array(rho_high_chunks)

        record = {
            "T": T,
            "n_chunks": N_CHUNKS,
            "rho_low_chunks": rho_low_chunks,
            "rho_high_chunks": rho_high_chunks,
            "rho_low": rho_low_chunks.mean(),
            "rho_high": rho_high_chunks.mean(),
            "rho_low_std": rho_low_chunks.std(ddof=1),
            "rho_high_std": rho_high_chunks.std(ddof=1),
        }
        outfile = f"{outdir}/density_T_{T:.2f}.pkl"
        with open(outfile, "wb") as f:
            pickle.dump(record, f)

        print(
            f"N_PAR={n_par:2d} T={T:5.1f}  "
            f"rho_low={record['rho_low']:7.2f}+/-{record['rho_low_std']:5.2f}  "
            f"rho_high={record['rho_high']:7.2f}+/-{record['rho_high_std']:5.2f}  "
            f"-> {outfile}",
            flush=True,
        )
