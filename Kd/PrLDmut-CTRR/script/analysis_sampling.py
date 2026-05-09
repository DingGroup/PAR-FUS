import openmm as mm
import openmm.app as app
import openmm.unit as unit
import numpy as np
import mdtraj
import argparse
import tomllib
import pandas as pd
from sys import exit
from dltoolbox.aa_code import *
import matplotlib.pyplot as plt
import os
from FastMBAR import *
import pickle

seg1_name = 'PrLDmut'
seg2_name = 'CTRR'

params = pd.read_csv(
    "../../data/params_hps_M1.csv",
    header=0,
    index_col=0,
)

with open("../../data/seq.toml", "rb") as file_handle:
    seq = tomllib.load(file_handle)

seq1 = seq[seg1_name]
seq2 = seq[seg2_name]


mass = [params.loc[aa_code_123[a], "mass"] for a in seq1 + seq2]
mass = np.array(mass)

top = mdtraj.load_psf(f"./output/top/{seg1_name}_{seg2_name}.psf")
d0_list = np.linspace(0, 20, 61)
k = 50

## load the trajectory
dist = {}
for d0 in d0_list:
    traj = mdtraj.load_dcd(
        f"./output/traj/{seg1_name}_{seg2_name}_k_{k:.2f}_d0_{d0:.2f}.dcd", top=top, stride=1
    )

    protein_1_idx = range(len(seq1))
    protein_2_idx = range(len(seq1), len(seq1) + len(seq2))

    protein_1_center = np.sum(
        traj.xyz[:, protein_1_idx, :] * mass[protein_1_idx][None, :, None], 1
    ) / np.sum(mass[protein_1_idx])

    protein_2_center = np.sum(
        traj.xyz[:, protein_2_idx, :] * mass[protein_2_idx][None, :, None], 1
    ) / np.sum(mass[protein_2_idx])

    d = np.linalg.norm(protein_1_center - protein_2_center, axis=1)

    dist[d0] = d
    
    print(f"Done with d0 = {d0:.2f}")

## plot the distance
fig = plt.figure(figsize = (6.4*4, 4.8))
plt.clf()
for d0 in d0_list:
    plt.hist(dist[d0], bins = 20, density=True, alpha=0.5, label=f"d0 = {d0:.2f}")
os.makedirs("./output/fig", exist_ok=True)
plt.savefig(f"./output/fig/hist_{seg1_name}_{seg2_name}_k_{k:.2f}.png")


d0_list = np.array(d0_list)

d = np.concatenate([dist[d0] for d0 in d0_list])
num_frame = np.array([len(dist[d0]) for d0 in d0_list])

kbT = unit.MOLAR_GAS_CONSTANT_R * 293 * unit.kelvin
kbT = kbT.value_in_unit(unit.kilojoule_per_mole)

u = 0.5*k*(d[None,:] - d0_list[:,None])**2/kbT
fastmbar = FastMBAR(u, num_frame, verbose = True, cuda = True)

d0_list = np.linspace(0, 20, 41)
up = np.ones((len(d0_list)-1, len(d))) * np.inf
for i in range(len(d0_list)-1):
    up[i, (d0_list[i] < d) & (d < d0_list[i+1])] = 0

res = fastmbar.calculate_free_energies_of_perturbed_states(up)
F = res['F']

center = 0.5*(d0_list[1:] + d0_list[:-1])
F = F + 2*np.log(center)

fig = plt.figure(figsize = (6.4, 4.8))
plt.clf()
plt.plot(0.5*(d0_list[1:] + d0_list[:-1]), F, 'o-')
plt.xlabel("distance (nm)")
plt.ylabel("free energy (kT)")
plt.tight_layout()
plt.savefig(f"./output/fig/PMF_{seg1_name}_{seg2_name}_k_{k:.2f}.png")

with open(f"./output/fig/PMF_{seg1_name}_{seg2_name}_k_{k:.2f}.pickle", "wb") as file_handle:
    pickle.dump({"d": 0.5*(d0_list[1:] + d0_list[:-1]), "F": F}, file_handle)

d_cutoff = 13
up = np.ones((2, len(d))) * np.inf
up[0, d < d_cutoff] = 0
up[1, (d >= d_cutoff) & (d < 20)] = 0
res = fastmbar.calculate_free_energies_of_perturbed_states(up)
F_bound = res['F'][0]
F_unbound = res['F'][1]

volume_standard = (10**8)**3/6.02214076e23
volume_unbound = 4/3*np.pi*(20**3 - d_cutoff**3)
F_unbound = F_unbound + np.log(volume_unbound/volume_standard)

DeltaF = F_bound - F_unbound

print(f"DeltaF = {DeltaF:.2f} kT")


