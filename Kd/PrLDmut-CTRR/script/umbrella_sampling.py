#!/cluster/tufts/dinglab/shared_apps/miniconda3/envs/xd/bin/python

#SBATCH --job-name=PrLDmut
#SBATCH --time=3-00:00:00
#SBATCH --partition=dinglab
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:rtx_a5000:1
#SBATCH --cpus-per-task=2
#SBATCH --array=0-60%31
#SBATCH --output=./slurm_output/PAR_%A_%a.out
#SBATCH --open-mode=truncate

import openmm as mm
import openmm.app as app
import openmm.unit as unit
import numpy as np
import tomllib
import sys
import os
import argparse
from sys import exit
import pandas as pd
import time
from dltoolbox import *
sys.path.append("./script")
from functions import *


seg1_name = 'PrLDmut'
seg2_name = 'CTRR'

kappa = 1.47

params = pd.read_csv(
    "../../data/params_hps_M1.csv",
    header=0,
    index_col=0,
)

with open("../../data/seq.toml", "rb") as file_handle:
    seq = tomllib.load(file_handle)

seq1 = seq[seg1_name]
seq2 = seq[seg2_name]

system = make_system(seq1, seq2, params, kappa)

## add a harmonic potential on the distance between the center of mass of the PrLD and the PAR
d0_list = np.linspace(0.0, 20, 61)
k = 50

task_idx = int(os.environ['SLURM_ARRAY_TASK_ID'])
d0 = d0_list[task_idx]

bias_force = mm.CustomCentroidBondForce(2, "0.5*k*(distance(g1,g2) - d0)^2")
bias_force.addPerBondParameter("k")
bias_force.addPerBondParameter("d0")
bias_force.addGroup([i for i in range(len(seq1))])
bias_force.addGroup([i for i in range(len(seq1), len(seq1) + len(seq2))])
bias_force.addBond([0, 1], [k, d0])
bias_force.setForceGroup(4)
system.addForce(bias_force)

topology = make_topology(seq1, seq2)
os.makedirs("./output/top", exist_ok=True)
make_psf_from_topology(topology, f"./output/top/{seg1_name}_{seg2_name}.psf")


integrator = mm.LangevinMiddleIntegrator(
    293 * unit.kelvin, 1 / unit.picosecond, 0.010 * unit.picoseconds
)

platform = mm.Platform.getPlatformByName("CUDA")
simulation = app.Simulation(topology, system, integrator, platform)

position = make_initial_position(seq1, seq2, max(d0, 5.0))
simulation.context.setPositions(position)

print("Minimizing energy...", flush=True)
simulation.minimizeEnergy()

print("Equilibrating...", flush=True)
simulation.step(10_000_000)

os.makedirs("./output/traj", exist_ok=True)  
simulation.reporters.append(
    mm.app.DCDReporter(f"./output/traj/{seg1_name}_{seg2_name}_k_{k:.2f}_d0_{d0:.2f}.dcd", 10_000, enforcePeriodicBox=False)
)

start_time = time.time()
print("Running production...", flush=True)
simulation.step(500_000_000)

print("Used time: ", time.time() - start_time)