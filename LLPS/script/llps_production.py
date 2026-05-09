#!/cluster/tufts/dinglab/shared_apps/miniconda3/envs/xd/bin/python
#SBATCH --job-name=prod
#SBATCH --time=7-00:00:00
#SBATCH --partition=dinglab
#SBATCH --array=2
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --mem=20G
##SBATCH --gres=gpu:a100:1
#SBATCH --gres=gpu:rtx_a5000:1
#SBATCH --output=./slurm_output/prod_%A_%a.out

import openmm as mm
import openmm.app as app
import openmm.unit as unit
import numpy as np
import mdtraj
import pandas as pd
import os
import time
import pickle
import sys
import argparse
from sys import exit

parser = argparse.ArgumentParser()
parser.add_argument("--name", type=str, default="WT")
parser.add_argument("--N_protein", type=int, default=100)
parser.add_argument("--N_PAR", type=int, default=10)
parser.add_argument("--idx", type=int, default=0)

args = parser.parse_args()
name = args.name
N_protein = args.N_protein
N_PAR = args.N_PAR

print(f'Name: {name}, N_protein: {N_protein}, N_PAR: {N_PAR}', flush=True)

output_dir = f"./{name}/output/N_protein_{N_protein}_N_PAR_{N_PAR}/"

idx = args.idx

## deserialize the system
with open(f"{output_dir}/system.xml", "r") as file_handle:
    system = mm.XmlSerializer.deserialize(file_handle.read())

## load topology
with open(f"{output_dir}/topology.pkl", "rb") as file_handle:
    topology = pickle.load(file_handle)    


Ts = np.linspace(380, 470, 10)

idx_task = int(os.environ["SLURM_ARRAY_TASK_ID"])

T = Ts[idx_task]

integrator = mm.LangevinMiddleIntegrator(
    T * unit.kelvin, 0.01 / unit.picosecond, 0.010 * unit.picoseconds
)

platform = mm.Platform.getPlatformByName("CUDA")
simulation = app.Simulation(topology, system, integrator, platform)



if idx == 0:
    traj = mdtraj.load_dcd(f"{output_dir}/traj/llps_equilibration_NPT.dcd", mdtraj.Topology.from_openmm(topology))
    xyz = traj.xyz[-1]
    xvec, yvec, _ = traj.unitcell_vectors[-1]
    zvec = mm.Vec3(0, 0, 200)
    simulation.context.setPositions(xyz)
    simulation.context.setPeriodicBoxVectors(xvec, yvec, zvec)
    simulation.integrator.setTemperature(T)

else:
    simulation.loadState(f"{output_dir}/traj/llps_production_T_{T:.2f}_idx_{idx-1}.xml")

simulation.reporters.append(
    app.DCDReporter(
        f"{output_dir}/traj/llps_production_T_{T:.2f}_idx_{idx}.dcd", 10_000
    )
)

print("Production...")
start_time = time.time()
simulation.step(5_000_000_00)

simulation.saveState(f"{output_dir}/traj/llps_production_T_{T:.2f}_idx_{idx}.xml")

print(f"--- {time.time() - start_time} seconds ---")
