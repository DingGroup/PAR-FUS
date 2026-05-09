#!/cluster/tufts/dinglab/shared_apps/miniconda3/envs/xd/bin/python
#SBATCH --job-name=wt_equilibration
#SBATCH --time=1-00:00:00
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH --output=./slurm_output/wt_equilibration_%A.out

import pandas as pd
import tomllib
import sys
sys.path.append("/cluster/home/xding07/dinglab/xding07/projects/PAR_FUS_PNAS_FF/LLPS/script/")
from utils import make_topology
sys.path.append('./script')
from functions import make_system, make_init_position
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pickle
import os
from dltoolbox import make_psf_from_topology
import time
import argparse
from sys import exit

parser = argparse.ArgumentParser()
parser.add_argument("--N_protein", type=int, default=100)
parser.add_argument("--N_PAR", type=int, default=0)

args = parser.parse_args()
N_protein = args.N_protein
N_PAR = args.N_PAR

output_dir = f"./output/N_protein_{N_protein}_N_PAR_{N_PAR}/"
os.makedirs(f"{output_dir}", exist_ok=True)

with open("/cluster/home/xding07/dinglab/xding07/projects/PAR_FUS_PNAS_FF/data/seq.toml", "rb") as file_handle:
    seq = tomllib.load(file_handle)

protein_seq = seq["Ymut"]
protein_length = len(protein_seq)
PAR_length = 16

params = pd.read_csv(
    "/cluster/home/xding07/dinglab/xding07/projects/PAR_FUS_PNAS_FF/data/params_hps_M1.csv",
    header=0,
    index_col=0,
)

kappa = 1.47

system = make_system(protein_seq, N_protein, PAR_length, N_PAR, params, kappa)


system.setDefaultPeriodicBoxVectors(
    mm.Vec3(25, 0, 0),
    mm.Vec3(0, 25, 0),
    mm.Vec3(0, 0, 3500),
)

## serialize the sytem
with open(f"{output_dir}/system.xml", "w") as file_handle:
    file_handle.write(mm.XmlSerializer.serialize(system))

topology = make_topology(protein_seq, N_protein, PAR_length, N_PAR)
topology.setPeriodicBoxVectors(system.getDefaultPeriodicBoxVectors())

with open(f"{output_dir}/topology.pkl", "wb") as file_handle:
    pickle.dump(topology, file_handle)

make_psf_from_topology(topology, f"{output_dir}/topology.psf")

init_pos = make_init_position(N_protein, PAR_length, N_PAR, 3, 3)


## save init_pos to xyz file
with open(f"{output_dir}/init_pos.xyz", "w") as file_handle:
    file_handle.write(f"{init_pos.shape[0]}\n")
    file_handle.write("Wildtype\n")
    for i in range(init_pos.shape[0]):
        file_handle.write(f"CA{i} {init_pos[i, 0]} {init_pos[i, 1]} {init_pos[i, 2]}\n")

integrator = mm.LangevinMiddleIntegrator(
    250 * unit.kelvin, 1 / unit.picosecond, 0.010 * unit.picoseconds
)
platform = mm.Platform.getPlatformByName("CUDA")
simulation = app.Simulation(topology, system, integrator, platform)
simulation.context.setPositions(init_pos)

os.makedirs(f"{output_dir}/traj/", exist_ok=True)
simulation.reporters.append(app.DCDReporter(f"{output_dir}/traj/llps_equilibration_NVT.dcd", 10_000))

print("Production...")
start_time = time.time()
simulation.step(10_000_000)
print(f"--- {time.time() - start_time} seconds ---")

pos = simulation.context.getState(getPositions=True).getPositions()

barstat = mm.MonteCarloAnisotropicBarostat(
    (1, 1, 1) * unit.atmosphere,
    250 * unit.kelvin,
    False, False, True,
    100,    
)    
system.addForce(barstat)
integrator = mm.LangevinMiddleIntegrator(
    250 * unit.kelvin, 1 / unit.picosecond, 0.010 * unit.picoseconds
)
platform = mm.Platform.getPlatformByName("CUDA")
simulation = app.Simulation(topology, system, integrator, platform)
simulation.context.setPositions(pos)

simulation.reporters.append(app.DCDReporter(f"{output_dir}/traj/llps_equilibration_NPT.dcd", 10_000))
print("Production...")
start_time = time.time()
simulation.step(30_000_000)
print(f"--- {time.time() - start_time} seconds ---")