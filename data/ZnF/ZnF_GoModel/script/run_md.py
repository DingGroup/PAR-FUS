import openmm as mm
import openmm.unit as unit
import openmm.app as app
import numpy as np
from dltoolbox.aa_code import aa_code_123
from dltoolbox import make_psf_from_topology
import tomllib
import time

with open('/home/xqding/projects/PAR_FUS/Kd/data/seq.toml', 'rb') as file_handle:
    seq = tomllib.load(file_handle)
seq = seq['ZnF']

with open('./output/GO_system.xml', 'r') as f:
    system = mm.XmlSerializer.deserialize(f.read())

def make_topology(protein_seq):
    topology = app.Topology()
    chain = topology.addChain()
    for aa in protein_seq:
        if len(aa) == 1:
            aa = aa_code_123[aa]
        residue = topology.addResidue(aa, chain)
        topology.addAtom("CA", app.element.carbon, residue)

    atoms = list(topology.atoms())
    for i in range(len(protein_seq) - 1):
        topology.addBond(atoms[i], atoms[i + 1])
    return topology

top = make_topology(seq)
make_psf_from_topology(top, './output/GO.psf')

# Create a simulation
integrator = mm.LangevinMiddleIntegrator(293*unit.kelvin, 1.0/unit.picoseconds, 10.0*unit.femtoseconds)
platform = mm.Platform.getPlatformByName('CUDA')
simulation = app.Simulation(top, system, integrator, platform)

pdb = app.PDBFile('./params/GO_ZnF.pdb')
simulation.context.setPositions(pdb.positions)

print("Minimizing energy")
simulation.minimizeEnergy()

print("Equilibrating")
simulation.step(100_000)

print("Running Production")
simulation.reporters.append(app.DCDReporter('./output/GO.dcd', 1000))
start_time = time.time()
simulation.step(1000_000)
print(f"Time elapsed: {time.time() - start_time:.2f} s")