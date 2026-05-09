import pandas as pd
import openmm as mm
import openmm.unit as unit
import openmm.app as app
import numpy as np
from dltoolbox.aa_code import aa_code_123, aa_code_321, aa_mass
from collections import defaultdict
from sys import exit


def make_system(protein_seq_1, protein_seq_2, params, kappa):
    system = mm.System()

    ## add particles
    for aa in protein_seq_1 + protein_seq_2:
        if len(aa) == 1:
            aa = aa_code_123[aa]
        system.addParticle(params.loc[aa, "mass"])

    ## add harmonic bonds
    bond_force = mm.HarmonicBondForce()
    for i in range(len(protein_seq_1) - 1):
        bond_force.addBond(i, i + 1, 0.38, 8033)
    for i in range(len(protein_seq_1), len(protein_seq_1) + len(protein_seq_2) - 1):
        bond_force.addBond(i, i + 1, 0.38, 8033)
    bond_force.setForceGroup(1)
    system.addForce(bond_force)

    ## add electrostatics
    elec = mm.CustomNonbondedForce("138.935456 * q1 * q2 * exp(-kappa*r) / (D * r)")
    elec.addGlobalParameter("D", 80.0)
    elec.addGlobalParameter("kappa", kappa)
    elec.addPerParticleParameter("q")
    for aa in protein_seq_1 + protein_seq_2:
        if len(aa) == 1:
            aa = aa_code_123[aa]
        elec.addParticle([params.loc[aa, "charge"]])

    elec.setNonbondedMethod(mm.CustomNonbondedForce.CutoffNonPeriodic)
    elec.setCutoffDistance(4.0 * unit.nanometer)

    bonds = [[i, i + 1] for i in range(len(protein_seq_1) - 1)] + [
        [i, i + 1]
        for i in range(len(protein_seq_1), len(protein_seq_1) + len(protein_seq_2) - 1)
    ]

    elec.createExclusionsFromBonds(bonds, 1)
    elec.setForceGroup(2)
    system.addForce(elec)

    ## add nonbonded interactions
    hps_formula = [
        "step(r_cut - r) * (u_lj + epsilon*(1 - lambda)) + step(r - r_cut)*lambda*u_lj",
        "r_cut = 2^(1./6)*sigma",
        "u_lj = 4*epsilon*((sigma/r)^12 - (sigma/r)^6)",
        "sigma = 0.5*(sigma1 + sigma2)",
        "lambda = 0.5*(lambda1 + lambda2)",
        "epsilon = 0.8368",
    ]
    hps = mm.CustomNonbondedForce(";".join(hps_formula))
    hps.addPerParticleParameter("sigma")
    hps.addPerParticleParameter("lambda")

    for aa in protein_seq_1 + protein_seq_2:
        if len(aa) == 1:
            aa = aa_code_123[aa]
        hps.addParticle([params.loc[aa, "sigma"], params.loc[aa, "lambda"]])

    hps.setNonbondedMethod(mm.NonbondedForce.CutoffNonPeriodic)
    hps.setCutoffDistance(4.0 * unit.nanometer)
    hps.createExclusionsFromBonds(bonds, 1)
    hps.setForceGroup(3)
    system.addForce(hps)

    system.addForce(mm.CMMotionRemover())

    return system


def make_topology(protein_seq_1, protein_seq_2):
    topology = app.Topology()
    chain = topology.addChain()
    for aa in protein_seq_1:
        if len(aa) == 1:
            aa = aa_code_123[aa]
        residue = topology.addResidue(aa, chain)
        topology.addAtom("CA", app.element.carbon, residue)

    chain = topology.addChain()
    for aa in protein_seq_2:
        if len(aa) == 1:
            aa = aa_code_123[aa]
        residue = topology.addResidue(aa, chain)
        topology.addAtom("CA", app.element.carbon, residue)

    atoms = list(topology.atoms())
    for i in range(len(protein_seq_1) - 1):
        topology.addBond(atoms[i], atoms[i + 1])

    for i in range(len(protein_seq_1), len(protein_seq_1) + len(protein_seq_2) - 1):
        topology.addBond(atoms[i], atoms[i + 1])

    return topology


def make_initial_position(protein_seq_1, protein_seq_2, d):
    n, m = len(protein_seq_1), len(protein_seq_2)
    position = np.zeros((n + m, 3))
    for i in range(n):
        position[i] = [i * 0.38, 0, 0]

    start = (n - 1) / 2 * 0.38 - (m - 1) * 0.38 / 2
    for i in range(m):
        position[i + n] = [start + i * 1.16, d, 0]

    return position