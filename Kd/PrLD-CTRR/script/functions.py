import pandas as pd
import openmm as mm
import openmm.unit as unit
import openmm.app as app
import numpy as np
from dltoolbox.aa_code import aa_code_123, aa_code_321, aa_mass
from collections import defaultdict
from sys import exit
import mdtraj
import pickle
from scipy.spatial.transform import Rotation as R


def make_system(seq1, seq2, params, kappa):
    system = mm.System()
    for aa in seq1 + seq2:
        if len(aa) == 1:
            aa = aa_code_123[aa]
        system.addParticle(params.loc[aa, "mass"])

    ZnF_start_idx = len(seq1) + 51  ## inclusive
    ZnF_end_idx = ZnF_start_idx + 31  ## exclusive

    ZnF_particle_idx = list(range(ZnF_start_idx, ZnF_end_idx))

    ## add harmonic bonds
    bond_force = mm.HarmonicBondForce()
    for i in range(len(seq1) - 1):
        bond_force.addBond(i, i + 1, 0.38, 8033)
    for i in range(len(seq1), len(seq1) + len(seq2) - 1):
        if not (i in ZnF_particle_idx and i + 1 in ZnF_particle_idx):
            bond_force.addBond(i, i + 1, 0.38, 8033)
    bond_force.setForceGroup(1)
    system.addForce(bond_force)

    ## add electrostatics
    elec = mm.CustomNonbondedForce("138.935456 * q1 * q2 * exp(-kappa*r) / (D * r)")
    elec.addGlobalParameter("D", 80.0)
    elec.addGlobalParameter("kappa", kappa)
    elec.addPerParticleParameter("q")
    for aa in seq1 + seq2:
        if len(aa) == 1:
            aa = aa_code_123[aa]
        elec.addParticle([params.loc[aa, "charge"]])

    elec.setNonbondedMethod(mm.CustomNonbondedForce.CutoffNonPeriodic)
    elec.setCutoffDistance(4.0 * unit.nanometer)

    bonds = [[i, i + 1] for i in range(len(seq1) - 1)] + [
        [i, i + 1] for i in range(len(seq1), len(seq1) + len(seq2) - 1)
    ]

    elec.createExclusionsFromBonds(bonds, 1)
    for i in ZnF_particle_idx:
        for j in ZnF_particle_idx:
            if j > i + 1:
                elec.addExclusion(i, j)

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

    for aa in seq1 + seq2:
        if len(aa) == 1:
            aa = aa_code_123[aa]
        hps.addParticle([params.loc[aa, "sigma"], params.loc[aa, "lambda"]])

    hps.setNonbondedMethod(mm.NonbondedForce.CutoffNonPeriodic)
    hps.setCutoffDistance(4.0 * unit.nanometer)
    hps.createExclusionsFromBonds(bonds, 1)
    hps.setForceGroup(3)

    for i in ZnF_particle_idx:
        for j in ZnF_particle_idx:
            if j > i + 1:
                hps.addExclusion(i, j)

    system.addForce(hps)

    ## add Go potential
    with open(
        "/cluster/home/xding07/dinglab/xding07/projects/PAR_FUS_PNAS_FF/data/ZnF/ZnF_GoModel/output/GO_params.pkl",
        "rb",
    ) as file_handle:
        ZnF_go_params = pickle.load(file_handle)

    scale_factor = 500 / 350
    go_bond_force = mm.HarmonicBondForce()

    for i in range(len(ZnF_particle_idx) - 1):
        k, req = ZnF_go_params["bonds"][(i, i + 1)]
        go_bond_force.addBond(
            ZnF_particle_idx[i], ZnF_particle_idx[i + 1], req, k * scale_factor
        )

    system.addForce(go_bond_force)

    go_angle_force = mm.HarmonicAngleForce()
    for i in range(len(ZnF_particle_idx) - 2):
        k, theteq = ZnF_go_params["angles"][(i, i + 1, i + 2)]
        go_angle_force.addAngle(
            ZnF_particle_idx[i],
            ZnF_particle_idx[i + 1],
            ZnF_particle_idx[i + 2],
            theteq,
            k * scale_factor,
        )
    system.addForce(go_angle_force)

    go_torsion_force = mm.PeriodicTorsionForce()

    for i in range(len(ZnF_particle_idx) - 3):
        for k, per, phase in ZnF_go_params["torsions"][(i, i + 1, i + 2, i + 3)]:
            go_torsion_force.addTorsion(
                ZnF_particle_idx[i],
                ZnF_particle_idx[i + 1],
                ZnF_particle_idx[i + 2],
                ZnF_particle_idx[i + 3],
                per,
                phase,
                k * scale_factor,
            )
    system.addForce(go_torsion_force)

    nbnative = mm.CustomBondForce(
        "eps_native*(13*(sigma/r)^12 - 18*(sigma/r)^10 + 4*(sigma/r)^6)"
    )
    nbnative.addPerBondParameter("eps_native")
    nbnative.addPerBondParameter("sigma")

    for (i, j), (eps, sigma) in ZnF_go_params["nbnative"].items():
        ii = ZnF_particle_idx[i]
        jj = ZnF_particle_idx[j]
        nbnative.addBond(ii, jj, [eps * scale_factor, sigma])
    system.addForce(nbnative)

    nbrep = mm.CustomBondForce("eps*(sigma/r)^12;")
    nbrep.addPerBondParameter("eps")
    nbrep.addPerBondParameter("sigma")

    for i in range(len(ZnF_particle_idx) - 1):
        for j in range(i + 3, len(ZnF_particle_idx)):
            ii = ZnF_particle_idx[i]
            jj = ZnF_particle_idx[j]
            nbrep.addBond(
                ii,
                jj,
                [
                    ZnF_go_params["nbrep"][i][0] * scale_factor,
                    0.5 * (ZnF_go_params["nbrep"][i][1] + ZnF_go_params["nbrep"][j][1]),
                ],
            )
    system.addForce(nbrep)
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


def get_rotation_matrix(a, b):
    # Normalize the vectors
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)

    # Calculate the cross product (axis of rotation)
    v = np.cross(a, b)
    v = v / np.linalg.norm(v)

    # Calculate the dot product (cosine of the angle)
    c = np.dot(a, b)

    # Calculate the rotation vector
    rotation_vector = v * np.arccos(c)

    # Create a rotation object
    rotation = R.from_rotvec(rotation_vector)

    return rotation


def make_protein_monomer_position():
    RRM_pdb = mdtraj.load_pdb(
        "/cluster/home/xding07/dinglab/xding07/projects/PAR_FUS_PNAS_FF/data/RRM/RRM_GoModel/params/GO_RRM.pdb"
    )

    ZnF_pdb = mdtraj.load_pdb(
        "/cluster/home/xding07/dinglab/xding07/projects/PAR_FUS_PNAS_FF/data/ZnF/ZnF_GoModel/params/GO_ZnF.pdb"
    )

    ## align the RRM so that the RRM is pointing to the z direction
    v = RRM_pdb.xyz[0, -1] - RRM_pdb.xyz[0, 0]
    v = v / np.linalg.norm(v)

    target_v = np.array([0, 0, 1.0])
    rotation = get_rotation_matrix(v, target_v)
    RRM_xyz = rotation.apply(RRM_pdb.xyz[0])
    RRM_xyz = RRM_xyz - RRM_xyz[0]

    ## align the ZnF so that the ZnF is pointing to the z direction
    v = ZnF_pdb.xyz[0, -1] - ZnF_pdb.xyz[0, 0]
    v = v / np.linalg.norm(v)

    target_v = np.array([0, 0, 1.0])
    rotation = get_rotation_matrix(v, target_v)
    ZnF_xyz = rotation.apply(ZnF_pdb.xyz[0])
    ZnF_xyz = ZnF_xyz - ZnF_xyz[0]

    ## make xyz
    xyz_list = []
    xyz = np.zeros((284, 3))
    xyz[:, -1] = np.arange(0, 284, 1) * 0.38
    xyz_list.append(xyz)

    RRM_xyz = RRM_xyz + xyz[-1] + np.array([0, 0, 0.38])
    xyz_list.append(RRM_xyz)

    xyz = np.zeros((422 - 368 - 1, 3))
    xyz[:, -1] = np.arange(1, xyz.shape[0] + 1, 1) * 0.38
    xyz = xyz + RRM_xyz[-1]
    xyz_list.append(xyz)

    ZnF_xyz = ZnF_xyz + xyz[-1] + np.array([0, 0, 0.38])
    xyz_list.append(ZnF_xyz)

    xyz = np.zeros((526 - 452, 3))
    xyz[:, -1] = np.arange(1, xyz.shape[0] + 1, 1) * 0.38
    xyz = xyz + ZnF_xyz[-1]
    xyz_list.append(xyz)

    xyz = np.concatenate(xyz_list, axis=0)

    return xyz


def make_initial_position(protein_seq_1, protein_seq_2, d):
    position = make_protein_monomer_position()

    pos1 = position[: len(protein_seq_1)]
    pos2 = position[-len(protein_seq_2) :]

    pos1 = pos1 - np.mean(pos1, axis=0)
    pos2 = pos2 - np.mean(pos2, axis=0)

    pos2[:, 0] = pos2[:, 0] + d

    pos = np.concatenate([pos1, pos2], axis=0)

    # n, m = len(protein_seq_1), len(protein_seq_2)
    # position = np.zeros((n + m, 3))
    # for i in range(n):
    #     position[i] = [i * 0.38, 0, 0]

    # start = (n - 1) / 2 * 0.38 - (m - 1) * 0.38 / 2
    # for i in range(m):
    #     position[i + n] = [start + i * 1.16, d, 0]

    return pos
