import openmm as mm
import openmm.app as app
import openmm.unit as unit
import numpy as np
from sys import exit
from dltoolbox.aa_code import aa_code_123
import pickle
from scipy.spatial.transform import Rotation as R
import mdtraj


def make_init_position(protein_num, PAR_size, PAR_num, xsize, ysize):
    monomer_pos = make_protein_monomer_position()

    x_stride, y_stride = 8.0, 8.0
    z_stride = monomer_pos[-1, -1] - monomer_pos[0, -1] + 5.0

    pos_list = []
    for idx in range(protein_num):
        idx_z = idx // (xsize * ysize)
        idx_y = idx % (xsize * ysize) // xsize
        idx_x = idx % xsize
        pos = monomer_pos + np.array(
            [idx_x * x_stride, idx_y * y_stride, idx_z * z_stride]
        )
        pos_list.append(pos)

    monomer_pos = np.zeros((PAR_size, 3))
    monomer_pos[:, -1] = np.arange(PAR_size) * 1.16 + (idx_z + 1) * z_stride + 4.0

    z_stride = PAR_size * 1.16 + 4.0

    for idx in range(PAR_num):
        idx_z = idx // (xsize * ysize)
        idx_y = idx % (xsize * ysize) // xsize
        idx_x = idx % xsize
        pos = monomer_pos + np.array(
            [idx_x * x_stride, idx_y * y_stride, idx_z * z_stride]
        )
        pos_list.append(pos)

    pos = np.concatenate(pos_list, axis=0)
    pos[:, -1] += 20
    return pos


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


def make_system(protein_seq, N_protein, PAR_length, N_PAR, params, kappa):
    system = mm.System()
    for _ in range(N_protein):
        for aa in protein_seq:
            if len(aa) == 1:
                aa = aa_code_123[aa]
            system.addParticle(params.loc[aa, "mass"])

    for _ in range(N_PAR):
        for _ in range(PAR_length):
            system.addParticle(params.loc["PAR", "mass"])

    RRM_start_idx = 284  ## inclusive
    RRM_end_idx = 367  ## inclusive

    RRM_particle_idx = []
    idx = 0
    for _ in range(N_protein):
        RRM_particle_idx.append([])
        for k in range(len(protein_seq)):
            if k >= RRM_start_idx and k <= RRM_end_idx:
                RRM_particle_idx[-1].append(idx)
            idx += 1

    ZnF_start_idx = 421  ## inclusive
    ZnF_end_idx = 451  ## inclusive

    ZnF_particle_idx = []
    idx = 0
    for _ in range(N_protein):
        ZnF_particle_idx.append([])
        for k in range(len(protein_seq)):
            if k >= ZnF_start_idx and k <= ZnF_end_idx:
                ZnF_particle_idx[-1].append(idx)
            idx += 1

    ## add harmonic bonds
    bond_force = mm.HarmonicBondForce()
    idx = 0
    bonds = []

    RRM_particle_idx_flat = []
    for l in RRM_particle_idx:
        RRM_particle_idx_flat += l

    ZnF_particle_idx_flat = []
    for l in ZnF_particle_idx:
        ZnF_particle_idx_flat += l

    for _ in range(N_protein):
        for _ in range(len(protein_seq) - 1):
            if not (
                (idx in RRM_particle_idx_flat and idx + 1 in RRM_particle_idx_flat)
                or (idx in ZnF_particle_idx_flat and idx + 1 in ZnF_particle_idx_flat)
            ):
                bond_force.addBond(idx, idx + 1, 0.38, 8033)
                bonds.append([idx, idx + 1])
            idx += 1
        idx += 1

    for _ in range(N_PAR):
        for _ in range(PAR_length - 1):
            bond_force.addBond(idx, idx + 1, 1.16, 8033)
            bonds.append([idx, idx + 1])
            idx += 1
        idx += 1

    bond_force.setForceGroup(1)
    system.addForce(bond_force)

    ## add electrostatics
    elec = mm.CustomNonbondedForce("138.935456 * q1 * q2 * exp(-kappa*r) / (D * r)")
    elec.addGlobalParameter("D", 80.0)
    elec.addGlobalParameter("kappa", kappa)
    elec.addPerParticleParameter("q")
    idx = 0
    for _ in range(N_protein):
        for aa in protein_seq:
            if len(aa) == 1:
                aa = aa_code_123[aa]
            elec.addParticle([params.loc[aa, "charge"]])
            idx += 1
    for _ in range(N_PAR):
        for _ in range(PAR_length):
            elec.addParticle([params.loc["PAR", "charge"]])
            idx += 1

    elec.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    elec.setCutoffDistance(4.0 * unit.nanometer)

    elec.createExclusionsFromBonds(bonds, 1)

    for idx_list in RRM_particle_idx:
        for i in range(len(idx_list)):
            for j in range(i + 1, len(idx_list)):
                elec.addExclusion(idx_list[i], idx_list[j])

    for idx_list in ZnF_particle_idx:
        for i in range(len(idx_list)):
            for j in range(i + 1, len(idx_list)):
                elec.addExclusion(idx_list[i], idx_list[j])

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

    for _ in range(N_protein):
        for aa in protein_seq:
            if len(aa) == 1:
                aa = aa_code_123[aa]
            hps.addParticle([params.loc[aa, "sigma"], params.loc[aa, "lambda"]])
    for _ in range(N_PAR):
        for _ in range(PAR_length):
            hps.addParticle([params.loc["PAR", "sigma"], params.loc["PAR", "lambda"]])

    hps.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    hps.setCutoffDistance(4.0 * unit.nanometer)
    hps.createExclusionsFromBonds(bonds, 1)

    for idx_list in RRM_particle_idx:
        for i in range(len(idx_list)):
            for j in range(i + 1, len(idx_list)):
                hps.addExclusion(idx_list[i], idx_list[j])

    for idx_list in ZnF_particle_idx:
        for i in range(len(idx_list)):
            for j in range(i + 1, len(idx_list)):
                hps.addExclusion(idx_list[i], idx_list[j])

    hps.setForceGroup(3)
    system.addForce(hps)

    ## add Go potential
    with open(
        "/cluster/home/xding07/dinglab/xding07/projects/PAR_FUS_PNAS_FF/data/RRM/RRM_GoModel/output/GO_params.pkl",
        "rb",
    ) as file_handle:
        RRM_go_params = pickle.load(file_handle)

    with open(
        "/cluster/home/xding07/dinglab/xding07/projects/PAR_FUS_PNAS_FF/data/ZnF/ZnF_GoModel/output/GO_params.pkl",
        "rb",
    ) as file_handle:
        ZnF_go_params = pickle.load(file_handle)

    scale_factor = 500 / 350
    go_bond_force = mm.HarmonicBondForce()

    for idx_list in RRM_particle_idx:
        for i in range(len(idx_list) - 1):
            k, req = RRM_go_params["bonds"][(i, i + 1)]
            go_bond_force.addBond(idx_list[i], idx_list[i + 1], req, k * scale_factor)

    for idx_list in ZnF_particle_idx:
        for i in range(len(idx_list) - 1):
            k, req = ZnF_go_params["bonds"][(i, i + 1)]
            go_bond_force.addBond(idx_list[i], idx_list[i + 1], req, k * scale_factor)

    system.addForce(go_bond_force)

    go_angle_force = mm.HarmonicAngleForce()

    for idx_list in RRM_particle_idx:
        for i in range(len(idx_list) - 2):
            k, theteq = RRM_go_params["angles"][(i, i + 1, i + 2)]
            go_angle_force.addAngle(
                idx_list[i], idx_list[i + 1], idx_list[i + 2], theteq, k * scale_factor
            )

    for idx_list in ZnF_particle_idx:
        for i in range(len(idx_list) - 2):
            k, theteq = ZnF_go_params["angles"][(i, i + 1, i + 2)]
            go_angle_force.addAngle(
                idx_list[i], idx_list[i + 1], idx_list[i + 2], theteq, k * scale_factor
            )
    system.addForce(go_angle_force)

    go_torsion_force = mm.PeriodicTorsionForce()

    for idx_list in RRM_particle_idx:
        for i in range(len(idx_list) - 3):
            for k, per, phase in RRM_go_params["torsions"][(i, i + 1, i + 2, i + 3)]:
                go_torsion_force.addTorsion(
                    idx_list[i],
                    idx_list[i + 1],
                    idx_list[i + 2],
                    idx_list[i + 3],
                    per,
                    phase,
                    k * scale_factor,
                )

    for idx_list in ZnF_particle_idx:
        for i in range(len(idx_list) - 3):
            for k, per, phase in ZnF_go_params["torsions"][(i, i + 1, i + 2, i + 3)]:
                go_torsion_force.addTorsion(
                    idx_list[i],
                    idx_list[i + 1],
                    idx_list[i + 2],
                    idx_list[i + 3],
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

    for (i, j), (eps, sigma) in RRM_go_params["nbnative"].items():
        for idx_list in RRM_particle_idx:
            ii = i + idx_list[0]
            jj = j + idx_list[0]
            nbnative.addBond(ii, jj, [eps * scale_factor, sigma])

    for (i, j), (eps, sigma) in ZnF_go_params["nbnative"].items():
        for idx_list in ZnF_particle_idx:
            ii = i + idx_list[0]
            jj = j + idx_list[0]
            nbnative.addBond(ii, jj, [eps * scale_factor, sigma])
    system.addForce(nbnative)

    nbrep = mm.CustomBondForce("eps*(sigma/r)^12;")
    nbrep.addPerBondParameter("eps")
    nbrep.addPerBondParameter("sigma")

    for idx_list in RRM_particle_idx:
        for i in range(len(idx_list) - 1):
            for j in range(i + 3, len(idx_list)):
                nbrep.addBond(
                    idx_list[i],
                    idx_list[j],
                    (
                        RRM_go_params["nbrep"][i][0] * scale_factor,
                        0.5
                        * (RRM_go_params["nbrep"][i][1] + RRM_go_params["nbrep"][j][1]),
                    ),
                )

    for idx_list in ZnF_particle_idx:
        for i in range(len(idx_list) - 1):
            for j in range(i + 3, len(idx_list)):
                nbrep.addBond(
                    idx_list[i],
                    idx_list[j],
                    (
                        ZnF_go_params["nbrep"][i][0] * scale_factor,
                        0.5
                        * (ZnF_go_params["nbrep"][i][1] + ZnF_go_params["nbrep"][j][1]),
                    ),
                )
    system.addForce(nbrep)

    system.addForce(mm.CMMotionRemover())

    return system
