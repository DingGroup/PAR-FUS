import openmm as mm
import openmm.unit as unit
import openmm.app as app
import numpy as np
from collections import defaultdict
import pickle
from sys import exit

params = app.CharmmParameterSet("./params/GO_RRM.prm", "./params/GO_RRM.top")


def sort_bounded_atom_names(atom_names: tuple) -> tuple:
    assert len(atom_names) >= 2
    if atom_names[0] > atom_names[-1]:
        atom_names = atom_names[::-1]
    return atom_names


N = len(params.atom_types_int)
bonds = {}
for i in range(0, N-1):
    key = sort_bounded_atom_names((f"G{i+1}", f"G{i+2}"))
    bond = params.bond_types[key]
    k = bond.k * unit.kilocalories_per_mole / unit.angstroms**2
    k = 2 * k.value_in_unit_system(unit.md_unit_system)
    req = bond.req * unit.angstroms
    req = req.value_in_unit_system(unit.md_unit_system)

    bonds[(i, i + 1)] = (k, req)

angles = {}
for i in range(0, N - 2):
    key = sort_bounded_atom_names((f"G{i+1}", f"G{i+2}", f"G{i+3}"))
    angle = params.angle_types[key]
    k = angle.k * unit.kilocalories_per_mole / unit.radian**2
    k = 2 * k.value_in_unit_system(unit.md_unit_system)
    theteq = angle.theteq * unit.degree
    theteq = theteq.value_in_unit_system(unit.md_unit_system)

    angles[(i, i + 1, i + 2)] = (k, theteq)

torsions = defaultdict(list)
for i in range(0, N - 3):
    key = sort_bounded_atom_names((f"G{i+1}", f"G{i+2}", f"G{i+3}", f"G{i+4}"))
    for torsion in params.dihedral_types[key]:
        k = torsion.phi_k * unit.kilocalories_per_mole
        k = k.value_in_unit_system(unit.md_unit_system)
        per = torsion.per
        phase = torsion.phase * unit.degree
        phase = phase.value_in_unit_system(unit.md_unit_system)

        torsions[(i, i + 1, i + 2, i + 3)].append((k, per, phase))

nbnative = {}
for (k1, k2), (eps, r_min) in params.nbfix_types.items():
    eps = eps * unit.kilocalories_per_mole
    eps = eps.value_in_unit_system(unit.md_unit_system)
    r_min = r_min * unit.angstroms
    r_min = r_min.value_in_unit_system(unit.md_unit_system)

    k1 = int(k1[1:])
    k2 = int(k2[1:])
    k1, k2 = sorted([k1, k2])
    nbnative[(k1 - 1, k2 - 1)] = (eps, r_min)

nbrep = {}
masses = {}
for i in range(N):
    atom = params.atom_types_int[i + 1]
    eps = atom.epsilon * unit.kilocalories_per_mole
    eps = eps.value_in_unit_system(unit.md_unit_system)

    r_min = atom.rmin * unit.angstroms
    r_min = r_min.value_in_unit_system(unit.md_unit_system)

    nbrep[i] = (abs(eps), r_min)
    masses[i] = atom.mass


with open("./output/GO_params.pkl", "wb") as file_handle:
    pickle.dump(
        {
            "masses": masses,
            "bonds": bonds,
            "angles": angles,
            "torsions": torsions,
            "nbnative": nbnative,
            "nbrep": nbrep,
        },
        file_handle,
    )
