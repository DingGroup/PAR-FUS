import openmm.app as app
from dltoolbox.aa_code import aa_code_123

def make_topology(protein_seq, N_protein, PAR_length, N_PAR):
    topology = app.Topology()
    for _ in range(N_protein):
        chain = topology.addChain()
        for aa in protein_seq:
            if len(aa) == 1:
                aa = aa_code_123[aa]
            residue = topology.addResidue(aa, chain)
            topology.addAtom("CA", app.element.carbon, residue)

    for _ in range(N_PAR):
        chain = topology.addChain()
        for _ in range(PAR_length):
            residue = topology.addResidue("PAR", chain)
            topology.addAtom("CA", app.element.carbon, residue)


    atoms = list(topology.atoms())
    idx = 0
    for _ in range(N_protein):
        for _ in range(len(protein_seq) - 1):
            topology.addBond(atoms[idx], atoms[idx + 1])
            idx += 1
        idx += 1

    for _ in range(N_PAR):
        for _ in range(PAR_length - 1):
            topology.addBond(atoms[idx], atoms[idx + 1])
            idx += 1
        idx += 1

    return topology