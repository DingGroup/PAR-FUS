#!/cluster/tufts/dinglab/shared_apps/miniconda3/envs/xd/bin/python
"""
Extract one frame of the centered FUS+PAR slab trajectory and write it as a PDB
for ChimeraX rendering. The domain identity of every bead is stored in the
B-factor column so it can be colored in ChimeraX:

    bfactor = 1  ->  FUS PrLD          (residues 1-210 of each protein)
    bfactor = 2  ->  FUS middle/RGG1-RRM (residues 211-370)
    bfactor = 3  ->  FUS CTRR          (residues 371-526)
    bfactor = 4  ->  PAR

PAR beads additionally carry residue name "PAR", so :PAR also selects them.
"""

import mdtraj
import numpy as np

# ---------------------------------------------------------------- configuration
SNAP_DIR = "output/traj_for_snapshot"
PSF = f"{SNAP_DIR}/topology_PAR.psf"
DCD = f"{SNAP_DIR}/llps_production_T_380.00_idx_0_stride_100_centered.dcd"
OUT_PDB = f"{SNAP_DIR}/snapshot_T_380.pdb"
OUT_BILD = f"{SNAP_DIR}/box.bild"   # periodic-cell wireframe for ChimeraX

FRAME = 234         # which frame to render (-1 = last)
N_PROTEIN = 100
L_PROTEIN = 526
PRLD_END = 210        # PrLD   = local [0:210]   (residues 1-210)
MIDDLE_END = 370      # middle = local [210:370] (residues 211-370, RGG1-RRM)
                      # CTRR   = local [370:526] (residues 371-526)
N_PAR_BEADS = 160     # 10 PAR chains x 16 beads

# ------------------------------------------------------------------- load frame
top = mdtraj.load_psf(PSF)
traj = mdtraj.load_dcd(DCD, top)
frame = traj[FRAME]
print(f"Loaded {traj.n_frames} frames; writing frame {FRAME} "
      f"({frame.n_atoms} atoms)", flush=True)

# ------------------------------------------- place the periodic cell cleanly
# z is already centered at 0 by the centering step. Rigidly shift x,y (a pure
# translation keeps molecules whole) so the cell sits at x in [0,Lx],
# y in [0,Ly], z in [-Lz/2, +Lz/2]. Then the box wireframe below lines up.
Lx, Ly, Lz = frame.unitcell_lengths[0]            # nm
xyz = frame.xyz[0]
xyz[:, 0] += Lx / 2 - xyz[:, 0].mean()
xyz[:, 1] += Ly / 2 - xyz[:, 1].mean()
frame.xyz[0] = xyz

# ----------------------------------------------------- per-bead domain labels
labels = np.zeros(top.n_atoms, dtype=float)
for i in range(N_PROTEIN):
    off = L_PROTEIN * i
    labels[off : off + PRLD_END] = 1.0                 # PrLD
    labels[off + PRLD_END : off + MIDDLE_END] = 2.0    # middle (RGG1-RRM)
    labels[off + MIDDLE_END : off + L_PROTEIN] = 3.0   # CTRR
labels[N_PROTEIN * L_PROTEIN :] = 4.0                  # PAR

assert labels[N_PROTEIN * L_PROTEIN :].size == N_PAR_BEADS

frame.save_pdb(OUT_PDB, bfactors=labels)
print(f"Saved {OUT_PDB}", flush=True)
print(f"  PrLD: {(labels==1).sum()}  middle: {(labels==2).sum()}  "
      f"CTRR: {(labels==3).sum()}  PAR: {(labels==4).sum()}")

# ------------------------------------- periodic-cell wireframe (BILD, in A)
ax, ay, az0, az1 = Lx * 10, Ly * 10, -Lz / 2 * 10, Lz / 2 * 10  # Angstrom
corners = {
    (0, 0, 0): (0, 0, az0), (1, 0, 0): (ax, 0, az0),
    (0, 1, 0): (0, ay, az0), (1, 1, 0): (ax, ay, az0),
    (0, 0, 1): (0, 0, az1), (1, 0, 1): (ax, 0, az1),
    (0, 1, 1): (0, ay, az1), (1, 1, 1): (ax, ay, az1),
}
# 12 edges of the box as (corner_a, corner_b) index triples
edges = [
    ((0,0,0),(1,0,0)), ((0,1,0),(1,1,0)), ((0,0,1),(1,0,1)), ((0,1,1),(1,1,1)),  # x
    ((0,0,0),(0,1,0)), ((1,0,0),(1,1,0)), ((0,0,1),(0,1,1)), ((1,0,1),(1,1,1)),  # y
    ((0,0,0),(0,0,1)), ((1,0,0),(1,0,1)), ((0,1,0),(0,1,1)), ((1,1,0),(1,1,1)),  # z
]
R = 2.0  # edge cylinder radius (A)
with open(OUT_BILD, "w") as f:
    f.write(".color black\n")
    for a, b in edges:
        x1, y1, z1 = corners[a]
        x2, y2, z2 = corners[b]
        f.write(f".cylinder {x1:.2f} {y1:.2f} {z1:.2f} "
                f"{x2:.2f} {y2:.2f} {z2:.2f} {R:.2f}\n")
print(f"Saved {OUT_BILD}  (cell {ax:.0f} x {ay:.0f} x {az1-az0:.0f} A)")
