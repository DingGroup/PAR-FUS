#!/cluster/tufts/dinglab/shared_apps/miniconda3/envs/xd/bin/python
# SBATCH -J CGFF
# SBATCH -p batch
# SBATCH -t 120:00:00
# SBATCH --ntasks=1
# SBATCH --cpus-per-task=2
# SBATCH --mem=30G
# SBATCH --nodes=1
# SBATCH -o %A_%a_contact.out

import os, pickle, tomllib
import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.lines as mlines

mpl.use("svg")

name, N_protein, N_PAR, idx = "WT", 100, 10, 0
T = 380

contacts = []
for idx_protein in range(100):
    with open(
        f"./output/2_freq_data/WT_N_protein_100_N_PAR_10_T_380.00_protein_{idx_protein}_new_cutoff.pkl",
        "rb",
    ) as file_handle:
        data = pickle.load(file_handle)
    contacts.append(data)
    print(f"Loaded protein {idx_protein}")

contacts = np.vstack(contacts)
contacts = np.mean(contacts, axis=0)

# color_dict = {'blue'   : ['#67B3CB',     'PrLD'], 'red'    : ['#ED1C26',   'CTRR'],
#              'orange' : ['#DB8B00',      'PAR'], 'green'  : ['#3C9A4F', 'Middle'],
#              'grey'   : ['#A9A9A9', 'boundary'], 'purple' : ['#AB47BC',       ''],
#              'pink'   : ['#F48FB1',         ''], 'beige'  : ['#F5F5DC',       ''],
#              'teal'   : ['#009688',         '']}

segments = [(1, 210, "#67B3CB"), (211, 370, "#3C9A4F"), (371, 526, "#ED1C26")]

# Set the default font family
font_path_normal = "./script/arial/ARIAL.TTF"
font_normal = fm.FontProperties(fname=font_path_normal, size=14)
font_path_bold = "./script/arial/ARIALBD.TTF"
font_bold = fm.FontProperties(fname=font_path_bold, size=16)
# plt.rcParams['font.family'] = font_prop.get_name()

FUS = "MASNDYTQQATQSYGAYPTQPGQGYSQQSSQPYGQQSYSGYSQSTDTSGYGQSSYSSYGQSQNTGYGTQSTPQGYGSTGGYGSSQSSQSSYGQQSSYPGYGQQPAPSSTSGSYGSSSQSSSYGQPQSGSYSQQPSYGGQQQSYGQQQSYNPPQGYGQQNQYNSSSGGGGGGGGGGNYGQDQSSMSSGGGSGGGYGNQDQSGGGGSGGYGQQDRGGRGRGGSGGGGGGGGGGYNRSSGGYEPRGRGGGRGGRGGMGGSDRGGFNKFGGPRDQGSRHDSEQDNSDNNTIFVQGLGENVTIESVADYFKQIGIIKTNKKTGQPMINLYTDRETGKLKGEATVSFDDPPSAKAAIDWFDGKEFSGNPIKVSFATRRADFNRGGGNGRGGRGRGGPMGRGGYGGGGSGGGGRGGFPSGGGGGGGQQRAGDWKCPNPTCENMNFSWRNECNQCKAPKPDGPGGGPGGSHMGGNYGDDRRGGRGGYDRGGYRGRGGDRGGFRGGRGGGDRGGFGPGKMDSRGEHRQDRRERPY"

fig = plt.figure(figsize=(4.8 * 3, 3.2))
plt.clf()

"""
for start, end, color in segments:
    if start != 211:
        x = range(start, end+1)
        y = contacts[start-1:end]
    else:
        x = range(start-1, end+2)
        y = contacts[start-2:end+1]
    plt.plot(x, y, color=color, alpha=0.7, linewidth=2)
"""
x = range(1, 527)
y = contacts
plt.plot(x, y, color="#67B3CB", alpha=0.7, linewidth=2)
plt.vlines(
    [210, 285, 371, 422, 453],
    ymin=0,
    ymax=0.08,
    color="#A9A9A9",
    linestyle="--",
    linewidth=2,
    alpha=0.7,
)

"""
for i in range(len(protein_seq)):
    if charges[i] < 0:
        plt.vlines(i+1, ymin=0, ymax=0.04, 
           color = 'blue', linestyle = '--', linewidth=1, alpha=0.7)
    elif charges[i] > 0:
        plt.vlines(i, ymin=0, ymax=0.04, 
           color = 'red', linestyle = '--', linewidth=1, alpha=0.7)

for i in range(len(protein_seq)):
    if protein_seq[i] == 'R':
        plt.vlines(i+1, ymin=0, ymax=0.04, 
           color = 'green', linestyle = '--', linewidth=1, alpha=0.7)
"""

plt.xlabel("Residue number", fontproperties=font_bold)
plt.ylabel("Contact frequency", fontproperties=font_bold)
ax = plt.gca()
for spine in ax.spines.values():
    spine.set_linewidth(2)
plt.tick_params(which="major", width=2, length=5)
# plt.tick_params(axis='x', length=10)

plt.xlim(1, 526)
plt.ylim(0, 0.04)
# plt.ylim(0, 0.006)
plt.xticks(np.array([1, 100, 200, 300, 400, 500, 526]), fontproperties=font_normal)
# plt.yticks(np.arange(0, 0.041, step=0.01), fontproperties=font_normal)
# plt.yticks(np.arange(0, 0.008, step=0.002), fontproperties=font_normal)

# Scatter dots on the curve at Arg (R) and Gly (G) positions
R_pos = np.array([i + 1 for i, aa in enumerate(FUS) if aa == "R"])
G_pos = np.array([i + 1 for i, aa in enumerate(FUS) if aa == "G"])
ax.scatter(R_pos, contacts[R_pos - 1], color="#ED1C26", s=20, zorder=5, label="Arg (R)")
ax.scatter(G_pos, contacts[G_pos - 1], color="#DB8B00", s=20, zorder=5, label="Gly (G)")
ax.legend(prop=font_normal, frameon=False, loc="upper left")

plt.tight_layout()
os.makedirs("./output/3_figure", exist_ok=True)
outfile = f"{name}_N_protein_{N_protein}_N_PAR_{N_PAR}_T_{T:.2f}_new_cutoff"
plt.savefig(f"./output/3_figure/{outfile}.png", dpi=300)
plt.savefig(f"./output/3_figure/{outfile}.pdf", dpi=300)
plt.savefig(f"./output/3_figure/{outfile}.eps", dpi=600)
# plt.savefig(f"./output/3_figure/{outfile}.tiff", dpi=600)
