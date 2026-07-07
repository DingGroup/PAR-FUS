import numpy as np
import matplotlib.pyplot as plt
import pickle
from matplotlib.colors import LogNorm, TwoSlopeNorm
import matplotlib.colors as mcolors
from collections import defaultdict
from sys import exit
import os
import matplotlib.font_manager as fm
import matplotlib
from matplotlib import gridspec

font_path_normal = "./script/arial/ARIAL.TTF"
font_normal = fm.FontProperties(fname=font_path_normal, size=14)
font_path_bold = "./script/arial/ARIALBD.TTF"
font_bold = fm.FontProperties(fname=font_path_bold, size=16)

def plot_ratio(k1, k2):

    home_dir = os.getcwd()
    ratio = contact[k2]/contact[k1]
    fig, ax = plt.subplots()
    plt.clf()

    gs = gridspec.GridSpec(1, 2, width_ratios=[15, 0.55])
    ax = fig.add_subplot(gs[0])

    if k1[2] == 'intra':
        norm = TwoSlopeNorm(vmin=0.5, vcenter=1, vmax=1.5)
    elif k1[2] == 'inter':
        norm = TwoSlopeNorm(vmin=0.5, vcenter=1, vmax=1.5)
    else:
        norm = TwoSlopeNorm(vmin=0, vcenter=1, vmax=2)

    # self-defined colormap -----------------------------------------------
    cmap_green = matplotlib.colormaps.get_cmap('PiYG')
    cmap_gray = matplotlib.colormaps.get_cmap('RdGy')

    colors_1 = cmap_green(np.linspace(0, 1, cmap_green.N))
    colors_2 = cmap_gray(np.linspace(0, 1, cmap_gray.N))

    colors_new = []
    for i in range(int(0.5 * cmap_green.N)):
        weight = i / (0.5 * cmap_green.N)  # Normalized weight for interpolation
        interpolated_color = (1 - weight) * colors_2[cmap_green.N-i-1] + weight * colors_1[int(0.5 * cmap_gray.N)]
        colors_new.append(interpolated_color) 
    for i in range(int(0.5 * cmap_green.N), cmap_green.N):
        colors_new.append(colors_1[i])  

    self_cmap = mcolors.ListedColormap(colors_new)
    # --------------------------------------------------------------------

    #plt.imshow(ratio, cmap="PiYG", origin="upper", vmin=0, vmax=5)
    im = ax.imshow(ratio, cmap=self_cmap, origin="upper", norm = norm)
    #im = ax.imshow(ratio, origin="upper")
    ax.vlines([210-1, 285-1, 368-1, 422-1, 453-1], 0, 525, color="k", linestyle="--", linewidth=0.5)
    ax.hlines([210-1, 285-1, 368-1, 422-1, 453-1], 0, 525, color="k", linestyle="--", linewidth=0.5)

    ax.set_xlim(0, 525)
    ax.set_ylim(525, 0)

    org_ticks = np.array([0, 99, 199, 299, 399, 499])
    ax.set_xticks(org_ticks)
    ax.set_xticklabels(org_ticks + 1, fontproperties=font_normal)
    ax.set_yticks(org_ticks)
    ax.set_yticklabels(org_ticks + 1, fontproperties=font_normal)

    ax.set_xlabel("Residue", fontproperties=font_bold)
    ax.set_ylabel("Residue", fontproperties=font_bold)

    cbar_ax = fig.add_subplot(gs[1])
    cbar = fig.colorbar(im, cax=cbar_ax)

    #cbar = plt.colorbar()
    if k1[2] == 'intra':
        cbar.set_ticks([0.5, 0.75, 1.0, 1.25, 1.5])
    elif k1[2] == 'inter':
        cbar.set_ticks([0.5, 0.75, 1.0, 1.25, 1.5])
    for tick in cbar.ax.get_yticklabels():
        tick.set_fontproperties(font_normal)
    

    k2 = '-'.join([str(i) for i in k2])
    k1 = '-'.join([str(i) for i in k1])
    #plt.title(f"contact ratio: {k2} / {k1}")

    #plt.xlim(1, 526)
    #org_ticks = np.array([0, 99, 199, 299, 399, 499])
    #im.xticks(ticks=org_ticks, labels=org_ticks+1, fontproperties=font_normal)
    #plt.xticks(np.arange(0, 510, 100), fontproperties=font_normal)
    #plt.ylim(1, 526)
    #plt.yticks(np.arange(0, 510, 100), fontproperties=font_normal)
    #im.yticks(ticks=org_ticks, labels=org_ticks+1, fontproperties=font_normal)

    #ax.xlabel("Residue", fontproperties=font_bold)
    #ax.ylabel("Residue", fontproperties=font_bold)
    plt.tight_layout()
    os.makedirs(f"{home_dir}/FUS-contacts-figures", exist_ok=True)
    plt.savefig(f"{home_dir}/FUS-contacts-figures/self_T_{T}_{k2}_{k1}_contact_ratio.tiff", dpi=600)
    plt.savefig(f"{home_dir}/FUS-contacts-figures/self_T_{T}_{k2}_{k1}_contact_ratio.eps", dpi=600)
    plt.savefig(f"{home_dir}/FUS-contacts-figures/self_T_{T}_{k2}_{k1}_contact_ratio.png", dpi=600)

N_protein = 100
T = 380
data_dir = "./"
#mut_residue = [41, 113]
#mut_residue = [161, 177]

#'''
contact = defaultdict(list)
for protein_name in ["WT"]: #, "Ymut"]:
    for N_PAR in [0, 10]:
        output_dir = f"{data_dir}/contact_{protein_name}_N_PAR_{N_PAR}/"
        for idx_protein in range(N_protein):
            with open(f"{output_dir}/contact_T_{T}_idx_protein_{idx_protein}.pkl", "rb") as file_handle:
                data = pickle.load(file_handle)
            for t in ["intra", "inter", "total"]:
                if np.isnan(data[t]).any():
                    print("protein_name:", protein_name,
                          "N_PAR:", N_PAR,
                          "idx_protein:", idx_protein,
                          "has nan", flush=True)
                else:
                    contact[(protein_name, N_PAR, t)].append(data[t])
        print("protein_name:", protein_name, "N_PAR:", N_PAR, flush=True)


for k, v in contact.items():
    contact[k] = np.array(v).mean(0)
    contact[k] = 0.5*(contact[k] + contact[k].T)
    contact[k][contact[k] <= 1e-6] = None

ratio = contact[("WT", 10, 'intra')]/contact[("WT", 0, 'intra')]
fig = plt.figure()
plt.clf()
im = plt.imshow(ratio, origin="upper", vmin = 0.5, vmax=1.5)
plt.colorbar(im)
plt.savefig("./FUS-contacts-figures/test.png", dpi=600)



plot_ratio(("WT", 0, 'intra'), ("WT", 10, 'intra'))
plot_ratio(("WT", 0, 'inter'), ("WT", 10, 'inter'))
