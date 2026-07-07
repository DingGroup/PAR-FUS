#!/cluster/tufts/dinglab/shared_apps/miniconda3/envs/xd/bin/python

import os, pickle, csv
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.style.use("presentation")
mpl.use("svg")

name, N_protein, N_PAR = "WT", 100, 10
T = 380

font_path_normal = "./script/arial/ARIAL.TTF"
font_normal = fm.FontProperties(fname=font_path_normal, size=14)

indir = f"output/ctrr_dist_{name}_N_PAR_{N_PAR}"

dist_ctrr_par_all = []
dist_ctrr_prld_all = []

for idx_protein in range(N_protein):
    fpath = f"{indir}/ctrr_dist_T_{T}_idx_protein_{idx_protein}.pkl"
    with open(fpath, "rb") as f:
        data = pickle.load(f)
    dist_ctrr_par_all.append(data["dist_ctrr_par"])
    dist_ctrr_prld_all.append(data["dist_ctrr_prld"])

dist_ctrr_par = np.concatenate(dist_ctrr_par_all)   # nm
dist_ctrr_prld = np.concatenate(dist_ctrr_prld_all)  # nm

print(f"Total frames (all proteins): {len(dist_ctrr_par)}")
print(f"CTRR–PAR   min={dist_ctrr_par.min():.2f}  max={dist_ctrr_par.max():.2f}  mean={dist_ctrr_par.mean():.2f} nm")
print(f"CTRR–PrLD  min={dist_ctrr_prld.min():.2f}  max={dist_ctrr_prld.max():.2f}  mean={dist_ctrr_prld.mean():.2f} nm")

x_max = int(np.ceil(dist_ctrr_par.max()))
bin_edges = np.arange(0, x_max + 1, 5)  # 1-nm bins spanning the full data range
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
bin_idx = np.digitize(dist_ctrr_par, bin_edges) - 1
y_per_bin = [dist_ctrr_prld[bin_idx == i] for i in range(len(bin_centers))]
counts = [len(y) for y in y_per_bin]
print("Bin counts:", dict(zip(bin_centers, counts)))

# Save the binned dataset: one row per bin holding the raw CTRR-PrLD distances
# (nm) that fall in that CTRR-PAR bin. Rows have variable length since bin
# counts differ.
os.makedirs("output/3_figure", exist_ok=True)
csv_file = f"output/3_figure/binned_CTRR_{name}_N_PAR_{N_PAR}_T_{T}.csv"
with open(csv_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["bin_left_nm", "bin_right_nm", "bin_center_nm", "count", "prld_values_nm..."])
    for i, y in enumerate(y_per_bin):
        writer.writerow([bin_edges[i], bin_edges[i + 1], bin_centers[i], counts[i], *y.tolist()])
print(f"Saved binned dataset to {csv_file}")

fig, ax = plt.subplots(figsize=(7, 4.5))

bp = ax.boxplot(
    y_per_bin,
    positions=bin_centers,
    widths=2.0,
    showfliers=False,
    patch_artist=True,
)
for patch in bp["boxes"]:
    patch.set_facecolor("#67B3CB")
    patch.set_alpha(0.7)
for median in bp["medians"]:
    median.set_color("#ED1C26")
    median.set_linewidth(1.5)

ax.set_xticks(bin_edges)
ax.set_xticklabels([f"{e:g}" for e in bin_edges])
ax.set_xlabel("Min. distance CTRR – PAR (nm)", fontproperties=font_normal)
ax.set_ylabel("COM distance CTRR – PrLD (nm)", fontproperties=font_normal)

plt.tight_layout()
os.makedirs("output/3_figure", exist_ok=True)
outfile = f"output/3_figure/scatter_CTRR_{name}_N_PAR_{N_PAR}_T_{T}"
plt.savefig(f"{outfile}.png", dpi=300)
plt.savefig(f"{outfile}.pdf", dpi=600)
print(f"Saved to {outfile}.png / .pdf")
