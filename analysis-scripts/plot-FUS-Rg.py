#!/cluster/tufts/dinglab/shared_apps/miniconda3/envs/xd/bin/python

import os, pickle
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from scipy.stats import gaussian_kde, mannwhitneyu, wilcoxon, ttest_rel

plt.style.use("presentation")
mpl.use("svg")

name, N_protein, N_PAR = "WT", 100, 10
T = 380

font_path_normal = "./script/arial/ARIAL.TTF"
font_normal = fm.FontProperties(fname=font_path_normal, size=14)
font_path_bold = "./script/arial/ARIALBD.TTF"
font_bold = fm.FontProperties(fname=font_path_bold, size=16)

indir = f"output/rg_{name}_N_PAR_{N_PAR}"
rg_bound_all = []
rg_unbound_all = []

for idx_protein in range(N_protein):
    fpath = f"{indir}/rg_T_{T}_idx_protein_{idx_protein}.pkl"
    with open(fpath, "rb") as f:
        data = pickle.load(f)
    rg_bound_all.append(data["bound"])
    rg_unbound_all.append(data["unbound"])

rg_bound = np.concatenate(rg_bound_all)  # nm
rg_unbound = np.concatenate(rg_unbound_all)  # nm

print(f"Bound   frames: {len(rg_bound)}   mean Rg = {rg_bound.mean():.3f} nm")
print(f"Unbound frames: {len(rg_unbound)} mean Rg = {rg_unbound.mean():.3f} nm")


# --- Statistical tests (one-sided: bound > unbound) ---

# Per-protein mean Rg — 100 independent observations, paired (same protein)
# Wilcoxon signed-rank test is appropriate: paired, non-parametric, one-sided
mean_bound = np.array([arr.mean() for arr in rg_bound_all if len(arr) > 0])
mean_unbound = np.array([arr.mean() for arr in rg_unbound_all if len(arr) > 0])
os.makedirs(indir, exist_ok=True)
np.savetxt(f"{indir}/mean_rg_bound_T_{T}.csv", mean_bound, delimiter=",", header="rg_nm", comments="")
np.savetxt(f"{indir}/mean_rg_unbound_T_{T}.csv", mean_unbound, delimiter=",", header="rg_nm", comments="")
print(f"Saved CSVs to {indir}/mean_rg_bound_T_{T}.csv and mean_rg_unbound_T_{T}.csv")

stat_w, p_w = wilcoxon(mean_bound, mean_unbound, alternative="greater")
print(f"\n[Wilcoxon signed-rank, per-protein means, n={len(mean_bound)}]")
print(f"  statistic = {stat_w:.1f},  p = {p_w:.4e}  (one-sided: bound > unbound)")

stat_t, p_t = ttest_rel(mean_bound, mean_unbound, alternative="greater")
print(f"\n[Paired t-test, per-protein means, n={len(mean_bound)}]")
print(f"  statistic = {stat_t:.3f},  p = {p_t:.4e}  (one-sided: bound > unbound)")

# Mann-Whitney U on pooled frames — treats frames as independent (inflated N, use with caution)
stat_mw, p_mw = mannwhitneyu(rg_bound, rg_unbound, alternative="greater")
print(
    f"\n[Mann-Whitney U, pooled frames, n_bound={len(rg_bound)}, n_unbound={len(rg_unbound)}]"
)
print(f"  statistic = {stat_mw:.1f},  p = {p_mw:.4e}  (one-sided: bound > unbound)")
print("  Note: frames are correlated; prefer Wilcoxon result for reporting.")

# KDE curves
rg_min = min(rg_bound.min(), rg_unbound.min())
rg_max = max(rg_bound.max(), rg_unbound.max())
rg_grid = np.linspace(rg_min, rg_max, 500)

kde_bound = gaussian_kde(rg_bound)(rg_grid)
kde_unbound = gaussian_kde(rg_unbound)(rg_grid)

fig, ax = plt.subplots(figsize=(5, 4))

ax.plot(rg_grid, kde_bound, linewidth=2, label="In contact")
ax.plot(rg_grid, kde_unbound, linewidth=2, label="Not in contact")
ax.fill_between(rg_grid, kde_bound, alpha=0.2)
ax.fill_between(rg_grid, kde_unbound, alpha=0.2)

# ax.axvline(rg_bound.mean(), color="#ED1C26", linewidth=1.5, linestyle="--")
# ax.axvline(rg_unbound.mean(), color="#67B3CB", linewidth=1.5, linestyle="--")

ax.set_xlabel("Radius of gyration (nm)")
ax.set_ylabel("Probability density")
# for spine in ax.spines.values():
# spine.set_linewidth(2)
# ax.tick_params(which="major", width=2, length=5)
# plt.xticks(fontproperties=font_normal)
# plt.yticks(fontproperties=font_normal)
ax.legend(prop=font_normal, frameon=False)

plt.tight_layout()
os.makedirs("output/3_figure", exist_ok=True)
outfile = f"output/3_figure/rg_{name}_N_PAR_{N_PAR}_T_{T}"
plt.savefig(f"{outfile}.png", dpi=300)
plt.savefig(f"{outfile}.eps", dpi=600)
plt.savefig(f"{outfile}.pdf", dpi=600)
print(f"Saved to {outfile}.png / .eps / .pdf")
