#!/cluster/tufts/dinglab/shared_apps/miniconda3/envs/xd/bin/python
"""
Plot the FUS / FUS+PAR temperature-density coexistence curve (cf. Tc_60.png),
adding horizontal error bars on rho_low and rho_high from the per-chunk std
computed by compute-Tc-density-chunks.py.
"""

import pickle

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

bin_number = 60  # kept in the output filename for continuity with Tc_60

# critical temperatures (from the original analysis, step 6)
TC = {0: 393.6940, 10: 411.3540}

SYSTEMS = {
    0: [330, 340, 350, 360, 370, 380, 390],
    10: [330, 340, 350, 360, 370, 380, 390, 400, 410],
}


def read_branches(n_par, temperatures):
    """Return the coexistence branches with their per-chunk uncertainties.

    low branch  : (rho_low, T, rho_low_std) sorted by ascending T
    apex        : (rho_c, Tc, 0) -- midpoint of the highest-T low/high densities
    high branch : (rho_high, T, rho_high_std) sorted by descending T
    """
    recs = []
    for T in temperatures:
        with open(
            f"output/Tc_density_chunks_N_PAR_{n_par}/density_T_{T:.2f}.pkl", "rb"
        ) as f:
            recs.append(pickle.load(f))
    recs.sort(key=lambda r: r["T"])

    x, y, xerr = [], [], []
    # low-density (dilute) branch, ascending T
    for r in recs:
        x.append(r["rho_low"])
        y.append(r["T"])
        xerr.append(r["rho_low_std"])

    # apex at Tc: midpoint of the highest-T low/high densities (no error bar)
    x.append((float(recs[-1]["rho_low"]) + float(recs[-1]["rho_high"])) / 2)
    y.append(TC[n_par])
    xerr.append(0.0)

    # high-density (condensed) branch, descending T
    for r in reversed(recs):
        x.append(r["rho_high"])
        y.append(r["T"])
        xerr.append(r["rho_high_std"])

    return np.array(x), np.array(y), np.array(xerr)


# ------------------------------------------------------------------- fonts
font_path_normal = "./script/arial/ARIAL.TTF"
font_normal = fm.FontProperties(fname=font_path_normal, size=14)
font_legend = fm.FontProperties(fname=font_path_normal, size=14)
font_path_bold = "./script/arial/ARIALBD.TTF"
font_bold = fm.FontProperties(fname=font_path_bold, size=16)

fig = plt.figure(figsize=(4.8 * 1.5, 3.2 * 1.5))
plt.clf()
color_map = ["blue", "green"]
label = ["FUS", "FUS+PAR"]

for i, n_par in enumerate([0, 10]):
    x, y, xerr = read_branches(n_par, SYSTEMS[n_par])

    print(f"n_par={n_par}:")
    for xi, yi, xerri in zip(x, y, xerr):
        print(f"  T={yi:.2f} K: rho={xi:.2f} mg/ml ± {xerri:.3f} mg/ml")

    n = len(x)
    apex = (n - 1) // 2  # index of the Tc apex point
    left = slice(0, apex)          # low-density branch
    right = slice(apex + 1, n)     # high-density branch
    tc_slice = slice(apex - 1, apex + 2)  # dashed line through the apex

    # coexistence branches with horizontal (density) error bars
    for br in (left, right):
        plt.errorbar(
            x[br], y[br], xerr=xerr[br],
            color=color_map[i], alpha=0.7, linewidth=2,
            marker="o", markersize=6, markeredgewidth=0,
            elinewidth=1.5, capsize=5, capthick=1.5,
            label=label[i] if br == left else None,
        )

    # dashed connector through the critical point + star at Tc
    plt.plot(
        x[tc_slice], y[tc_slice],
        alpha=0.7, linestyle="--", linewidth=2, color=color_map[i],
    )
    plt.scatter(
        x[apex], y[apex], s=60, color=color_map[i],
        marker="*", edgecolors=color_map[i],
    )


    
ax = plt.gca()
for spine in ax.spines.values():
    spine.set_linewidth(2)
plt.tick_params(which="major", width=2, length=5)

plt.xlabel("ρ (mg/ml)", fontproperties=font_bold)
plt.ylabel("T (K)", fontproperties=font_bold)

plt.xlim(-10, 600)
plt.ylim(320, 440)
plt.xticks(np.array([0, 100, 200, 300, 400, 500, 600]), fontproperties=font_normal)
plt.yticks(np.arange(320, 450, step=30), fontproperties=font_normal)

plt.legend(loc="upper right", edgecolor="None", prop=font_legend)

plt.tight_layout()
plt.savefig(f"output/Tc_{bin_number}_errorbar.png", dpi=600)
plt.savefig(f"output/Tc_{bin_number}_errorbar.eps", dpi=300)
plt.savefig(f"output/Tc_{bin_number}_errorbar.svg")
print(f"Saved output/Tc_{bin_number}_errorbar.png (+ .eps, .svg)")
