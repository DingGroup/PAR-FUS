import numpy as np
import matplotlib.pyplot as plt
import pickle
from matplotlib.colors import LogNorm, TwoSlopeNorm
from collections import defaultdict
from sys import exit
import os

stride = 10
T = 400
idx_pos = 0
N_protein = 100
N_PAR = 0
protein_name = "WT"

contact = defaultdict(list)
for protein_name in ["WT", "Ymut"]:
    for N_PAR in [0, 10]:
        output_dir = f"./{protein_name}/output/N_protein_{N_protein}_N_PAR_{N_PAR}/"
        for idx_protein in range(N_protein):
            with open(
                f"{output_dir}/contact/contact_T_{T}_idx_protein_{idx_protein}.pkl",
                "rb",
            ) as file_handle:
                data = pickle.load(file_handle)

            for t in ["intra", "inter", "total"]:
                if np.isnan(data[t]).any():
                    print(
                        "protein_name:",
                        protein_name,
                        "N_PAR:",
                        N_PAR,
                        "idx_protein:",
                        idx_protein,
                        "has nan",
                        flush=True,
                    )
                else:
                    contact[(protein_name, N_PAR, t)].append(data[t])

        print("protein_name:", protein_name, "N_PAR:", N_PAR, flush=True)


for k, v in contact.items():
    contact[k] = np.array(v).mean(0)
    contact[k] = 0.5*(contact[k] + contact[k].T)
    contact[k][contact[k] <= 1e-6] = None



def plot_ratio(k1, k2):
    ratio = contact[k2]/contact[k1]
    fig = plt.figure(0)
    plt.clf()
    norm = TwoSlopeNorm(vmin=0.5, vcenter=1, vmax=3)
    #plt.imshow(ratio, cmap="PiYG", origin="upper", vmin=0, vmax=5)
    plt.imshow(ratio, cmap="PiYG", origin="upper", norm = norm)
    #plt.imshow(ratio, cmap="PiYG", origin="upper")
    plt.vlines(
        [210, 285, 368, 422, 453], 0, 525, color="k", linestyle="--", linewidth=0.5
    )
    plt.hlines(
        [210, 285, 368, 422, 453], 0, 525, color="k", linestyle="--", linewidth=0.5
    )

    plt.vlines(
        [160, 176], 0, 525, color="blue", linestyle="--", linewidth=0.5
    )
    plt.hlines(
        [160, 176], 0, 525, color="blue", linestyle="--", linewidth=0.5
    )

    plt.colorbar()
    k2 = '-'.join([str(i) for i in k2])
    k1 = '-'.join([str(i) for i in k1])
    plt.title(f"contact ratio: {k2} / {k1}")
    plt.tight_layout()
    os.makedirs("./output/figures", exist_ok=True)
    plt.savefig(
        f"./output/figures/T_{T}_{k2}_{k1}_contact_ratio.png"
    )

k1 = ("WT", 0, "total")
k2 = ("Ymut", 0, "total")

plot_ratio(("WT", 0, "total"), ("Ymut", 0, "total"))
plot_ratio(('WT', 0, 'intra'), ('Ymut', 0, 'intra'))
plot_ratio(('WT', 0, 'inter'), ('Ymut', 0, 'inter'))


plot_ratio(("WT", 10, "total"), ("Ymut", 10, "total"))
plot_ratio(('WT', 10, 'intra'), ('Ymut', 10, 'intra'))
plot_ratio(('WT', 10, 'inter'), ('Ymut', 10, 'inter'))

plot_ratio(("WT", 0, 'intra'), ("WT", 10, 'intra'))
plot_ratio(("WT", 0, 'inter'), ("WT", 10, 'inter'))

plot_ratio(("Ymut", 0, 'intra'), ("Ymut", 10, 'intra'))
plot_ratio(("Ymut", 0, 'inter'), ("Ymut", 10, 'inter'))

exit()


fig = plt.figure(0)
plt.clf()
k = ("Ymut", 0, "intra")
v = contact[k]
vmin = np.nanmin(v)
vmax = np.nanmax(v)
plt.imshow(v, cmap="Greys", origin="upper", norm=LogNorm(vmin=vmin, vmax=vmax))
#plt.imshow(v, cmap="Greys", origin="upper")
plt.vlines(
    [210, 285, 368, 422, 453], 0, 525, color="r", linestyle="--", linewidth=0.5
)
plt.hlines(
    [210, 285, 368, 422, 453], 0, 525, color="r", linestyle="--", linewidth=0.5
)

plt.vlines(
    [160, 176], 0, 525, color="blue", linestyle="--", linewidth=0.5
)
plt.hlines(
    [160, 176], 0, 525, color="blue", linestyle="--", linewidth=0.5
)
plt.colorbar()
k = '-'.join([str(i) for i in k])
plt.savefig(f"./output/figures/T_{T}_{k}_contact.png")

exit()

vmin = min(np.nanmin(contact[k1]), np.nanmin(contact[k2]))
vmax = max(np.nanmax(contact[k1]), np.nanmax(contact[k2]))

for N_PAR in [0, 10]:
    plt.subplot(1, 2, N_PAR // 10 + 1)
    if name == "intra":
        plt.imshow(
            contact[(name, N_PAR)],
            cmap="Greys",
            origin="upper",
            norm=LogNorm(vmin=vmin, vmax=vmax),
        )
    else:
        plt.imshow(
            contact[(name, N_PAR)],
            cmap="Greys",
            origin="upper",
            vmin=vmin,
            vmax=vmax,
        )

    plt.title(f"{name} contact N_PAR={N_PAR}")
    plt.vlines(
        [210, 285, 368, 422, 453],
        0,
        525,
        color="blue",
        linestyle="--",
        linewidth=0.5,
    )
    plt.hlines(
        [210, 285, 368, 422, 453],
        0,
        525,
        color="blue",
        linestyle="--",
        linewidth=0.5,
    )

    # plt.xlabel("Residue")
    # plt.ylabel("Residue")
plt.colorbar()
plt.tight_layout()
os.makedirs(f"./{protein_name}/output/figures", exist_ok=True)
plt.savefig(f"./{protein_name}/output/figures/{protein_name}_{name}_contact.png")



exit()


contact = defaultdict(list)
for N_PAR in [0, 10]:
    output_dir = f"./{protein_name}/output/N_protein_{N_protein}_N_PAR_{N_PAR}/"
    for idx_protein in range(N_protein):
        with open(
            f"{output_dir}/contact/fus_contact_idx_protein_{idx_protein}.pkl", "rb"
        ) as file_handle:
            data = pickle.load(file_handle)
            contact[("intra", N_PAR)].append(data["intra"])
            contact[("inter", N_PAR)].append(data["inter"])
        print("idx_protein:", idx_protein, flush=True)

    contact[("intra", N_PAR)] = np.array(contact[("intra", N_PAR)]).mean(0)
    contact[("inter", N_PAR)] = np.array(contact[("inter", N_PAR)]).mean(0)

    k = ("intra", N_PAR)
    contact[k][contact[k] <= 1e-6] = None

    k = ("inter", N_PAR)
    contact[k][contact[k] <= 1e-6] = None

    # for i in range(contact[k].shape[0]):
    #     for j in range(contact[k].shape[1]):
    #         if np.abs(i-j) < 10:
    #             contact[k][i,j] = None
    #     contact[k][270:386, 270:386] = None
    #     contact[k][410:465, 410:465] = None


for name in ["intra", "inter"]:
    fig = plt.figure(figsize=(4.8 * 2, 3.6))
    vmin = min(np.nanmin(contact[(name, 0)]), np.nanmin(contact[(name, 10)]))
    vmax = max(np.nanmax(contact[(name, 0)]), np.nanmax(contact[(name, 10)]))
    for N_PAR in [0, 10]:
        plt.subplot(1, 2, N_PAR // 10 + 1)
        if name == "intra":
            plt.imshow(
                contact[(name, N_PAR)],
                cmap="Greys",
                origin="upper",
                norm=LogNorm(vmin=vmin, vmax=vmax),
            )
        else:
            plt.imshow(
                contact[(name, N_PAR)],
                cmap="Greys",
                origin="upper",
                vmin=vmin,
                vmax=vmax,
            )

        plt.title(f"{name} contact N_PAR={N_PAR}")
        plt.vlines(
            [210, 285, 368, 422, 453],
            0,
            525,
            color="blue",
            linestyle="--",
            linewidth=0.5,
        )
        plt.hlines(
            [210, 285, 368, 422, 453],
            0,
            525,
            color="blue",
            linestyle="--",
            linewidth=0.5,
        )

        # plt.xlabel("Residue")
        # plt.ylabel("Residue")
    plt.colorbar()
    plt.tight_layout()
    os.makedirs(f"./{protein_name}/output/figures", exist_ok=True)
    plt.savefig(f"./{protein_name}/output/figures/{protein_name}_{name}_contact.png")

    print("name:", name, flush=True)


for name in ["intra", "inter"]:
    ratio = contact[(name, 10)] / contact[(name, 0)]
    fig = plt.figure()
    plt.imshow(ratio, cmap="PiYG", origin="upper", vmin=0, vmax=2)
    plt.vlines(
        [210, 285, 368, 422, 453], 0, 525, color="k", linestyle="--", linewidth=0.5
    )
    plt.hlines(
        [210, 285, 368, 422, 453], 0, 525, color="k", linestyle="--", linewidth=0.5
    )

    plt.colorbar()
    plt.title(f"{name} contact ratio with/without PAR")
    plt.tight_layout()
    plt.savefig(
        f"./{protein_name}/output/figures/{protein_name}_{name}_contact_ratio.png"
    )

exit()

for name, contact in zip(["intra", "inter"], [intra_contact, inter_contact]):
    contact[contact == 0] = None
    for i in range(contact.shape[0]):
        for j in range(contact.shape[1]):
            if np.abs(i - j) < 15:
                contact[i, j] = None
    contact[280:376, 280:376] = None
    contact[420:455, 420:455] = None

    vmin = np.nanmin(contact)
    vmax = np.nanmax(contact)
    plt.figure()
    plt.imshow(
        contact, cmap="Greys", origin="upper", norm=LogNorm(vmin=vmin, vmax=vmax)
    )
    plt.colorbar()
    plt.title(f"{name} contact")
    plt.xlabel("Residue")
    plt.ylabel("Residue")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/contact/fus_{name}_contact.png")
