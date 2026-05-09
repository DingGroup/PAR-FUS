import matplotlib.pyplot as plt
import numpy as np
import pickle

with open(f"./output/fig/PMF_PrLD_CTRR_k_50.00.pickle", "rb") as file_handle:
    data = pickle.load(file_handle)
    d = data["d"]
    F_PrLD = data["F"]
    F_PrLD -= F_PrLD.max()

with open(f"../PrLDmut-CTRR/output/fig/PMF_PrLDmut_CTRR_k_50.00.pickle", "rb") as file_handle:
    data = pickle.load(file_handle)
    d = data["d"]
    F_PrLDmut = data["F"]
    F_PrLDmut -= F_PrLDmut.max()
    

fig = plt.figure(0)
plt.clf()
plt.plot(d, F_PrLD, 'o-', label="PrLD")
plt.plot(d, F_PrLDmut, 'o-', label="PrLDmut")
plt.xlabel("Distance (nm)")
plt.ylabel("Free energy (kT)")
plt.legend()
plt.tight_layout()
plt.savefig(f"./output/fig/PMF_comparison.png")
plt.savefig(f"./output/fig/PMF_comparison.pdf")


