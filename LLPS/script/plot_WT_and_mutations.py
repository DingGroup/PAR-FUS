import pickle
import numpy as np
import matplotlib.pyplot as plt
import argparse
from sys import exit
from collections import defaultdict
from itertools import product

parser = argparse.ArgumentParser()
parser.add_argument("--name", type=str, default="RGG3PY") 
parser.add_argument("--N_protein", type=int, default=100)
parser.add_argument("--idx", type=int, default=0)

args = parser.parse_args()
name = args.name
N_protein = args.N_protein
idx = args.idx
PAR_length = 16

names = ['WT', 'Ymut']
#Ts = np.linspace(250, 380, 14)
Ts = np.linspace(380, 470, 10)[0:6]
rho_high, rho_low = defaultdict(list), defaultdict(list)
for name, N_PAR in product(names, [0, 10]):
    output_dir = f"./{name}/output/N_protein_{N_protein}_N_PAR_{N_PAR}/"
    for T in Ts:
        with open(
            f"{output_dir}/density/density_T_{T:.2f}_idx_{idx}.pkl", "rb"
        ) as file_handle:
            data = pickle.load(file_handle)
            z = data["z"]
            density = data["density"]

            rho_high[(name, N_PAR)].append(data['rho_high'])
            rho_low[(name,N_PAR)].append(data['rho_low'])

    print(f"Finish {name} with N_PAR = {N_PAR}")

def compute_Tc(rho_low, rho_high, Ts):
    beta = 0.325
    x = (np.array(rho_high) - np.array(rho_low))**(1/beta)
    y = Ts
    M = np.vstack([x, np.ones_like(x)]).T
    res = np.linalg.lstsq(M, y, rcond=None)
    Tc = res[0][1]
    return Tc    

# rho_low[('RGG3PY', 0)] = rho_low[('RGG3PY', 0)][0:5]
# rho_high[('RGG3PY', 0)] = rho_high[('RGG3PY', 0)][0:5]
# rho_low[('CTR', 0)] = rho_low[('CTR', 0)][0:8]
# rho_high[('CTR', 0)] = rho_high[('CTR', 0)][0:8]

# rho_low[('RGG3PY', 15)] = rho_low[('RGG3PY', 15)][0:-3]
# rho_high[('RGG3PY', 15)] = rho_high[('RGG3PY', 15)][0:-3]
# rho_low[('CTR', 15)] = rho_low[('CTR', 15)][0:-3]
# rho_high[('CTR', 15)] = rho_high[('CTR', 15)][0:-3]

Tc = {}
for k in rho_low.keys():
    Tc[k] = compute_Tc(rho_low[k], rho_high[k], Ts[0:len(rho_low[k])])
    print(f"Tc = {Tc[k]:.2f} for {k}")


fig = plt.figure(0, figsize=(8, 6))
plt.clf()
idx = 0
for k in product(names, [0, 10]):
    name, N_PAR = k
    if N_PAR == 0:
        label = f'{name} w/o PAR, $T_c$ = {Tc[k]:.0f}'
    else:
        label = f'{name} w/ PAR, $T_c$ = {Tc[k]:.0f}'
    plt.plot(rho_high[k], Ts[0:len(rho_low[k])], '-o', label=label, alpha=0.5, color = f'C{idx}')
    plt.plot(rho_low[k], Ts[0:len(rho_low[k])], '-^', label=None, alpha=0.5, color = f'C{idx}')

    plt.plot([rho_low[k][-1], 0.5*(rho_low[k][-1] + rho_high[k][-1]), rho_high[k][-1]], [Ts[len(rho_low[k])-1], Tc[k], Ts[len(rho_low[k])-1]], '--*', color = f'C{idx}')
    
    idx += 1

# plt.ylim(220, 400)
# plt.xlim(-50, 1000)
plt.xlabel('Density (mg/mL)')
plt.ylabel('Temperature (K)')
plt.legend(loc = 'best', fontsize=12)
plt.tight_layout()
plt.savefig(f'./output/phase_diagram_WT_and_{names[-1]}.png', dpi=300)
plt.savefig(f'./output/phase_diagram_WT_and_{names[-1]}.eps', dpi=300)

exit()

N_PAR = 15
beta = 0.325
x = (np.array(rho_high[0]) - np.array(rho_low[0]))**(1/beta)
y = Ts
M = np.vstack([x, np.ones_like(x)]).T
res = np.linalg.lstsq(M, y, rcond=None)
Tc = res[0][1]

print(f"Tc = {Tc:.2f}")

exit()

for i in range(4, len(Ts) - 1):    
    M = np.vstack([x[2:i], np.ones_like(x[2:i])]).T
    res = np.linalg.lstsq(M, y[2:i], rcond=None)
    Tc = res[0][1]
    A = 1./(-res[0][0])**beta

    error = res[0][0]*x[i] + res[0][1] - y[i]
    #residual = res[1].item()
    #print(f"T_high = {Ts[i-1]:.2f}, Tc = {Tc:.2f}, A = {A:.2f}, residual = {residual:.2f}")
    print(f"T_high = {Ts[i-1]:.2f}, Tc = {Tc:.2f}, A = {A:.2f}, error = {error:.2f}")