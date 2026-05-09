import pickle
import numpy as np
import matplotlib.pyplot as plt

stride = 10
T = 430
N_protein = 100
N_PAR = 10
name = 'WT'
output_dir = f"./{name}/output/N_protein_{N_protein}_N_PAR_{N_PAR}/"

contacts = []
for idx in range(50):
    with open(f"{output_dir}/contact/freq_contact_{idx}.pkl", "rb") as file_handle:
        data = pickle.load(file_handle)
    contacts.append(data)

contacts = np.concatenate(contacts)    
contacts = np.mean(contacts, axis = 0)

fig = plt.figure(figsize = (4.8*3, 3.2))
plt.clf()
plt.plot(contacts)
plt.vlines([210, 285, 371, 422, 453], 0, np.max(contacts), color = 'r', linestyle = '--')
plt.xlabel('Residue index')
plt.ylabel('Contact frequency')
plt.tight_layout()
plt.savefig(f"{output_dir}/contact/contact.png")
plt.savefig(f"{output_dir}/contact/contact.eps")
