import mdtraj

psf = mdtraj.load_psf('./output/N_protein_150_N_PAR_0/topology.psf')
traj = mdtraj.load('./output/N_protein_150_N_PAR_0/traj/llps_equilibration_NPT.dcd', top=psf, stride = 10)



