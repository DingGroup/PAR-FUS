import openmm as mm
import openmm.unit as unit
import openmm.app as app
import numpy as np
import pickle

with open('./output/GO_params.pkl', 'rb') as f:
    params = pickle.load(f)


rescale_factor = 400/350

# Create a system
system = mm.System()
N = len(params['masses'])
for i in range(N):
    system.addParticle(params['masses'][i])

harmonic_bond = mm.HarmonicBondForce()
for (i, j), (k, req) in params['bonds'].items():
    harmonic_bond.addBond(i, j, req, k*rescale_factor)    
system.addForce(harmonic_bond)

harmonic_angle = mm.HarmonicAngleForce()
for (i, j, k), (theta_k, theteq) in params['angles'].items():
    harmonic_angle.addAngle(i, j, k, theteq, theta_k*rescale_factor)
system.addForce(harmonic_angle)

periodic_torsion = mm.PeriodicTorsionForce()
for (i, j, k, l), terms in params['torsions'].items():
    for phi_k, per, phase in terms:
        periodic_torsion.addTorsion(i, j, k, l, per, phase, phi_k*rescale_factor)
system.addForce(periodic_torsion)

nbrep = mm.CustomNonbondedForce("eps*(sigma/r)^12; sigma=0.5*(sigma1+sigma2);")
nbrep.addGlobalParameter("eps", params['nbrep'][0][0]*rescale_factor)
nbrep.addPerParticleParameter("sigma")
for i in range(N):
    nbrep.addParticle([params['nbrep'][i][1]])
nbrep.createExclusionsFromBonds([(i, i+1) for i in range(N-1)], 2)
for (i, j), _ in params['nbnative'].items():
    nbrep.addExclusion(i, j)
nbrep.setNonbondedMethod(mm.CustomNonbondedForce.CutoffNonPeriodic)
nbrep.setCutoffDistance(4*unit.nanometers)
system.addForce(nbrep)

nbnative = mm.CustomBondForce('eps_native*(13*(sigma/r)^12 - 18*(sigma/r)^10 + 4*(sigma/r)^6)')
nbnative.addPerBondParameter('eps_native')
nbnative.addPerBondParameter('sigma')
for (i, j), (eps, sigma) in params['nbnative'].items():
    nbnative.addBond(i, j, [eps*rescale_factor, sigma])    
system.addForce(nbnative)

system.addForce(mm.CMMotionRemover())

## Serialize the openmm system
with open('./output/GO_system.xml', 'w') as f:
    f.write(mm.XmlSerializer.serialize(system))

