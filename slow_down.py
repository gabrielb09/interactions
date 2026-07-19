import numpy as np
from scipy.stats import landau
from dataclasses import dataclass
from numpy.typing import ArrayLike

m_e = 0.51099895069 # MeV
r_e = 2.8179403227e-13 # cm
alpha = 7.2973525643e-3
dalton_to_g = 1.66053906892e-24

coeff = 4*np.pi*(r_e**2)*m_e
logten = np.log(10)

@dataclass
class Particle:
    """Class to store information about particles.
    
    Attributes
    __________
    Z : int
        Charge number of particle (e.g. Z=1 for protons)
    m : float 
        Mass of particle in MeV
    """
    Z : int
    m : float

@dataclass
class Material:
    """Class to store information about target material relevant to particle slow-down

    Attributes
    __________
    Z : float
        electron to ion ratio. For uniform materials this will be the charge number of the atoms, for mixed materials it will be the 
        weighted average of the atomic charges. 
    dens : float 
        Number density of atoms in the material in cm^-3. This can be computed from tabular data with dens = 
        mass_density/(atomic_mass*dalton_to_g).
    I : float
        Mean excitation energy of the material in  eV 
    n_e : float
        Number density of electrons in the material in cm^-3. This should obey the relation n_e=Z*dens
    x0 : float
        Sternheimer density effect paramter x_0.
    x1 : float
        Sternheimer density effect paramter x_1.
    a : float
        Sternheimer density effect paramter a.
    k : float
        Sternheimer density effect paramter k.
    d0 : float
        Sternheimer density effect paramter delta_0.
    """
    Z : float
    dens : float
    I : float
    n_e : float
    x_0 : float
    x_1 : float
    a : float
    k : float
    d_0 : float

particle_db = {}
target_db = {}

# particles
particle_db["muon"] = Particle(Z=1, m=105.6583715)
particle_db["proton"] = Particle(Z=1, m=938.27208943)
particle_db["deuteron"] = Particle(Z=1, m=1.9990075012699*particle_db["proton"].m)
particle_db["He_3"] = Particle(Z=2, m=2.993152671552*particle_db["proton"].m)
particle_db["He_4"] = Particle(Z=2, m=3.972599690252*particle_db["proton"].m)

# materials
atom_mass = 28.085*dalton_to_g
density = 2.329085/atom_mass
target_db["silicon"] = Material(Z=14, dens=density, I=173, n_e=14*density,
                  x_0=0.2015, x_1=2.8716, a=0.14921, k=3.2546, d_0=0.14)
# polystyrene: TKR insulation material
atom_mass = 6.5095*dalton_to_g
density = (23*1000/100**3)/atom_mass
target_db["foam"] = Material(Z=3.5, dens=density, I=68.7, n_e=3.5*density, 
        x_0=0.1647, x_1=2.5031, a=0.16454, k=3.2224, d_0=0)
# polyvinyltoluene: TOF scintilator material
density = 5.17e22 + 4.69e22
target_db["pvt"] = Material(Z=3.38, dens=density, I=64.7, n_e=3.33e23, 
      x_0=0.1464, x_1=2.4855, a=0.16101, k=3.2393, d_0=0)

del(atom_mass)
del(density)

def mpv(beta: ArrayLike, particle: Particle, target: Material, width: float = 1) -> ArrayLike:
    """Computes the most-probable value of energy deposition in a detector (in MeV) 
    for a particle traveling through a target

    Parameters
    ----------
    beta : array_like
        veloicty of the particle in units of 'c'

    particle : Particle
        Class containing information about the particle impinging on the target. 
        
    target : Material
        Class containig information about the target material
        

    width : float
        Path-length for energy deposition in cm 

    Returns
    -------
    edep : array_like
        MPV for the energy, in MeV, deposited by the particle 
    
    """
    gamma = 1/np.sqrt(1-beta**2)
    xi = (coeff/2)*target.Z*particle.Z*target.dens*width
    edep = np.log(2*m_e*xi) + 2*np.log(gamma/(target.I*1e-6))
    edep += 0.2
    edep -= beta**2
    edep -= density_effect(beta, gamma, target)
    edep *= xi/beta**2
    return edep

def mean_loss(beta: ArrayLike, particle: Particle, target: Material) -> ArrayLike:
    """Computes the average energy loss rate in MeV/cm using the Bethe-Bloch formula

    Parameters
    ----------
    beta : array_like
        veloicty of the particle in units of 'c'

    particle : Particle
        Class containing information about the particle impinging on the target. 
        
    target : Material
        Class containig information about the target material

    Returns
    -------
    de_dx : array_like
        Average energy loss rate in MeV/cm for particle traveling through target
    
    """
    gamma = 1/np.sqrt(1-beta**2)
    W_max = (2*m_e*(beta*gamma)**2)/(1 + 2*gamma*m_e/particle.m + (m_e/particle.m)**2)
    de_dx = np.log(beta*gamma/(target.I*1e-6)) + 0.5*np.log(2*m_e*W_max)
    de_dx -= beta**2
    de_dx -= density_effect(beta, gamma, target)/2
    de_dx += 0.5*(W_max/(2*gamma*particle.m))**2
    de_dx /= beta**2
    de_dx += (alpha/(4*np.pi))*(np.log(2*gamma) - np.log(2*W_max/m_e)/3)*np.log(2*W_max/m_e)**2
    de_dx *= coeff*target.dens*target.Z*(particle.Z**2)
    return de_dx
    

def density_effect(beta: ArrayLike, gamma: ArrayLike, target: Material) -> ArrayLike:
    """Computes the density-effect correction to energy loss using the Sternheimer parameterization

    Parameters
    ----------
    beta : array_like
        veloicty of the particle in units of 'c'

    gamma : array_like
        Lorentz factor corresponding to input beta 
        
    target : Material
        Class containig information about the target material

    Returns
    -------
    delta : array_like
        Density effect correction to energy loss
    
    """
    x = np.log10(beta*gamma)
    C = 1 + 2*np.log(1e-6*target.I*alpha/m_e) - np.log(4*np.pi*target.n_e*(r_e**3))
    if isinstance(x, np.ndarray):
        return _density_vec(x, C, target)
    elif x<target.x_0:
        return target.d_0*10**(2*(x-target.x_0))
    elif x<target.x_1:
        return 2*logten*x - C + target.a*(target.x_1-x)**target.k
    else:
        return 2*logten*x - C

def _density_vec(x: np.ndarray, C: np.ndarray, target: Material) -> np.ndarray:
    delta = np.zeros(len(x))
    mask = x < target.x_0
    delta[mask] = target.d_0*10**(2*(x[mask]-target.x_0))
    mask = x >= target.x_0
    delta[mask] = 2*logten*x[mask] - C
    mask = (x < target.x_1)&(x >= target.x_0)
    delta[mask] += target.a*(target.x_1-x[mask])**target.k
    return delta

def _landau_params(beta: ArrayLike, particle: Particle, target: Material, width: float = 1) -> tuple:
    """computes the parameters for the energy loss distriubtion
    
    Parameters
    ----------
    beta : array_like
        veloicty of the particle in units of 'c'

    particle : Particle
        Class containing information about the particle impinging on the target. 
        
    target : Material
        Class containig information about the target material
        
    width : float
        Path-length for energy deposition in cm 

    Returns
    -------
    loc : float
        "location" of the landau distribution according to scipy's parameterization
    scale : float
        "scale" of the landau distribution according to scipy's parameterization
    """
    xi = (coeff/2)*target.Z*particle.Z*target.dens*width/beta**2
    loc = mpv(beta, particle, target, wid) + xi*np.log(np.pi/2)
    scale = xi*np.pi/2
    return loc, scale

def make_landau(beta: float, particle: Particle, target: Material, width: float = 1) -> landau:
    """prepares an instance of scipy's landau class 
    
    Parameters
    ----------
    beta : array_like
        veloicty of the particle in units of 'c'

    particle : Particle
        Class containing information about the particle impinging on the target. 
        
    target : Material
        Class containig information about the target material
        
    width : float
        Path-length for energy deposition in cm 

    Returns
    -------
    dist : landau
        instance of scipy's landau distribution
    """
    return landau(*_landau_params(beta, particle, target, width))
    
def landau_rng(N: int, beta: float, particle: Particle, target: Material, width: float = 1) -> np.ndarray:
    """samples a landau distribution 
    
    Parameters
    ----------
    N : int
        number of samples to generate
        
    beta : float
        veloicty of the particle in units of 'c'

    particle : Particle
        Class containing information about the particle impinging on the target. 
        
    target : Material
        Class containig information about the target material
        
    width : float
        Path-length for energy deposition in cm 

    Returns
    -------
    samples : np.ndarray
        array of expected energy depositions in MeV
    """

    return landau.rvs(*_landau_params(beta, particle, target, width), size=N)