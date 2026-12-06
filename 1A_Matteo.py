import matplotlib.pyplot as plt
import numpy as np

from delftide.interior.materials import AndradeRheology, LiquidRheology, MaxwellRheology
from delftide.tidal.matrix_propagator_incompressible_machinery import (
    TidalInterior, TidalLayer, TidalResponse)
from delftide.utility import TidalPlotter
from delftide.interior.materials import ElasticRheology

from ganymede import G, M, R, rho_mean, n, mu_ice, mu_mantle  


"""
Inputs needed:

For omega:
- Ganymede Orbital Period

For one-layer model:
- Ganymede Radius
- Ganymede Density
- Ganymede Shear Modulus
- Ganymede Viscosity

"""
omega = n
g = G * M / R**2

shear_modulus = [("ice", mu_ice), ("rock mantle", mu_mantle)]  # Three possible value of the shear modulus 

# Elastic Rheology:
# Homogeneous one-layer model (loops for both values of mu)
for name, mu in shear_modulus:
    Homogenous_elastic = [
        TidalLayer("homogeneous", thickness=R, density=rho_mean,
                   shear_modulus=mu, rheology=ElasticRheology())
    ]
    elastic_interior = TidalInterior("homogeneous elastic", Homogenous_elastic)
    tides_elastic = TidalResponse(elastic_interior, omega)
    
    k2_num = complex(tides_elastic.k2)
    h2_num = complex(tides_elastic.h2)

    #theoretical  mu
    mu_t = 19 * mu / (2 * rho_mean * g * R)

    #Analytical Love numbers for a homogeneous incompressible sphere
    k2_ana = 1.5 / (1 + mu_t)  
    h2_ana = 2.5 / (1 + mu_t) 

    
    print(f"Material: {name} | mu = {mu / 1e9:.1f} GPa | mu_t = {mu_t:.3g}")
    print(f"k2_num = {k2_num.real:.3g}   k2_ana = {k2_ana:.3g}   rel_err = {abs(k2_num.real - k2_ana) / k2_ana:.1e}   Im(k2) = {k2_num.imag:.1e}")
    print(f"h2_num = {h2_num.real:.3g}   h2_ana = {h2_ana:.3g}   rel_err = {abs(h2_num.real - h2_ana) / h2_ana:.1e}   Im(h2) = {h2_num.imag:.1e}\n")
    print(f"M_num = {elastic_interior.mass:.5e} kg   M_ref = {M:.5e} kg   |   g_num = {elastic_interior.surf_gravity:.5f} m/s2   g_ref = {g:.5f} m/s2\n")
     

# Comparing with the analytical model for a homogenous incompressible sphere, the Love numbers are given by:
# k2 = 1.5/(1+μ̃) and h2 = 2.5/(1+μ̃) where μ̃ = 19 μ/(2 ρ g R)













# Parameter sweep: k2 numerical vs analytical
