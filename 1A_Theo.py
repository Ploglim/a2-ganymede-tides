import matplotlib.pyplot as plt
import numpy as np

from delftide.interior.materials import AndradeRheology, LiquidRheology, MaxwellRheology
from delftide.tidal.matrix_propagator_incompressible_machinery import (
    TidalInterior, TidalLayer, TidalResponse)
from delftide.utility import TidalPlotter
from delftide.interior.materials import ElasticRheology

from ganymede import R, rho_mean, n, mu_ice, mu_mantle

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

# One layer inputs:
R = R  # m
rho = rho_mean  # kg/m^3
shear_modulus= [mu_ice, mu_mantle]  # Two possible values, shear modulus of ice and of mantle, in future could do over span (e.g. np.logspace(8, 12, 30))

# One layer model (loops for both values of mu)
for mu in [mu_ice, mu_mantle]:

    # Describing the material
    layer = [  # Setting up single layer with elastic rheology/no viscosity
        TidalLayer("homogeneous", thickness=R, density=rho, shear_modulus=shear_modulus[0], rheology=ElasticRheology()),
    ]
    # Why "ElasticRheology()"? The goal of this step is verification. The analytical formulas k2 = 1.5/(1+μ̃) and h2 = 2.5/(1+μ̃) hold for a purely elastic, incompressible, homogeneous sphere.

    # Assembles the body. It stacks the layers from the center outward. Here there's only one.
    interior = TidalInterior("homogeneous elastic", layer)

    # Solves the tidal problem. It applies a degree-2 tidal potential that varies at frequency ω (Ganymede's orbital frequency) and computes how the body deforms.
    tides = TidalResponse(interior, omega)
    # From the surface values it gives k2 and h2 (k2: the extra gravitational potential from the deformed body, relative to the tidal potential. h2: the radial surface displacement, in units of the equilibrium-tide height W/g).
    # Both are complex. The imaginary part is the phase lag, which is what produces tidal heating.

    # Then, for verification against analytical model, we can follow Io example in examples/tidal in DelfTIDE
    print(f"k2 = {tides.k2:.3g}   h2 = {tides.h2:.3g}")