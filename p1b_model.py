import numpy as np
from scipy.optimize import fsolve

from delftide.interior.materials import ElasticRheology, LiquidRheology
from delftide.tidal.matrix_propagator_incompressible_machinery import (
    TidalInterior, TidalLayer, TidalResponse)

from ganymede import G, M, R, MoI, n, rho_mean

ref = {
    # geometry (hydrosphere described from the surface down)
    "D_shell": R - 2534e3,   # [m] ice shell thickness, J-O (2016) Table 1 geometry
    "D_lid": 20e3,           # [m] rigid lid
    "R_hp": 2284e3,          # [m] top of HP ice, fixed (shell grows into the ocean)
    # densities [kg/m^3], Matteo's A1 M1 pure-water model
    "rho_core": 7030, "rho_mantle": 3250, "rho_hp": 1346, "rho_ocean": 1110, "rho_ice": 937,
    # shear moduli [Pa], J-O (2016) Table 1
    "mu_mantle": 65e9, "mu_hp": 6.6e9, "mu_ice": 3.5e9,
    # viscosities [Pa s]
    "eta_mantle": 1e20, "eta_hp": 1e14,   # eta_hp: lab value quoted in Vance (2014). J-O use 1e17
    "eta_ductile": 1e14, "eta_lid": 1e21,
}


def fit_deep_radii(p):
    """Core and rock radii that make the model match M and C/MR^2 exactly.

    The hydrosphere and all densities come from p,
    so only two unknowns are left: R_core and R_rock. Two equations (mass and MoI), two unknowns.
    Returns (R_core, R_rock) in m, or (nan, nan) if there's no physical solution.
    """
    R_ocean = R - p["D_shell"]

    def residuals(x):
        R_core, R_rock = x
        r = [0.0, R_core, R_rock, p["R_hp"], R_ocean, R]
        rho = [p["rho_core"], p["rho_mantle"], p["rho_hp"], p["rho_ocean"], p["rho_ice"]]
        mass = sum(4 / 3 * np.pi * rho[i] * (r[i + 1]**3 - r[i]**3) for i in range(5))
        inertia = sum(8 / 15 * np.pi * rho[i] * (r[i + 1]**5 - r[i]**5) for i in range(5))
        return [mass / M - 1, inertia / (MoI * M * R**2) - 1]

    solution, info, ier, msg = fsolve(residuals, [500e3, 1850e3], full_output=True)
    R_core, R_rock = solution

    # if no convergence, or an unphysical answer
    if ier != 1 or not (0 < R_core < R_rock < p["R_hp"]):  # (ier != 1 catches the case where fsolve stops without converging.)
        return np.nan, np.nan

    return R_core, R_rock


def build_interior(p):
    """DelfTIDE body for the parameters in p: six layers, with the core and rock radii fitted to M and C/MR^2.

    Returns a TidalInterior, or None if fit_deep_radii finds no physical solution.
    """
    # Fit the deep radii first
    R_core, R_rock = fit_deep_radii(p)
    # A variant without a physical solution is skipped
    if np.isnan(R_core):
        return None
    R_ocean = R - p["D_shell"]

    # Thicknesses from the fitted radii and the dict (that add up to R)
    layers = [
        # Liquid core (from Io example)
        TidalLayer("core", thickness=R_core, density=p["rho_core"], rheology=LiquidRheology()),
        # Rock, HP ice and ocean (from notebook, stage 3) / solid layers are Maxwell by default
        TidalLayer("mantle", thickness=R_rock - R_core, density=p["rho_mantle"],
                   shear_modulus=p["mu_mantle"], viscosity=p["eta_mantle"]),
        TidalLayer("HP ice", thickness=p["R_hp"] - R_rock, density=p["rho_hp"],
                   shear_modulus=p["mu_hp"], viscosity=p["eta_hp"]),
        TidalLayer("ocean", thickness=R_ocean - p["R_hp"], density=p["rho_ocean"],
                   rheology=LiquidRheology()),
        # Ice shell split in a warm ductile part under a cold lid (from Titan example): same rho and mu, different eta
        TidalLayer("ductile ice", thickness=p["D_shell"] - p["D_lid"], density=p["rho_ice"],
                   shear_modulus=p["mu_ice"], viscosity=p["eta_ductile"]),
        TidalLayer("lid", thickness=p["D_lid"], density=p["rho_ice"],
                   shear_modulus=p["mu_ice"], viscosity=p["eta_lid"]),
    ]
    # Stack the layers into one body (Notebook, stage 3)
    return TidalInterior("Ganymede", layers)


if __name__ == "__main__":
    # Check 1: reproduce Matteo's A1 pure-water model (R_hp = 2284 km): 473.6 km and 1860.9 km
    R_core, R_rock = fit_deep_radii(ref)
    print(f"R_core = {R_core / 1e3:.1f} km (Matteo A1: 473.6)   "
          f"R_rock = {R_rock / 1e3:.1f} km (Matteo A1: 1860.9)")

    # Reference body
    interior = build_interior(ref)
    print(interior)

    # Check 2: DelfTIDE's own mass of the body = observed M, to check if build_interior placed the layers right
    print(f"mass: DelfTIDE {interior.mass:.6e} kg, observed {M:.6e} kg, "
          f"rel. diff {interior.mass / M - 1:.1e}")

    # Check 3 [new]: same six thicknesses, but every layer identical, solid and elastic.
    # then the body is homogeneous again and must give the verified 1a answer (
    mu = ref["mu_ice"]
    same = [TidalLayer(f"layer {i}", thickness=layer.thickness, density=rho_mean,
                       shear_modulus=mu, rheology=ElasticRheology())
            for i, layer in enumerate(interior.layers)]
    tides_same = TidalResponse(TidalInterior("six identical layers", same), n)
    g = G * M / R**2
    mu_t = 19 * mu / (2 * rho_mean * g * R)
    print(f"1a recovery: k2 = {complex(tides_same.k2).real:.6f} (analytical {1.5 / (1 + mu_t):.6f}), "
          f"h2 = {complex(tides_same.h2).real:.6f} (analytical {2.5 / (1 + mu_t):.6f})")


    # Reference run: solve the tides at Ganymede's orbital frequency
    tides = TidalResponse(interior, n)
    k2 = complex(tides.k2)
    h2 = complex(tides.h2)
    print(f"reference model: Re(k2) = {k2.real:.4f}, Re(h2) = {h2.real:.4f}, -Im(k2) = {-k2.imag:.2e}, "
          f"Delta = 1 + k2 - h2 = {1 + k2.real - h2.real:.4f}")
    print("expected with an ocean: k2 ~ 0.3-0.6, h2 ~ 1.1-1.6 (Van Hoolst et al. 2024)")