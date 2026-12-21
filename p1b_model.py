import numpy as np
from scipy.optimize import fsolve
import matplotlib.pyplot as plt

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


    # Plotting: comparison with Jara-Orue & Vermeersen (2016), Figs 1 and 2
    # For the comparison to be fair, we use their settings where ours differ: HP ice 1e17 Pa s, ocean 1100 kg/m^3.
    # We keep what is tied to observations: R and (R_core, R_rock) fitted to M and C/MR^2 = 0.3161

    jo = np.genfromtxt("data/jaraorue2016_fig1_fig2.csv", delimiter=",", names=True)
    shells = np.arange(40e3, 150e3 + 1, 5e3)  # [m] same range as their figures
    colors = {1: "tab:blue", 3.5: "tab:red", 10: "black"}  # their colours per ice rigidity [GPa]
    styles = {1e14: "-.", 1e17: "-"}                       # their line styles per ductile-ice viscosity

    plt.rcParams.update({"font.size": 8, "legend.fontsize": 7, "lines.linewidth": 1.3, "lines.markersize": 4})
    fig, (ax_h, ax_k) = plt.subplots(1, 2, figsize=(6.5, 3.3), layout="constrained")  # print size
    print("\nvalidation against Jara-Orue & Vermeersen (2016), max |ours - theirs| at their points:")
    for mu in [1, 3.5, 10]:
        for eta in [1e14, 1e17]:
            # our curve: the reference model with their settings, for each shell thickness
            h2_ours, k2_ours = [], []
            for D in shells:
                p = ref.copy()
                p.update(eta_hp=1e17, rho_ocean=1100.0, mu_ice=mu * 1e9, eta_ductile=eta, D_shell=D)
                tides = TidalResponse(build_interior(p), n)
                h2_ours.append(abs(complex(tides.h2)))  # they plot the magnitude of the complex Love numbers
                k2_ours.append(abs(complex(tides.k2)))
            ax_h.plot(shells / 1e3, h2_ours, color=colors[mu], ls=styles[eta], label=f"{mu:g} GPa, $10^{{{np.log10(eta):.0f}}}$ Pa s")
            ax_k.plot(shells / 1e3, k2_ours, color=colors[mu], ls=styles[eta])

            # their digitised points for the same case, and the largest difference with our curve there
            sel = (jo["mu_ice_GPa"] == mu) & (jo["eta_ductile"] == eta)
            ax_h.plot(jo["shell_km"][sel], jo["h2"][sel], "o", color=colors[mu], mfc="none")
            ax_k.plot(jo["shell_km"][sel], jo["k2"][sel], "o", color=colors[mu], mfc="none")
            dh2 = np.interp(jo["shell_km"][sel], shells / 1e3, h2_ours) - jo["h2"][sel]
            dk2 = np.interp(jo["shell_km"][sel], shells / 1e3, k2_ours) - jo["k2"][sel]
            print(f"  {mu:4g} GPa, {eta:.0e} Pa s:  ours - theirs, min .. max:  "
                  f"h2 {dh2.min():+.4f} .. {dh2.max():+.4f}   k2 {dk2.min():+.4f} .. {dk2.max():+.4f}")
    print("  reading uncertainty of their figures: about 0.005 (h2) and 0.002 (k2)")

    ax_h.set(xlabel="ice-shell thickness (km)", ylabel="|$h_2$|")
    ax_k.set(xlabel="ice-shell thickness (km)", ylabel="|$k_2$|")
    fig.legend(loc="outside lower center", ncol=3, frameon=False)  # lines: this work, circles: J-O (2016)
    fig.savefig("figures/p1b_validation_jaraorue.png", dpi=300)
    plt.show()

# expected errors from JUICE errors (at 1 sigma)
sigma = {
    "Re(k2)": 1.0e-4,   # 3GM, Cappuccio et al. (2020) Table 3
    "Re(h2)": 0.026,    # GALA, 2.0 % of assumed typical h2 = 1.3, Steinbruegge et al. (2015) Sect. 3.2
    "-Im(k2)": 6.8e-5,  # 3GM, Cappuccio et al. (2020) Table 3
}
observables = ["Re(k2)", "Re(h2)", "-Im(k2)"]

def tidal_observables(p):
    """Re(k2), Re(h2) and -Im(k2) for the parameters p, or None if the model has no physical solution."""
    interior = build_interior(p)
    if interior is None:
        return None
    tides = TidalResponse(interior, n)
    k2, h2 = complex(tides.k2), complex(tides.h2)
    return {"Re(k2)": k2.real, "Re(h2)": h2.real, "-Im(k2)": -k2.imag}

