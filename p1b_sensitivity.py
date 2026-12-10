import matplotlib.pyplot as plt
import numpy as np

from delftide.tidal.matrix_propagator_incompressible_machinery import TidalResponse

from ganymede import R, n
from p1b_model import ref, build_interior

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


# Theo's A1 structure as one variant (A1 report, M1 mean model):
# hydrosphere of Vance et al. (2018) Table 5 at T_b = 265 K (70 km ice Ih, 361 km ocean),
# densities: ice 930, ocean 1125, HP ice 1340 (Vance et al. 2014), mantle 3325 (A1 mean), core 7203 (Vance et al. 2018 Table 5)
theo_A1 = {"D_shell": 70e3, "R_hp": R - 70e3 - 361e3,
           "rho_ice": 930.0, "rho_ocean": 1125.0, "rho_hp": 1340.0, "rho_mantle": 3325.0, "rho_core": 7203.0}


# each parameter: a list of changes to the reference dict (one run per change)
parameters = {
    # 30 km minimum: below that the 20 km lid leaves no ductile ice. Max 150 km: Juno MWR (Brown et al. 2023)
    "ice shell thickness 30-150 km": [{"D_shell": v} for v in np.arange(30e3, 150e3 + 1, 10e3)],
    "ice rigidity 1-10 GPa": [{"mu_ice": v} for v in np.logspace(9, 10, 9)],                  # J-O (2016) Table 2
    "ductile-ice viscosity 1e13-1e17": [{"eta_ductile": v} for v in np.logspace(13, 17, 9)],  # J-O; Kamata (2016)
    "ice density 900-1000": [{"rho_ice": v} for v in np.arange(900.0, 1001.0, 25.0)],         # J-O (2016) Table 2
    "ocean density 1000-1200": [{"rho_ocean": v} for v in np.arange(1000.0, 1201.0, 25.0)],   # J-O (2016) Table 2
    # ocean thickness at fixed shell: HP-ice top moved, ocean 334-184 km (Matteo's A1 used 2284 and 2315 km).
    # tests the claim behind keeping the HP-ice top fixed when the shell thickens (Nimmo et al. 2026)
    "ocean thickness 184-334 km": [{"R_hp": v} for v in np.arange(2200e3, 2350e3 + 1, 25e3)],
    "HP-ice viscosity 1e12-1e17": [{"eta_hp": v} for v in np.logspace(12, 17, 11)],           # Kamata (2016) Table 1
    "mantle rigidity 40-100 GPa": [{"mu_mantle": v} for v in np.linspace(40e9, 100e9, 7)],  # J-O (2016) text, Sohl et al. (2002)
    # mantle density moves both deep radii (core ~600 -> ~130 km); upper end: no solution above ~3400 (A1),
    # lower end: top of the hydrous PlanetProfile mantle in Theo's A1 (M3 run 2: 3102)
    "mantle density 3100-3400": [{"rho_mantle": v} for v in np.arange(3100.0, 3401.0, 50.0)],
    "core density 5150-8000": [{"rho_core": v} for v in np.linspace(5150.0, 8000.0, 7)],      # FeS to Fe (A1 range)
    "structure: J-O vs Theo's A1": [{}, theo_A1],                                             # {} = the reference
}

# Runs: change one parameter at a time, store the change of each observable from the reference
reference = tidal_observables(ref)
print("reference model: " + ", ".join(f"{obs} = {reference[obs]:.4f}" for obs in observables))

changes_from_ref = {}  # parameter -> array (runs x observables)
for name, changes in parameters.items():
    rows = []
    for change in changes:
        p = ref.copy()
        p.update(change)
        result = tidal_observables(p)
        if result is None:
            print(f"  {name}: no physical solution for {change}, skipped")
            continue
        rows.append([result[obs] - reference[obs] for obs in observables])
    changes_from_ref[name] = np.array(rows)

# table: smallest and largest change of each observable over its sweep, absolute and in units of the JUICE error
print(f"\n{'parameter':32s}" + "".join(f"{obs + ' change (in sigma)':>40s}" for obs in observables))
for name, d in changes_from_ref.items():
    line = f"{name:32s}"
    for j, obs in enumerate(observables):
        lo, hi = d[:, j].min(), d[:, j].max()
        cell = f"{lo:+.4f} .. {hi:+.4f} ({lo / sigma[obs]:+.1f} .. {hi / sigma[obs]:+.1f})"
        line += f"{cell:>40s}"
    print(line)


# Tornado figure: one bar per parameter, from its smallest to its largest change over the sweep
# (min/max over all swept values, not the values at the two range ends), in units of sigma.
# Same order in all panels: from the surface down, as in the parameters dict.
order = list(changes_from_ref)[::-1]  # reversed: barh draws the first entry at the bottom
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for j, (ax, obs) in enumerate(zip(axes, observables)):
    lo = np.array([changes_from_ref[name][:, j].min() for name in order]) / sigma[obs]
    hi = np.array([changes_from_ref[name][:, j].max() for name in order]) / sigma[obs]
    ax.barh(order, hi - lo, left=lo, color="tab:blue")
    ax.axvspan(-1, 1, color="0.85", zorder=0)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xscale("symlog", linthresh=1)
    ax.set(title=f"{obs}  (reference {reference[obs]:.4f})",
           xlabel=f"min/max change over sweep [units of sigma = {sigma[obs]:.2g}]")
plt.tight_layout()
fig.savefig("figures/p1b_sensitivity_tornado.png", dpi=200)
plt.show()