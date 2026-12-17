"""Part 2b ii: what controls the evolution. One figure from the saved runs of p2b_evolution_Theo.py.

How to run (from the Code folder), after the runs:
    python run_p2b_Theo.py grid --max 2       the 35 grid_* runs (ice viscosity x mantle start, no tides), ~20 min
    python p2b_grid_Theo.py                   takes a few seconds (the runner calls it at the end)
The one-at-a-time runs (run_*) of panel (a) come from: python run_p2b_Theo.py all

Figure
    figures/p2bT_ii_controls.png
        (a) today's ice shell of every one-at-a-time run minus the reference (run_ref_itdes), largest first;
            hatched: the end state is not Ganymede (shell base beyond ice Ih, or radius > 2 sigma from the observed)
        (b) today's ice shell over the grid of ice viscosity at the melting point x initial mantle temperature,
            with the radius of the observed Ganymede (+-2 sigma) and whether the shell convects today
Printed: the grid as a table (shell, ocean, radius in sigma, convecting, flags).
"""
import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np

from ganymede import G, M, R, sigma_R   # observed mass, radius and its 1-sigma error (ganymede.py)
from p1b_model import ref               # Part 1b densities (ice shell: rho_ice)

REFERENCE = "run_ref_itdes"   # reference run with tides (dry olivine mantle from 1600 K, ice 1e14 Pa s)
NO_TIDES = "run_ref"          # the same without tides
P_IH_MAX = 208.566e6          # [Pa] ice Ih-III-liquid triple point (IAPWS R14-08): no ice Ih at higher pressure

# One-at-a-time runs of panel (a), with their labels. Left out: the frozen start (its end state is an artefact of
# the lumped HP ice, radius -19 sigma) and the eccentricity episodes (history, part of 2b iii)
ONE_AT_A_TIME = {
    "run_ice_viscosity_1": "ice η₀ = 1e13 Pa s", "run_ice_viscosity_3": "ice η₀ = 1e15 Pa s",
    "run_iceviscosity_2": "ice η₀ = 1e16 Pa s",
    "run_cold_mantle": "mantle starts at 300 K", "run_kimura_mantle": "mantle: Kimura linear profile",
    "run_hot_mantle": "mantle starts at 2000 K", "run_wet_mantle": "wet olivine mantle",
    "run_elastic_mantle": "elastic mantle for tides",
    "run_hp_up": "HP-ice top +50 km", "run_hp_down": "HP-ice top −50 km",
    "run_salty_ocean": "salty ocean, 1200 kg/m³",
    NO_TIDES: "no tides",
}


def load(name):
    """Saved results of one run, or None if it has not been made yet."""
    path = f"results/p2bT_{name}.npz"
    if not os.path.exists(path):
        print(f"  (skipped: {path} not found)")
        return None
    return dict(np.load(path, allow_pickle=False))


def radius_today(run):
    """Radius today [m]: top of the HP ice + ocean + ice shell."""
    return float(run["R_hp"]) + run["D_ocean"][-1] + run["D_shell"][-1]


def shell_base_pressure(run):
    """Hydrostatic pressure [Pa] at the base of today's ice shell: p = int rho_ice g(r) dr, g(r) = G M(r) / r^2,
    M(r) = the whole body minus the ice above r (same values as check 3 of the evolution script)."""
    R_top = radius_today(run)
    r = np.linspace(R_top - run["D_shell"][-1], R_top, 400)                  # [m] through the shell
    M_r = M - ref["rho_ice"] * 4 / 3 * np.pi * (R_top**3 - r**3)            # [kg] mass below r
    return ref["rho_ice"] * np.trapezoid(G * M_r / r**2, r)


def sigma_radius(run):
    """Today's radius minus the observed one, in units of its 1-sigma error."""
    return (radius_today(run) - R) / sigma_R


def flag(run):
    """Why a run's end state is not Ganymede: '' if fine."""
    notes = []
    if run["D_ocean"][-1] <= 0:
        notes.append("ocean frozen")
    if shell_base_pressure(run) > P_IH_MAX:
        notes.append("beyond ice Ih")
    if abs(sigma_radius(run)) > 2:
        notes.append(f"R {sigma_radius(run):+.1f}σ")
    return ", ".join(notes)


def convection_onset(run):
    """Time [Gyr] the convecting layer appears in the ice shell (NaN: never). With conductive_below_critical the layer
    is kept once it exists (Nu >= 1), so it is still there today. A layer that appears only late (after ~3 Gyr) is
    close to critical today and carries little more heat than conduction."""
    return float(run["t_shell_convects"]) / 3.15576e16


def convects_today(run):
    """True if the ice shell has a convecting layer today (also when it was there from t = 0, which is not an event)."""
    return np.isfinite(convection_onset(run)) and run["D_ocean"][-1] > 0


os.makedirs("figures", exist_ok=True)
ref_run = load(REFERENCE)
if ref_run is None:
    raise SystemExit(f"the reference run is needed: python p2b_evolution_Theo.py {REFERENCE}")
D_ref = ref_run["D_shell"][-1] / 1e3   # [km]

# Grid runs, found from their file names: results/p2bT_grid_eta<m>e<exp>_T<T0>.npz
grid = {}   # (eta0 [Pa s], T0 [K]) -> run
for path in glob.glob("results/p2bT_grid_eta*_T*.npz"):
    m, exponent, T0 = re.search(r"grid_eta(\d+)e(\d+)_T(\d+)\.npz$", path.replace("\\", "/")).groups()
    grid[(int(m) * 10.0**int(exponent), float(T0))] = dict(np.load(path, allow_pickle=False))
etas = sorted({key[0] for key in grid})
T0s = sorted({key[1] for key in grid})
print(f"grid: {len(grid)} runs, {len(etas)} ice viscosities x {len(T0s)} mantle temperatures")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1, 1.15]},
                               constrained_layout=True)

####
# (a) One at a time: today's shell minus the reference, largest change on top
####

bars = []   # (label, change in shell [km], flag)
for name, label in ONE_AT_A_TIME.items():
    run = load(name)
    if run is not None:
        bars.append((label, run["D_shell"][-1] / 1e3 - D_ref, flag(run)))
bars.sort(key=lambda bar: abs(bar[1]))   # smallest first: barh draws from the bottom
y = np.arange(len(bars))
for yi, (label, dD, note) in zip(y, bars):
    ax1.barh(yi, dD, color="0.45" if not note else "white", edgecolor="0.25", hatch="//" if note else None)
    ax1.text(dD + (1.5 if dD >= 0 else -1.5), yi, f"{dD:+.1f} km" + (f"  [{note}]" if note else ""),
             va="center", ha="left" if dD >= 0 else "right", fontsize=8)
ax1.axvline(0, color="k", lw=0.8)
ax1.set_yticks(y, [bar[0] for bar in bars])
span = max(abs(bar[1]) for bar in bars)
ax1.set_xlim(-1.9 * span, 2.6 * span)   # room for the value labels (the flags are on the right)
ax1.set(xlabel=f"today's ice shell − reference ({D_ref:.1f} km)  [km]",
        title="(a) one parameter at a time (with tides)")

####
# (b) Grid: ice viscosity x initial mantle temperature (no tides)
####

if grid:
    x = np.log10(etas)
    D = np.array([[grid[(eta, T0)]["D_shell"][-1] / 1e3 if (eta, T0) in grid else np.nan for eta in etas]
                  for T0 in T0s])   # [km], rows: T0, columns: eta0
    n_sig = np.array([[sigma_radius(grid[(eta, T0)]) if (eta, T0) in grid else np.nan for eta in etas]
                      for T0 in T0s])
    mesh = ax2.pcolormesh(x, T0s, D, shading="nearest", cmap="viridis")
    fig.colorbar(mesh, ax=ax2, label="today's ice shell (km), no tides")
    # Radius of the observed Ganymede: inside the white contours the model radius is within 2 sigma
    contours = ax2.contour(x, T0s, n_sig, levels=[-2, 2], colors="white", linewidths=1.5, linestyles=["--", "-"])
    ax2.clabel(contours, fmt={-2: "R −2σ", 2: "R +2σ"}, fontsize=8)
    for (eta, T0), run in grid.items():
        xi = np.log10(eta)
        # white: convecting layer from early on (< 1 Gyr); grey: only late (close to critical today); open: never
        fill = "none" if not convects_today(run) else ("white" if convection_onset(run) < 1.0 else "0.6")
        bad = shell_base_pressure(run) > P_IH_MAX or run["D_ocean"][-1] <= 0
        ax2.plot(xi, T0, "o", ms=7, mfc=fill, mec="red" if bad else "white", mew=1.5)
        ax2.text(xi, T0 + 35, f"{run['D_shell'][-1] / 1e3:.0f}", ha="center", va="bottom", fontsize=7,
                 color="white")
    ax2.plot(np.log10(1e14), 1600, "*", ms=16, mfc="none", mec="orange", mew=1.5)   # the reference
    ax2.set_xticks(x, [f"{eta:.0e}".replace("e+", "e") for eta in etas])
    ax2.set(xlabel="ice viscosity at the melting point η₀ (Pa s)", ylabel="initial mantle temperature (K)",
            title="(b) ice viscosity × mantle start (no tides)")
    # in the caption: white dot = shell convects from < 1 Gyr, grey = only from > 1 Gyr (weak today), open = conducts,
    # red edge = ocean frozen or shell base beyond ice Ih, star = reference, white lines = radius within 2 sigma

plt.savefig("figures/p2bT_ii_controls.png", dpi=200)

# The grid as a table
print(f"\n  {'eta0':>7s} {'T0':>6s}  {'shell':>7s} {'ocean':>7s} {'R':>7s}  convects from  flag")
for eta in etas:
    for T0 in T0s:
        if (eta, T0) not in grid:
            continue
        run = grid[(eta, T0)]
        print(f"  {eta:7.0e} {T0:6.0f}  {run['D_shell'][-1] / 1e3:5.1f} km {run['D_ocean'][-1] / 1e3:5.1f} km "
              f"{sigma_radius(run):+5.1f} σ  "
              f"{f'{convection_onset(run):5.2f} Gyr' if convects_today(run) else '  never  ':13s}  {flag(run)}")
