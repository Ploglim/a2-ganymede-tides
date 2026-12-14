"""Part 2b: report figures, made from the saved runs (results/p2b_<run>.npz) of p2b_evolution.py.

How to run (from the Code folder), after the runs:
    python p2b_evolution.py <run>      for run in ref, ref_grid40, episode, runB, runA, runC, runD, run1
    python p2b_figures.py              takes a few seconds

Figures
    figures/p2b_i_reference.png         2b i:   temperature of the outer layers, shell and ocean, heat sources
    figures/p2b_ii_sensitivity.png      2b ii:  ocean and shell thickness of all runs without tides
    figures/p2b_iii_tidal_response.png  2b iii: shell, k2 and the difference made by the eccentricity episode
    figures/p2b_grid_check.png          verification: reference run with 20 and 40 grid points
Printed: the tidal response at the three epochs of 2b iii, against JUICE's expected errors.
"""
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

from ganymede import G, M, R
from p1b_model import ref, sigma   # Part 1b shell, and JUICE's expected 1-sigma errors (Cappuccio et al. 2020)

GYR = u.Gyr.to(u.s)   # [s] 1 Gyr
EPOCHS = [3.5, 4.0, 4.5687]   # [Gyr] 2b iii: during the episode, 0.25 Gyr after it, today
JUICE_MWR = (101 - 27, 101 + 27)   # [km] most likely conductive-layer thickness from Juno MWR (Brown et al. 2023)

# Thickest shell that can still be ice Ih: its base reaches the ice Ih-III-liquid triple point, 208.566 MPa
# (IAPWS R14-08). Hydrostatic pressure p = rho_ice g D with surface gravity g = G M / R^2. Check: this gives 104.7 MPa
# for the 78.4 km shell of run B, where p2b_evolution.py prints 106 MPa, so the limit is good to ~1 %.
D_IH_MAX = 208.566e6 / (ref["rho_ice"] * G * M / R**2)   # [m] ~156 km


def load(run):
    """The saved results of one run of p2b_evolution.py, as a dict of arrays."""
    return dict(np.load(f"results/p2b_{run}.npz"))


ref_run = load("ref")
ep = load("episode")
grid40 = load("ref_grid40")
no_tides = {name: load(name) for name in ["run1", "runA", "runB", "runC", "runD"]}
t_ep = ep["T_episode"] / GYR   # [Gyr] start and end of the eccentricity episode


####
# 2b i: the reference run
####

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.5))

# Temperature of the outer layers (HP ice, ocean, shell) in time and radius. The mantle (up to 2000 K) is left out,
# so that the colour scale can show the 110-350 K of the ice. The saved profiles use a radius grid that follows the
# (slowly shrinking) body, so first interpolate them on one grid
r_fix = np.linspace(ref_run["R_rock"], ref_run["radius"].max(), 300)   # [m] top of the rock to the surface
T_fix = np.array([np.interp(r_fix, r, T, right=np.nan) for r, T in zip(ref_run["radius"], ref_run["temperature"])])
mesh = ax1.pcolormesh(ref_run["t_map"] / GYR, r_fix / 1e3, T_fix.T, shading="nearest", cmap="inferno",
                      vmin=100, vmax=350)
fig.colorbar(mesh, ax=ax1, label="temperature (K)", extend="max")
t = ref_run["t"] / GYR
r_ocean = (ref_run["R_hp"] + ref_run["D_ocean"]) / 1e3   # [km] top of the ocean
r_surface = r_ocean + ref_run["D_shell"] / 1e3   # [km]
ax1.axhline(ref_run["R_hp"] / 1e3, color="cyan", lw=0.8)
ax1.plot(t, r_ocean, color="cyan", lw=0.8)
ax1.plot(t, r_surface, color="cyan", lw=0.8)
ax1.text(0.1, (ref_run["R_rock"] + ref_run["R_hp"]) / 2e3, "HP ice", color="cyan", fontsize=8)
ax1.text(0.1, (ref_run["R_hp"] / 1e3 + r_ocean[0]) / 2, "ocean", color="cyan", fontsize=8)
ax1.text(4.4, r_surface[-1] - 0.5 * ref_run["D_shell"][-1] / 1e3, "ice shell", color="cyan", fontsize=8,
         ha="right", va="center")
ax1.set(xlabel="time (Gyr)", ylabel="radius (km)", title="(a) temperature of the outer layers")

# Thickness of shell and ocean, against Part 1b and Juno
ax2.plot(t, ref_run["D_shell"] / 1e3, label="ice shell")
ax2.plot(t, ref_run["D_ocean"] / 1e3, label="ocean")
ax2.axhline(ref["D_shell"] / 1e3, color="0.5", ls=":", label="Part 1b shell (97.2 km)")
ax2.axhspan(*JUICE_MWR, color="0.85", label="Juno MWR, 101 ± 27 km")
ax2.axvline(ref_run["t_shell_convects"] / GYR, color="0.5", ls="--", lw=0.8, label="shell convects")
ax2.set(xlabel="time (Gyr)", ylabel="thickness (km)", title="(b) shell and ocean")
ax2.legend(fontsize=8)

# Heat sources: radiogenic heating against tidal heating at today's eccentricity. The tidal heating jumps when the
# shell starts to convect: its warm, soft interior dissipates more
ax3.semilogy(ref_run["t_map"] / GYR, ref_run["radiogenic_heating"], "k", label="radiogenic")
ax3.semilogy(ref_run["t_map"] / GYR, ref_run["tidal_heating_k2"], "C1", label="tidal, e = 0.0013")
ax3.axvline(ref_run["t_shell_convects"] / GYR, color="0.5", ls="--", lw=0.8, label="shell convects")
ax3.set(xlabel="time (Gyr)", ylabel="heating (W)", title="(c) heat sources")
ax3.legend(fontsize=8)
plt.tight_layout()
plt.savefig("figures/p2b_i_reference.png", dpi=200)


####
# 2b ii: runs without tides (ice viscosity, shell convection, mantle start)
####

labels = {"run1": "run 1: mantle 300 K, η₀ = 1e14", "runA": "A: η₀ = 1e14", "runB": "B: η₀ = 1e15 (reference)",
          "runC": "C: η₀ = 1e16", "runD": "D: η₀ = 1e14, no convection"}
styles = {"run1": "C3", "runA": "C1", "runB": "k", "runC": "C0", "runD": "C2--"}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
for name, run in no_tides.items():
    ax1.plot(run["t"] / GYR, run["D_ocean"] / 1e3, styles[name], label=labels[name])
    has_ocean = run["D_ocean"] > 0   # once the ocean is gone, the "shell" is the whole frozen hydrosphere
    ax2.plot(run["t"][has_ocean] / GYR, run["D_shell"][has_ocean] / 1e3, styles[name])
ax2.axhspan(*JUICE_MWR, color="0.85", label="Juno MWR, 101 ± 27 km")
ax2.axhline(ref["D_shell"] / 1e3, color="0.5", ls=":", label="Part 1b shell (97.2 km)")
ax2.axhline(D_IH_MAX / 1e3, color="0.3", ls="-.", lw=0.8, label="no ice Ih below (208.6 MPa)")
ax2.set_ylim(0, 1.1 * D_IH_MAX / 1e3)   # thicker "shells" of runs 1 and A only mean the ocean is freezing away
ax1.set(xlabel="time (Gyr)", ylabel="ocean thickness (km)", title="(a) ocean")
ax2.set(xlabel="time (Gyr)", ylabel="shell thickness (km)", title="(b) ice shell, while the ocean exists")
ax1.legend(fontsize=8)
ax2.legend(fontsize=8, loc="upper left")
plt.tight_layout()
plt.savefig("figures/p2b_ii_sensitivity.png", dpi=200)


####
# 2b iii: does the eccentricity episode show in today's tidal response?
####

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.5))
for ax in (ax1, ax2, ax3):
    ax.axvspan(*t_ep, color="0.9", label="episode" if ax is ax1 else None)
    for epoch in EPOCHS:
        ax.axvline(epoch, color="0.5", ls=":", lw=0.8,
                   label="epochs of 2b iii" if ax is ax1 and epoch == EPOCHS[0] else None)

ax1.plot(ref_run["t"] / GYR, ref_run["D_shell"] / 1e3, "k", label="reference, e = 0.0013")
ax1.plot(ep["t"] / GYR, ep["D_shell"] / 1e3, "C3", label=f"episode, e = {float(ep['E_episode'])}")
ax1.set(xlabel="time (Gyr)", ylabel="shell thickness (km)", title="(a) ice shell")
ax1.legend(fontsize=8)

ax2.plot(ref_run["t_map"] / GYR, ref_run["k2_real"], "k", label="reference")
ax2.plot(ep["t_map"] / GYR, ep["k2_real"], "C3", label="episode")
ax2.set(xlabel="time (Gyr)", ylabel="Re(k2)", title="(b) Re(k2)")
ax2.legend(fontsize=8)

# Difference between the two runs, against JUICE's 1-sigma errors (both runs saved on the same t_map)
d_re = np.abs(ep["k2_real"] - ref_run["k2_real"])
d_im = np.abs(ep["k2_imag"] - ref_run["k2_imag"])
ax3.semilogy(ref_run["t_map"] / GYR, d_re, "C0", label="|ΔRe(k2)|")
ax3.semilogy(ref_run["t_map"] / GYR, d_im, "C1", label="|ΔIm(k2)|")
ax3.axhline(sigma["Re(k2)"], color="C0", ls="--", lw=0.8, label="JUICE σ, Re(k2)")
ax3.axhline(sigma["-Im(k2)"], color="C1", ls="--", lw=0.8, label="JUICE σ, Im(k2)")
ax3.set_ylim(1e-6, 1)
ax3.set(xlabel="time (Gyr)", ylabel="|episode − reference|", title="(c) difference in k2")
ax3.legend(fontsize=8, loc="upper left", ncol=2)
plt.tight_layout()
plt.savefig("figures/p2b_iii_tidal_response.png", dpi=200)

# Tidal response at the epochs
print("2b iii: tidal response at the epochs (reference / episode, difference in JUICE sigmas)")
for epoch in EPOCHS:
    i = np.argmin(np.abs(ref_run["t_map"] / GYR - epoch))   # nearest saved time
    shell_ref = np.interp(epoch * GYR, ref_run["t"], ref_run["D_shell"]) / 1e3
    shell_ep = np.interp(epoch * GYR, ep["t"], ep["D_shell"]) / 1e3
    print(f"  {ref_run['t_map'][i] / GYR:.3f} Gyr: shell {shell_ref:.1f} / {shell_ep:.1f} km; "
          f"Re(k2) {ref_run['k2_real'][i]:.4f} / {ep['k2_real'][i]:.4f} ({d_re[i] / sigma['Re(k2)']:.1f} sigma); "
          f"-Im(k2) {-ref_run['k2_imag'][i]:.2e} / {-ep['k2_imag'][i]:.2e} ({d_im[i] / sigma['-Im(k2)']:.1f} sigma)")


####
# Verification: grid convergence of the reference run (20 vs 40 grid points per conductive layer)
####

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(ref_run["t"] / GYR, ref_run["D_shell"] / 1e3, "k", label="20 grid points")
ax1.plot(grid40["t"] / GYR, grid40["D_shell"] / 1e3, "C1--", label="40 grid points")
ax1.set(xlabel="time (Gyr)", ylabel="shell thickness (km)", title="(a) ice shell")
ax1.legend()
ax2.semilogy(ref_run["t_map"] / GYR, np.abs(grid40["k2_real"] - ref_run["k2_real"]) + 1e-12, "C0")
ax2.axhline(sigma["Re(k2)"], color="C0", ls="--", lw=0.8, label="JUICE σ, Re(k2)")
ax2.set_ylim(1e-9, 1e-1)
ax2.set(xlabel="time (Gyr)", ylabel="|ΔRe(k2)|, 40 − 20 points", title="(b) difference in Re(k2)")
ax2.legend()
plt.tight_layout()
plt.savefig("figures/p2b_grid_check.png", dpi=200)
print(f"grid check: shell today {ref_run['D_shell'][-1] / 1e3:.2f} km (20 points), "
      f"{grid40['D_shell'][-1] / 1e3:.2f} km (40 points)")
print(f"thickest ice-Ih shell (base at 208.6 MPa): {D_IH_MAX / 1e3:.0f} km")
