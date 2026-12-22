import copy
from email.policy import default
import os
import re
import time
import warnings

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

from delftide.core import (IntegrationHandler, InteriorModel, OrbitalModel, PlanetaryObject,
                           PlanetarySystem, TidalModel)
from delftide.interior import (ArrheniusViscosity, CI_chondrite_Bagheri, ConductiveLayer,
                               FixedTemperatureBoundary, FluxBoundary, LayeredInteriorModel, Material,
                               MaterialProperty, MaxwellRheology, RadioactiveSpecies, ice_Ih, make_mixture_material, water_properties)
from delftide.orbital import FrozenOrbit, PrescribedOrbit
from delftide.tidal import MatrixPropagatorIncompressible
from delftide.utility import PlanetaryPlotter, SystemDiagnosticsExtractor
from delftide.interior.materials.radioactive_species import RadioIsotope

# figure style of the report: sizes are as printed (6.5 in wide), as in the 1b and 2b scripts
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.titlelocation": "left",
                     "legend.fontsize": 7, "lines.linewidth": 1.3})


GYR = u.Gyr.to(u.s)
os.makedirs("figures", exist_ok=True)
from ganymede import G, M, R, rho_mean, n, mu_ice, mu_mantle, MoI, T_surf, a, e, R_jup, M_jup 

# --- 2a(i) verification material: constant properties of the mixture at T_REF ---

rock = copy.deepcopy(CI_chondrite_Bagheri)
# heat sources: U, Th and K at CI abundances
rock["radioactive_species"] = RadioactiveSpecies.from_default_species("CI")
rho_rock = rock["density"].function()

# Ice Ih: k = 566.8/T, density 920 kg/m3, melts at 273 K
ice = copy.deepcopy(ice_Ih)
rho_ice = ice["density"].function()

# Liquid water: density 1000 kg/m3, melts at 273.15 K (DelfTIDE water_properties)
water = copy.deepcopy(water_properties)
# DelfTIDE default L = 284 kJ/kg; we use it despite the standard latent heat of fusion of ice
# at 273.15 K is 333.5 kJ/kg (e.g. Feistel & Wagner 2006, also used in the DelfTIDE Miranda example)
#water["latent_heat_fusion"] = MaterialProperty.from_constant_value(333.5e3)

# rock mass fraction from the densities (volumes add)
V_ROCK = (rho_mean - rho_ice) / (rho_rock - rho_ice)
W_ROCK = V_ROCK * rho_rock / rho_mean
print(f"rock: {V_ROCK:.3f} by volume, {W_ROCK:.3f} by mass")


mixture = make_mixture_material(rock, ice, water, W_ROCK)
# viscosity of the ice-rock mixture: ice matrix stiffened by rigid rock grains
# eta_mix = eta_ice / (1 - phi/phi_CPL)^beta  (Nagel et al. 2004; Bennacer et al. 2025)
PHI_CPL = 0.74                                   # close-packing limit of the rock grains
BETA = 2.0                                       # empirical exponent, range 1.55-2.5 (Nagel et al. 2004)
f_rock = (1 - V_ROCK / PHI_CPL) ** BETA          # stiffening factor (< 1), V_ROCK = rock volume fraction
mixture["viscosity"] = ArrheniusViscosity(eta0=1e14 / f_rock, l_a=25, T0=273.0, eta_max=1e30)
print(f"f_rock = {f_rock:.3f}: the mixture is {1 / f_rock:.1f} times more viscous than pure ice")
# shear modulus of the ice-rock mixture: Hashin-Shtrikman lower bound (ice matrix, stiff rock inclusions)
MU_ICE, K_ICE = 3.3e9, 8.9e9        # ice Ih shear and bulk modulus [Pa]
MU_ROCK = 38e9                      # hydrated rock (antigorite) shear modulus [Pa]
phi_ice = 1 - V_ROCK                # ice volume fraction
mu_mix = MU_ICE + V_ROCK / (1 / (MU_ROCK - MU_ICE)
                            + 6 * (K_ICE + 2 * MU_ICE) * phi_ice / (5 * MU_ICE * (3 * K_ICE + 4 * MU_ICE)))
mixture["elastic_shear_modulus"] = MaterialProperty.from_constant_value(mu_mix)
print(f"mu_mix = {mu_mix / 1e9:.2f} GPa ({mu_mix / MU_ICE:.1f} x ice)")
mixture["complex_shear_modulus"] = MaxwellRheology()


T_REF = 200.0  # [K] reference temperature, between T_surf and melting

# Compute reference properties of the mixture at T_REF
k_ref = mixture["thermal_conductivity"].function(T_REF)    # [W/m/K]
cp_ref = mixture["specific_heat"].function(T_REF)          # [J/kg/K]
kappa_ref = k_ref / (rho_mean * cp_ref)                     # [m^2/s]
tau = R**2 / kappa_ref                                  # [s] conduction time R^2/kappa

# constant H: radiogenic heating of the mixture today (t = 4.5 Gyr)
H_ref = mixture["radioactive_species"].get_total_volumetric_heating_rate(4.5 * GYR, rho_mean)  # [W/m^3]

# an "eternal" isotope (half-life 1e30 yr) that releases H_ref / rho_ref W per kg
constant = RadioIsotope(name="constant H", half_life_yr=1e30, initial_isotope_fraction=1.0,
                       initial_time_yr=0.0, heat_release=H_ref / rho_mean, elemental_abundance=1.0)

constant_material = Material({
    "density": MaterialProperty.from_constant_value(rho_mean),
    "thermal_conductivity": MaterialProperty.from_constant_value(k_ref),
    "specific_heat": MaterialProperty.from_constant_value(cp_ref),
    "radioactive_species": RadioactiveSpecies([constant]),
})


# initial temperature: end-of-accretion profile of Bennacer et al. (2025), Fig. 3
profile = np.loadtxt("data/ganymede_T_initial_Bennacer2025_fig3.csv", delimiter=",")
r_profile = profile[:, 0] * 1e3      # [km] -> [m]
T_profile = profile[:, 1]            # [K]

def T_initial(r):
    """Initial temperature [K] at radius r [m]; constant beyond the digitised range."""
    return np.interp(r, r_profile, T_profile)

# Numerical Model

def build_system(material, n_grid,T_init=None,tidal_coupling=False, scheme="finite_volume"):
    """One conductive layer from the centre to R: fixed T_surf on top, zero flux at the centre. If T_init is None we use the initial Temperature from the Bennacer et al. (2025) profile
    scheme: 'finite_volume' (default, robust with a non-smooth initial profile) or 'finite_difference' (order 7)."""
    layer = ConductiveLayer(n_grid=n_grid, order=7 if scheme == "finite_difference" else None,
                                scheme=scheme, material=material,
                                top_boundary=FixedTemperatureBoundary(T_surf),
                                bottom_boundary=FluxBoundary())
    layer.thermal_model.set_initial_upper_boundary_radius(R)
    if T_init is None:
        layer.thermal_model.set_initial_temperature_profile(T_initial, r_bottom=0.0)
    else:
        layer.thermal_model.set_uniform_initial_temperature(T_init)
    if tidal_coupling==True:
        Jupiter = PlanetaryObject( 
                  name="planet", radius=R_jup, mass=M_jup,
                  interior_model=InteriorModel(),
                   orbital_model=OrbitalModel(),
                tidal_model=TidalModel(),
                    )
        moon = PlanetaryObject(name="Ganymede",
                               interior_model=LayeredInteriorModel(layers=[layer]),
                               orbital_model=FrozenOrbit(a=a, e=e),
                               tidal_model=MatrixPropagatorIncompressible(  # new
                              max_log_viscosity_change=0.5, true_mu_for_dissipation=True),
                              )
        return PlanetarySystem(bodies=[Jupiter,moon])
    else:
         moon = PlanetaryObject(name="Ganymede",
                               interior_model=LayeredInteriorModel(layers=[layer]),
                               orbital_model=OrbitalModel(check_eccentricity=False),
                               tidal_model=TidalModel()
                               )
         return PlanetarySystem(bodies=[moon])

def integrate(system, t_end, rtol=1e-6, **kwargs):
    """Integrate the system from 0 to t_end [s], print the outcome and return the IntegrationHandler."""
    integ = IntegrationHandler(system, t_span=[0, t_end],
                               method="Radau", rtol=rtol, atol=1e-9, **kwargs)
    print("error:", integ.error)
    print("reached", integ.ode_results[-1].t[-1] / GYR, "Gyr")
    return integ

def extract(integ, t_arr):
    """Ganymede's evolution (temperature, viscosity, tides, ...) at the times t_arr [s]."""
    return SystemDiagnosticsExtractor(system_state=integ.ode_results, t_arr=t_arr,
                                      bodies=["Ganymede"]).extract(n_r_vals=400).bodies["Ganymede"]

#function to compute the surface flux
def surface_flux(integ):
    """Surface heat flux [W/m2] of Ganymede at the end of the run, as the solver computes it."""
    last = integ.ode_results[-1]
    moon = [b for b in last.planetary_system.bodies if b.name == "Ganymede"][0]
    return moon.interior_model.layers[0].thermal_model.compute_top_flux(last.t[-1], last.y[:, -1])

def summary(name, ev, integ):
    """Print the key numbers of one 4.5 Gyr run."""
    t = ev.interior.time / GYR
    T, r = ev.interior.temperature, ev.interior.radius[0]
    T_mean = np.trapezoid(T * r**2, r, axis=1) / (R**3 / 3)            # volume-averaged T [K]
    i_r = [np.abs(r / R - x).argmin() for x in (0, 0.5, 0.9)]           # columns at 0, 0.5, 0.9 R
    j, k = np.unravel_index(T.argmax(), T.shape)                        # hottest point (time, radius)
    hot = (T > 273.15).any(axis=1)                                      # times when some part is above 273 K
    V_hot = np.trapezoid((T[-1] > 273.15) * r**2, r) / (R**3 / 3)       # volume fraction above 273 K at 4.5 Gyr
    d_cold = R - r[np.argmax(T[-1] < 273.15)]                           # thickness of the outer layer below 273 K
    P_tid = ev.tidal.total_heating[-1] if ev.tidal is not None else 0.0
    P_in = ev.interior.total_radiogenic_heating[-1] + P_tid             # heat produced now [W]
    q = surface_flux(integ)
    print(f"\n--- {name} ---")
    print(f"T at 4.5 Gyr: {T[-1, i_r[0]]:.0f} K (centre), {T[-1, i_r[1]]:.0f} K (0.5 R), "
          f"{T[-1, i_r[2]]:.0f} K (0.9 R); volume average {T_mean[-1]:.0f} K")
    print(f"hottest point: {T[j, k]:.0f} K at r = {r[k] / 1e3:.0f} km, t = {t[j]:.2f} Gyr")
    print(f"volume-averaged T is highest at t = {t[T_mean.argmax()]:.2f} Gyr ({T_mean.max():.0f} K); "
          f"T peaks at t = {t[T[:, i_r[1]].argmax()]:.2f} Gyr at 0.5 R and t = {t[T[:, i_r[2]].argmax()]:.2f} Gyr at 0.9 R")
    print(f"T > 273 K first at t = {t[hot.argmax()]:.2f} Gyr; at 4.5 Gyr {V_hot:.0%} of the volume is above 273 K, "
          f"under an outer layer {d_cold / 1e3:.0f} km thick below 273 K")
    print(f"surface heat flux {q * 1e3:.2f} mW/m2: heat out / heat produced = {q * 4 * np.pi * R**2 / P_in:.2f}")
N_TAU = 5  # run length in conduction times R^2/kappa

n_grid=[20,40]

results = {}  

for grid in n_grid:
    results[grid] = integrate(build_system(constant_material, grid,T_init=T_REF, scheme="finite_difference"), N_TAU*tau)



#  Comparison
q_an = H_ref * R / 3                                         # analytical surface flux [W/m2]
t_plot = np.array([0.01, 0.03, 0.1, 0.3, 1.0, N_TAU]) * tau  # times to show [s]

print(f"\nk = {k_ref:.2f} W/m/K, c_p = {cp_ref:.0f} J/kg/K, kappa = {kappa_ref:.2e} m2/s")
print(f"R^2/kappa = {tau / GYR:.0f} Gyr = {tau / (4.5 * GYR):.0f} x 4.5 Gyr")


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.8), layout="constrained")
for grid, integ in results.items():
    # temperature profiles at the times of t_plot, shape (len(t_plot), 400)
    diag = extract(integ, t_plot)
    r_num, T_num = diag.interior.radius, diag.interior.temperature

    # error of the final profile, against the formula on the same radii
    T_an = T_surf + H_ref / (6 * k_ref) * (R**2 - r_num[-1]**2)   
    T_an_centre = T_an[0]                                        
    error = np.abs(T_num[-1] - T_an)                             

    # surface flux as the solver computes it, in the final state
    last = integ.ode_results[-1]
    layer = last.planetary_system.bodies[0].interior_model.layers[0]
    q_num = layer.thermal_model.compute_top_flux(last.t[-1], last.y[:, -1])

    print(f"n_grid = {grid}: T_centre (analytical) = {T_an_centre:.2f} K, T_centre (numerical) = {T_num[-1, 0]:.2f} K, max |T_num - T_an| = {error.max():.2e} K, "
          f"surface flux = {q_num * 1e3:.4f} mW/m2 (relative error {abs(q_num - q_an) / q_an:.1e})")

    if grid == n_grid[0]:  
        for j, t in enumerate(t_plot):
            ax1.plot(T_num[j],r_num[j] / 1e3,  color=plt.cm.viridis(j / len(t_plot)),
                     label=rf"$t = {t / tau:g}\,R^2/\kappa$")
    ax2.plot(error,r_num[-1] / 1e3,  label=f"{grid} grid points")

ax1.plot(T_an, r_num[-1] / 1e3, "k--", label="analytical steady state")
ax1.set(ylabel="radius (km)", xlabel="temperature (K)",
        title=f"(a) temperature, {n_grid[0]} grid points")
fig.legend(*ax1.get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
ax2.set(ylabel="radius (km)", xlabel="absolute error (K)", title=rf"(b) error at $t = {N_TAU}\,R^2/\kappa$")
ax2.legend(frameon=False)
plt.savefig("figures/p2a_verification.png", dpi=300)

t_map_ver = np.linspace(0, N_TAU * tau, 181)           # many times for a smooth map
evolution = extract(results[40], t_map_ver)
fig_map1, axes_map = PlanetaryPlotter.plot_temperature(evolution, time_scale="linear")
plt.savefig("figures/p2a_verification_map1.png", dpi=200)


n_grid=[160,80]

results = {}  

for grid in n_grid:
    results[grid] = integrate(build_system(constant_material, grid,T_init=T_REF, scheme="finite_volume"), N_TAU*tau)



#  Comparison
q_an = H_ref * R / 3                                         # analytical surface flux [W/m2]
t_plot = np.array([0.01, 0.03, 0.1, 0.3, 1.0, N_TAU]) * tau  # times to show [s]

print(f"\nk = {k_ref:.2f} W/m/K, c_p = {cp_ref:.0f} J/kg/K, kappa = {kappa_ref:.2e} m2/s")
print(f"R^2/kappa = {tau / GYR:.0f} Gyr = {tau / (4.5 * GYR):.0f} x 4.5 Gyr")


fig_volume, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
for grid, integ in results.items():
    # temperature profiles at the times of t_plot, shape (len(t_plot), 400)
    diag = extract(integ, t_plot)
    r_num, T_num = diag.interior.radius, diag.interior.temperature

    # error of the final profile, against the formula on the same radii
    T_an = T_surf + H_ref / (6 * k_ref) * (R**2 - r_num[-1]**2)   
    T_an_centre = T_an[0]                                        
    error = np.abs(T_num[-1] - T_an)                             

    # surface flux as the solver computes it, in the final state
    last = integ.ode_results[-1]
    layer = last.planetary_system.bodies[0].interior_model.layers[0]
    q_num = layer.thermal_model.compute_top_flux(last.t[-1], last.y[:, -1])

    print(f"n_grid = {grid}: T_centre (analytical) = {T_an_centre:.2f} K, T_centre (numerical) = {T_num[-1, 0]:.2f} K, max |T_num - T_an| = {error.max():.2e} K, "
          f"surface flux = {q_num * 1e3:.4f} mW/m2 (relative error {abs(q_num - q_an) / q_an:.1e})")

    if grid == n_grid[0]:  
        for j, t in enumerate(t_plot):
            ax1.plot(T_num[j],r_num[j] / 1e3,  color=plt.cm.viridis(j / (len(t_plot) - 1)),
                     label=f"t = {t / tau:g} R²/κ")
    ax2.plot(error,r_num[-1] / 1e3,  label=f"n_grid = {grid}")

ax1.plot(T_an, r_num[-1] / 1e3, "k--", label="analytical steady state")
ax1.set(ylabel="radius (km)", xlabel="temperature (K)",
        title=f"Approach to steady state (n_grid = {n_grid[0]})")
ax1.legend(fontsize=8)
ax2.set(ylabel="radius (km)", xlabel="|T_num − T_an| (K)", title=f"Error at t = {N_TAU} R²/κ")
ax2.legend()
plt.tight_layout()
plt.savefig("figures/p2a_verification_volume.png", dpi=200)

t_map_ver = np.linspace(0, N_TAU * tau, 181)           # many times for a smooth map
evolution = extract(results[80], t_map_ver)
fig_map1, axes_map = PlanetaryPlotter.plot_temperature(evolution, time_scale="linear")
plt.savefig("figures/p2a_verification_volume_map1.png", dpi=200)



# ------Part 2a(ii)------ 

t_map = np.linspace(0, 4.5*GYR, 181)              # output times for all the 2a(ii) runs

# with T_ini=T_Ref without tidal coupling
integ_T_REF = integrate(build_system(mixture, n_grid=80, T_init=T_REF), 4.5*GYR)
evolution_T_REF = extract(integ_T_REF, t_map)

# with T_ini from Bennacer et al. (2025) profile and without tidal coupling
integ_T_prof = integrate(build_system(mixture, n_grid=80), 4.5*GYR)
evolution_T_prof = extract(integ_T_prof, t_map)
# comparing for different grid to study the stability of the solution
fig_grid, axes_grid = plt.subplots(1, 2, figsize=(6.5, 2.7), sharey=True, layout="constrained")
radii = [0, 0.1]                                         # fractions of R
styles = ["-", "--"]                                     # solid = centre, dashed = 0.1 R
for c, grid in enumerate([40, 80, 120, 130]):
    evolution_grid1 = extract(integrate(build_system(mixture, n_grid=grid), 4.5*GYR), t_map)
    T1, r1 = evolution_grid1.interior.temperature, evolution_grid1.interior.radius
    idx1 = [np.abs(r1[0] / R - x).argmin() for x in radii]
    evolution_grid2 = extract(integrate(build_system(mixture, n_grid=grid,scheme="finite_difference"), 4.5*GYR), t_map)
    T2, r2 = evolution_grid2.interior.temperature, evolution_grid2.interior.radius
    idx2 = [np.abs(r2[0] / R - x).argmin() for x in radii]
    for i, x, ls in zip(idx1, radii, styles):
        axes_grid[0].plot(t_map / GYR, T1[:, i], color=f"C{c}", ls=ls, label=f"{grid} points, " + ("centre" if x == 0 else f"{x:g}$R$"))
        axes_grid[1].plot(t_map / GYR, T2[:, i], color=f"C{c}", ls=ls, label=f"{grid} points, " + ("centre" if x == 0 else f"{x:g}$R$"))
    print(f"n_grid = {grid}: T(4.5 Gyr) = {T1[-1, idx1[0]]:.0f} K at the centre, {T1[-1, idx1[1]]:.0f} K at 0.1 R")
axes_grid[0].set(xlabel="time (Gyr)", ylabel="temperature (K)", title="(a) finite volume")
axes_grid[1].set(xlabel="time (Gyr)", title="(b) finite difference (order 7)")
fig_grid.legend(*axes_grid[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
plt.savefig("figures/p2a_grid_convergence.png", dpi=300)

# with T_ini from Bennacer et al. (2025) profile and with tidal heating coupling to Jupiter
integ_tidal = integrate(build_system(mixture, n_grid=80, tidal_coupling=True), 4.5*GYR,
                        rtol=1e-4, max_step=0.05 * GYR)
evolution_tidal = extract(integ_tidal, t_map)

t = t_map / GYR                                    # time axis in Gyr for the plots

# ---- Comparison of the three runs ----
runs = {"uniform start": (evolution_T_REF, integ_T_REF),
        "Bennacer": (evolution_T_prof, integ_T_prof),
        "Bennacer + tides": (evolution_tidal, integ_tidal)}

# temperature maps side by side, with one shared colour scale
fig_maps, axes_maps = PlanetaryPlotter.plot_temperature([ev for ev, _ in runs.values()], time_scale="linear",
                                                        figure_size=(15, 5), ax_title=list(runs))
plt.savefig("figures/p2a_evolution_maps.png", dpi=200)

# T in time at three radii, and the final profile
fig_cmp, (ax6, ax7) = plt.subplots(1, 2, figsize=(6.5, 2.9), layout="constrained")
radii = [0, 0.5, 0.9]
styles = ["-", "--", ":"]
for c, (name, (ev, integ)) in enumerate(runs.items()):
    T, r = ev.interior.temperature, ev.interior.radius[0]
    for x, ls in zip(radii, styles):
        ax6.plot(t, T[:, np.abs(r / R - x).argmin()], color=f"C{c}", ls=ls, label=f"{name}, " + ("centre" if x == 0 else f"{x:g}$R$"))
    ax7.plot(T[-1], r / 1e3, color=f"C{c}", label=name)
    summary(name, ev, integ)
ax6.axhline(273.15, color="0.5", lw=0.8)
ax6.set(xlabel="time (Gyr)", ylabel="temperature (K)", title="(a) at fixed radius")
fig_cmp.legend(*ax6.get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
ax7.axvline(273.15, color="0.5", lw=0.8)
ax7.set(xlabel="temperature (K)", ylabel="radius (km)", title="(b) at 4.5 Gyr")   # same colours as (a)
plt.savefig("figures/p2a_comparison.png", dpi=300)

# ---- Tidal heating: how large and what it does ----
P_tid = evolution_tidal.tidal.total_heating
P_rad = evolution_tidal.interior.total_radiogenic_heating
j = P_tid.argmax()
dT = evolution_tidal.interior.temperature - evolution_T_prof.interior.temperature     # effect of the tides
jt, kt = np.unravel_index(np.abs(dT).argmax(), dT.shape)
r_t = evolution_tidal.interior.radius[0]
print(f"\ntidal heating: peak {P_tid[j]:.2e} W at t = {t[j]:.2f} Gyr ({P_tid[j] / P_rad[j]:.0%} of radiogenic), "
      f"at 4.5 Gyr {P_tid[-1]:.2e} W ({P_tid[-1] / P_rad[-1]:.1%} of radiogenic)")
print(f"tidal energy over 4.5 Gyr = {np.trapezoid(P_tid, t_map) / np.trapezoid(P_rad, t_map):.1%} of the radiogenic energy")
print(f"tides change T by at most {dT[jt, kt]:+.0f} K (t = {t[jt]:.2f} Gyr, r = {r_t[kt] / 1e3:.0f} km); "
      f"at 4.5 Gyr by at most {np.abs(dT[-1]).max():.0f} K")

t = t_map / GYR
T, eta, r = evolution_tidal.interior.temperature, evolution_tidal.interior.viscosity, evolution_tidal.interior.radius
radii = [0.1, 0.5, 0.9]                                    # fractions of R
idx = [np.abs(r[0] / R - x).argmin() for x in radii]       # closest grid column to each

fig_fb, axes = plt.subplots(1, 3, figsize=(6.5, 2.6), layout="constrained")
for i, x in zip(idx, radii):
#    axes[0].plot(t, T[:, i], label=f"r = {x:g} R")
    axes[0].semilogy(t, eta[:, i], label=f"$r = {x:g}R$")
#axes[0].axhline(273.15, color="0.5", ls=":", label="ice melting")
#axes[0].set(ylabel="T (K)")
axes[0].axhline(mu_mix / n, color="0.5", ls=":", label=r"$\eta = \mu/\omega$")      # Maxwell time = tidal period
axes[0].set(ylabel="viscosity (Pa s)", title="(a) viscosity")
axes[1].semilogy(t, evolution_tidal.tidal.total_heating, "C1", label="tidal")
axes[1].semilogy(t, evolution_tidal.interior.total_radiogenic_heating, "k", label="radiogenic")
axes[1].semilogy(t, evolution_tidal.tidal.total_heating + evolution_tidal.interior.total_radiogenic_heating, "C2--", label="total")
axes[1].set(ylabel="heating (W)", title="(b) heating")
axes[2].semilogy(t, -evolution_tidal.tidal.k2_imag, "C3", label="−Im($k_2$)")
ax_re = axes[2].twinx()                                    # second y-axis for Re(k2)
ax_re.plot(t, evolution_tidal.tidal.k2_real, "C0--", label="Re($k_2$)")
ax_re.set_ylabel("Re($k_2$)", color="C0")
axes[2].set_ylabel("−Im($k_2$)", color="C3")
axes[2].set_yticks([0.02, 0.05, 0.1, 0.2, 0.4], ["0.02", "0.05", "0.1", "0.2", "0.4"])
axes[2].minorticks_off()
axes[2].set_title("(c) tidal response")
for ax in axes:
    ax.set_xlabel("time (Gyr)")
for ax in axes[:2]:
    ax.legend(frameon=False)
plt.savefig("figures/p2a_tidal_feedback.png", dpi=300)


# Varying k to vary R^2/kappa and thus the conduction time tau, to see how the evolution changes with different conduction times.
fig_K_varying, (ax4, ax5) = plt.subplots(1, 2, figsize=(4.2, 2.6), layout="constrained")   # printed next to a table
for k_rock in [0.5, 1.2, 2, 2.4, 5.0]:                       # [W/m/K]; 2.4 = Bagheri et al. (2022)
    rock_k = copy.deepcopy(rock)
    rock_k["thermal_conductivity"] = MaterialProperty.from_constant_value(k_rock)
    mix = make_mixture_material(rock_k, ice, water, W_ROCK)
    integ_k = integrate(build_system(mix, 80, T_init=T_REF), 4.5*GYR)
    evolution_k = extract(integ_k, t_map)
    T = evolution_k.interior.temperature
    r = evolution_k.interior.radius
    i09 = np.abs(r[0] / R - 0.9).argmin()                # column closest to 0.9 R
    ax4.plot(t, T[:, i09], label=rf"$k_{{rock}} = {k_rock:g}$")
    ax5.plot(T[-1], r[-1]/1e3, label=rf"$k_{{rock}} = {k_rock:g}$")
    k = mix["thermal_conductivity"].function(T_REF)    # [W/m/K]
    Cp = mix["specific_heat"].function(T_REF)
    kappa = k / (rho_mean * Cp)
    q = surface_flux(integ_k)
    d_cold = R - r[-1][np.argmax(T[-1] < 273.15)]        # outer layer below 273 K
    print(f"k_rock = {k_rock}: k_mix = {k:.2f} W/m/K, R^2/kappa = {R**2/kappa/GYR:.0f} Gyr, "
          f"sqrt(kappa*4.5 Gyr) = {np.sqrt(kappa * 4.5 * GYR) / 1e3:.0f} km, "
          f"T(4.5 Gyr) = {T[-1, 0]:.0f} K centre / {T[-1, i09]:.0f} K at 0.9 R, cold layer {d_cold / 1e3:.0f} km, "
          f"heat out / produced = {q * 4 * np.pi * R**2 / evolution_k.interior.total_radiogenic_heating[-1]:.2f}")

ax4.axhline(273.15, color="0.5", ls=":", label="ice melting")
ax4.set(xlabel="time (Gyr)", ylabel="temperature (K)", title="(a) at 0.9$R$")
ax5.axvline(273.15, color="0.5", ls=":")
ax5.set(xlabel="temperature (K)", ylabel="radius (km)", title="(b) at 4.5 Gyr")
fig_K_varying.legend(*ax4.get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
plt.savefig("figures/p2a_kappa_sensitivity.png", dpi=300)

plt.show()
