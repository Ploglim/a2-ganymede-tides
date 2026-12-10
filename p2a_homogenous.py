import copy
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
mixture["viscosity"] = ArrheniusViscosity(eta0=1e14, l_a=25, T0=273.0, eta_max=1e30)
mixture["elastic_shear_modulus"] = MaterialProperty.from_constant_value(3.3e9)   # = mu_ice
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

def build_system(material, n_grid,T_init=None,tidal_coupling=False):
    """One conductive layer from the centre to R: fixed T_surf on top, zero flux at the centre. If T_init is None we use the initial Temperature from the Bennacer et al. (2025) profile"""
    layer = ConductiveLayer(n_grid=n_grid, order=7, material=material,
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

N_TAU = 5  # run length in conduction times R^2/kappa

n_grid=[40,20]

results = {}  

for i,grid in enumerate(n_grid):
    system = build_system(constant_material, grid, T_init=T_REF
                          )
    integ = IntegrationHandler(system, t_span=[0, N_TAU*tau],
                               method="Radau", rtol=1e-6, atol=1e-9)
    print("error:", integ.error)
    print("reached", integ.ode_results[-1].t[-1] / GYR, "Gyr")
    results[grid] = integ



#  Comparison
q_an = H_ref * R / 3                                         # analytical surface flux [W/m2]
t_plot = np.array([0.01, 0.03, 0.1, 0.3, 1.0, N_TAU]) * tau  # times to show [s]

print(f"\nk = {k_ref:.2f} W/m/K, c_p = {cp_ref:.0f} J/kg/K, kappa = {kappa_ref:.2e} m2/s")
print(f"R^2/kappa = {tau / GYR:.0f} Gyr = {tau / (4.5 * GYR):.0f} x 4.5 Gyr")


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
for grid, integ in results.items():
    # temperature profiles at the times of t_plot, shape (len(t_plot), 400)
    diag = SystemDiagnosticsExtractor(system_state=integ.ode_results, t_arr=t_plot,
                                      bodies=["Ganymede"]).extract(n_r_vals=400).bodies["Ganymede"]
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
    ax2.semilogx(error,r_num[-1] / 1e3,  label=f"n_grid = {grid}")

ax1.plot(T_an, r_num[-1] / 1e3, "k--", label="analytical steady state")
ax1.set(ylabel="radius (km)", xlabel="temperature (K)",
        title=f"Approach to steady state (n_grid = {n_grid[0]})")
ax1.legend(fontsize=8)
ax2.set(ylabel="radius (km)", xlabel="|T_num − T_an| (K)", title=f"Error at t = {N_TAU} R²/κ")
ax2.legend()
plt.tight_layout()
plt.savefig("figures/p2a_verification.png", dpi=200)

t_map = np.linspace(0, N_TAU * tau, 181)               # many times for a smooth map
evolution = SystemDiagnosticsExtractor(system_state=results[40].ode_results, t_arr=t_map,
                                       bodies=["Ganymede"]).extract(n_r_vals=400).bodies["Ganymede"]
fig_map1, axes_map = PlanetaryPlotter.plot_temperature(evolution, time_scale="linear")
plt.savefig("figures/p2a_verification_map1.png", dpi=200)




# ------Part 2a(ii)------ 


# wit T_ini=T_Ref without tidal coupling
system = build_system(mixture, n_grid=40,T_init=T_REF)
integ = IntegrationHandler(system, t_span=[0, 4.5*GYR],
                               method="Radau", rtol=1e-6, atol=1e-9)
print("error:", integ.error)
print("reached", integ.ode_results[-1].t[-1] / GYR, "Gyr")
t_map = np.linspace(0, 4.5*GYR, 181)              
evolution = SystemDiagnosticsExtractor(system_state=integ.ode_results, t_arr=t_map,
                                       bodies=["Ganymede"]).extract(n_r_vals=400).bodies["Ganymede"]
fig_map2, axes_map = PlanetaryPlotter.plot_temperature(evolution, time_scale="linear")
plt.savefig("figures/p2a_evolution_map1.png", dpi=200)


# with T_ini from Bennacer et al. (2025) profile and withouttidal coupling

system = build_system(mixture, n_grid=40)

integ = IntegrationHandler(system, t_span=[0, 4.5*GYR],
                               method="Radau", rtol=1e-6, atol=1e-9)
print("error:", integ.error)
print("reached", integ.ode_results[-1].t[-1] / GYR, "Gyr")
t_map = np.linspace(0, 4.5*GYR, 181)              
evolution = SystemDiagnosticsExtractor(system_state=integ.ode_results, t_arr=t_map,
                                       bodies=["Ganymede"]).extract(n_r_vals=400).bodies["Ganymede"]
fig_map3, axes_map = PlanetaryPlotter.plot_temperature(evolution, time_scale="linear")
plt.savefig("figures/p2a_evolution_map2.png", dpi=200)


# with T_ini from Bennacer et al. (2025) profile and with tidal heating coupling to Jupiter

system = build_system(mixture, n_grid=40,#T_init=T_REF ,
                      tidal_coupling=True)

integ = IntegrationHandler(system, t_span=[0, 4.5*GYR],
                               method="Radau", rtol=1e-4, atol=1e-9, max_step=0.05 * GYR)
print("error:", integ.error)
print("reached", integ.ode_results[-1].t[-1] / GYR, "Gyr")
t_map = np.linspace(0, 4.5*GYR, 181)              
evolution = SystemDiagnosticsExtractor(system_state=integ.ode_results, t_arr=t_map,
                                       bodies=["Ganymede"]).extract(n_r_vals=400).bodies["Ganymede"]
P_tid = evolution.tidal.total_heating[-1]
print(f"tidal heating {P_tid:.2e} W, "
      f"{P_tid / evolution.interior.total_radiogenic_heating[-1]:.1%} of the radiogenic heat")
fig_map4, axes_map = PlanetaryPlotter.plot_temperature(evolution, time_scale="linear")
plt.savefig("figures/p2a_evolution_map_tides.png", dpi=200)

#fig_heating, ax3 = plt.subplots(figsize=(7, 4))
#ax3.semilogy(t_map / GYR, evolution.interior.total_radiogenic_heating, "k", label="radiogenic")
#ax3.semilogy(t_map / GYR, evolution.tidal.total_heating, "C1", label=f"tidal, e = {e}")
#ax3.semilogy(t_map / GYR, evolution.volumetric.total_heating, "C1", label=f"tidal, e = {e}")
#ax3.set(xlabel="time (Gyr)", ylabel="heating (W)")
#ax3.legend()

t = t_map / GYR
T, eta, r = evolution.interior.temperature, evolution.interior.viscosity, evolution.interior.radius
radii = [0, 0.5, 0.9]                                    # fractions of R
idx = [np.abs(r[0] / R - x).argmin() for x in radii]       # closest grid column to each

fig_fb, axes = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
for i, x in zip(idx, radii):
    axes[0].plot(t, T[:, i], label=f"r = {x:g} R")
    axes[1].semilogy(t, eta[:, i], label=f"r = {x:g} R")
axes[0].axhline(273.15, color="0.5", ls=":", label="ice melting")
axes[0].set(ylabel="T (K)")
axes[1].axhline(mu_ice / n, color="0.5", ls=":", label="η = μ/ω")      # Maxwell time = tidal period
axes[1].set(ylabel="viscosity (Pa s)")
axes[2].semilogy(t, evolution.tidal.total_heating, "C1", label="tidal")
axes[2].semilogy(t, evolution.interior.total_radiogenic_heating, "k", label="radiogenic")
axes[2].semilogy(t, evolution.tidal.total_heating + evolution.interior.total_radiogenic_heating, "C2--", label="total")
axes[2].set(ylabel="heating (W)")
axes[3].semilogy(t, -evolution.tidal.k2_imag, "C3", label="−Im(k2)")
ax_re = axes[3].twinx()                                    # second y-axis for Re(k2)
ax_re.plot(t, evolution.tidal.k2_real, "C0--", label="Re(k2)")
ax_re.set_ylabel("Re(k2)", color="C0")
axes[3].set(ylabel="−Im(k2)", xlabel="time (Gyr)")
for ax in axes[:3]:
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("figures/p2a_tidal_feedback.png", dpi=200)

# Varying K too vary R^2/kappa and thus the conduction time tau, to see how the evolution changes with different conduction times.


fig_K_varying, (ax4, ax5)=plt.subplots(1,2,figsize=(7, 4))    
for k_rock in [0.5,1.2,2, 2.4,5.0]:                       # [W/m/K]; 2.4 = Bagheri et al. (2022)
    rock_k = copy.deepcopy(rock)
    rock_k["thermal_conductivity"] = MaterialProperty.from_constant_value(k_rock)
    mix = make_mixture_material(rock_k, ice, water, W_ROCK)
    integ = IntegrationHandler(build_system(mix, 20,T_init=T_REF), t_span=[0, 4.5 * GYR],
                               method="Radau", rtol=1e-6, atol=1e-9)
    evolution = SystemDiagnosticsExtractor(system_state=integ.ode_results, t_arr=t_map,
                                       bodies=["Ganymede"]).extract(n_r_vals=400).bodies["Ganymede"]
    T=evolution.interior.temperature
    r = evolution.interior.radius
    ax4.plot(t_map / GYR, T[:, 0], label=f"k = {k_rock}")
    ax5.plot(T[-1], r[-1]/1e3, label=f"k = {k_rock}")
    k = mix["thermal_conductivity"].function(T_REF)    # [W/m/K]
    Cp = mix["specific_heat"].function(T_REF)  
    kappa =k / (rho_mean *Cp)
    print(f"k_rock = {k_rock}: R^2/k={R**2/kappa/GYR:.0f} Gyr, "
          f"T_centre(4.5 Gyr) = {T[-1, 0]:.0f} K, "
          f"T_max = {T.max():.0f} K at t = {t_map[T.max(axis=1).argmax()] / GYR:.2f} Gyr")
         

ax4.axhline(273.15, color="0.5", ls=":", label="ice melting")
ax4.set(xlabel="time (Gyr)", ylabel="T_centre (K)", title="Varying k_rock to vary tau")
ax5.axvline(273.15, color="0.5", ls=":")
ax5.set(xlabel="temperature (K)", ylabel="radius (km)", title="t = 4.5 Gyr")
ax4.legend()
plt.tight_layout()
plt.savefig("figures/p2a_kappa_sensitivity.png", dpi=200)   

plt.show()
