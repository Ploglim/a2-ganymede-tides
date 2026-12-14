"""Part 2b: thermal evolution of the layered Ganymede of Part 1b, with DelfTIDE v0.0b2.

What it does
    Evolves the Part 1b interior (p1b_model.ref) from t = 0 (CAI) to today (4.5687 Gyr).
    Thermal layers, centre to surface: liquid core, rock mantle, high-pressure (HP) ice, ocean, ice Ih shell.
    The deep radii stay fixed; only the boundary between the ice shell and the ocean moves.
    Every run used in 2b i, 2b ii and 2b iii is defined by name in the RUNS table (section 1).

How to run (from the Code folder)
    python p2b_evolution.py ref          # one run, by name; no name = "ref" and the figures are shown
    Runs: ref (2b i reference), ref_grid40 (grid check), episode (Q5), runB, runA, runC, runD, run1 (2b ii).
    Runtime: about 1 min without tides, about 5 min with tides (ref_grid40 about 12 min).

Output of each run
    printed: the layer types per epoch, the state today and the checks (section 8)
    figures/p2b_<run>_temperature.png, _shell.png (and _k2.png with tides): quick-look figures
    results/p2b_<run>.npz: everything p2b_figures.py needs for the report figures (results/ is not in git)

Why the model looks the way it does (HP ice with Nu = 100, constant HP-ice viscosity, elastic mantle for tides,
hot mantle start, the t = 0 workaround): see docs/p2b_notes.md, development log.
"""
import copy
import os
import sys

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from delftide.core import (IntegrationHandler, InteriorModel, OrbitalModel, PlanetaryObject,
                           PlanetarySystem, TidalModel)
from delftide.interior import (ArrheniusViscosity, CI_chondrite_Bagheri, ConductiveLayer, FixedTemperatureBoundary,
                               FluxBoundary, InviscidCoreLayer, IsothermalOceanLayer, LayeredInteriorModel, Material,
                               MaterialProperty, MaxwellRheology, RadioactiveSpecies, ice_Ih, water_properties)
from delftide.interior.materials import ElasticRheology
from delftide.orbital import FrozenOrbit, PrescribedOrbit
from delftide.tidal import MatrixPropagatorIncompressible
from delftide.utility import PlanetaryPlotter, SystemDiagnosticsExtractor

from ganymede import G, M, M_jup, R, R_jup, T_surf, a, n, e as E_TODAY   # E_TODAY = 0.0013 (Baland & Van Hoolst 2010)
from p1b_model import fit_deep_radii, ref

YR = u.yr.to(u.s)        # [s] 1 yr
T_END = 4.5687e9 * YR    # [s] "today": present-day datum of the DelfTIDE radioisotopes (Piralla et al. 2023)
T_MELT = 273.15          # [K] melting temperature of ice Ih, DelfTIDE default (ice_Ih, water_properties)


####
# 1. Runs and settings
####

# Every 2b run, by name. All other choices are the same for every run (sections 2-6).
RUNS = {
    # radiogenic heating only (2b ii)
    "run1": dict(T_mantle_0=300.0, ice_eta0=1e14, shell_convection=True),    # cold mantle start
    "runA": dict(T_mantle_0=2000.0, ice_eta0=1e14, shell_convection=True),   # softer ice
    "runB": dict(T_mantle_0=2000.0, ice_eta0=1e15, shell_convection=True),   # reference without tides
    "runC": dict(T_mantle_0=2000.0, ice_eta0=1e16, shell_convection=True),   # stiffer ice
    "runD": dict(T_mantle_0=2000.0, ice_eta0=1e14, shell_convection=False),  # shell only conducts
    # with tides: reference (2b i), grid check, eccentricity episode (Q5, 2b iii)
    "ref": dict(T_mantle_0=2000.0, ice_eta0=1e15, shell_convection=True, tides=True),
    "ref_grid40": dict(T_mantle_0=2000.0, ice_eta0=1e15, shell_convection=True, tides=True, n_grid=40),
    "episode": dict(T_mantle_0=2000.0, ice_eta0=1e15, shell_convection=True, tides=True, episode=True),
}
RUN = sys.argv[1] if len(sys.argv) > 1 else "ref"
settings = RUNS[RUN]
T_MANTLE_0 = settings["T_mantle_0"]              # [K] initial mantle temperature (Bland et al. 2009: 2000 K)
ICE_ETA0 = settings["ice_eta0"]                  # [Pa s] ice viscosity at the melting point (a stand-in for grain size)
SHELL_CONVECTION = settings["shell_convection"]  # False: the ice shell only conducts
TIDES = settings.get("tides", False)             # tidal heating, Ganymede orbiting Jupiter
N_GRID = settings.get("n_grid", 20)              # grid points per conductive layer
EPISODE = settings.get("episode", False)         # eccentricity episode instead of today's orbit
print(f"run {RUN}: {settings}")

# Eccentricity episode (Q5): Bland et al. (2009), nominal omega1/omega2 = 2 Laplace-like resonance (Q_J = 1e5):
# e rises to ~0.015 after resonance entry at 180 Ma; the satellites leave the resonance at 3.75 Ga
E_EPISODE = 0.015
T_EPISODE_START, T_EPISODE_END = 0.18e9 * YR, 3.75e9 * YR


####
# 2. Geometry of Part 1b (source: p1b_model)
####

R_core, R_rock = fit_deep_radii(ref)   # [m] core and rock radii fitted to M and C/MR^2 = 0.3161
R_hp = ref["R_hp"]                     # [m] top of HP ice = ocean floor; a DelfTIDE ocean only moves its top


####
# 3. Materials. Every property is a function of T or a constant. Deep copies, so the DelfTIDE defaults stay untouched
#    (source: course notebook and Matteo's 2a; values from Part 1b where they exist)
####

# Rock mantle: CI chondrite of DelfTIDE (k = 2.4 W/m/K, c_p = 1100 J/kg/K, alpha = 5e-5 1/K)
rock = copy.deepcopy(CI_chondrite_Bagheri)
rock["density"] = MaterialProperty.from_constant_value(ref["rho_mantle"])   # 3250 kg/m^3 of Part 1b, not 3100
rock["radioactive_species"] = RadioactiveSpecies.from_default_species("CI")  # U, Th, K (Hussmann et al. 2010)
rock["viscosity"] = ArrheniusViscosity(eta0=1e19, l_a=27, T0=1500.0, eta_max=1e40)   # notebook; used for convection
rock["elastic_shear_modulus"] = MaterialProperty.from_constant_value(ref["mu_mantle"])
rock["complex_shear_modulus"] = ElasticRheology()   # elastic for tides, like the 1e20 Pa s mantle of Part 1b
#   (with the Arrhenius viscosity the hot mantle, ~1e16 Pa s at 2000 K, would sit at the dissipation peak)

# Ice Ih shell: k = 566.8/T, c_p = 7.037 T + 185, melts at 273.15 K (DelfTIDE defaults)
ice = copy.deepcopy(ice_Ih)
ice["density"] = MaterialProperty.from_constant_value(ref["rho_ice"])        # 937 kg/m^3 of Part 1b, not 920
ice["thermal_expansivity"] = MaterialProperty.from_constant_value(1.56e-4)   # value of DelfTIDE's ice_Ih_HS04;
#   ice_Ih has none, and the Rayleigh number Ra = alpha g rho dT D^3 / (kappa eta) needs it for convection
ice["viscosity"] = ArrheniusViscosity(eta0=ICE_ETA0, l_a=25, T0=T_MELT, eta_max=1e30)   # notebook law, T0 = 273.15 K
ice["elastic_shear_modulus"] = MaterialProperty.from_constant_value(ref["mu_ice"])
ice["complex_shear_modulus"] = MaxwellRheology()


# HP ice: no DelfTIDE material, so we build our own (new)
def k_ice_VI(T):
    """Thermal conductivity [W/m/K] of ice VI at 1 GPa: k = D T^-x, D = 50.9, x = 0.612.
    Andersson & Inaba (2005), Table 1, fitted for 135-250 K, +-4 %."""
    T = np.maximum(T, 1.0)   # guard: solver trial values can be <= 0 K, where T^-0.612 is undefined (NaN)
    return 50.9 * T**-0.612


NU_HP = 100   # [-] effective Nusselt number of the convecting HP ice: Nu = (Ra/Ra_c)^beta with DelfTIDE's
#               Ra_c = 1e3, beta = 0.3 and eta = 1e14 Pa s gives 110-190 (today - t = 0); range 40-500 for eta 1e16-1e12


def k_hp_eff(T):
    """Effective conductivity [W/m/K] of the HP ice: convection represented as Nu times the ice VI conductivity."""
    return NU_HP * k_ice_VI(T)


hp_ice = Material({
    "density": MaterialProperty.from_constant_value(ref["rho_hp"]),
    "thermal_conductivity": MaterialProperty(k_hp_eff),                # effective conductivity (convection), see NU_HP
    "specific_heat": MaterialProperty(ice_Ih["specific_heat"].function),   # same c_p as ice Ih (as Bland et al. 2009)
    "thermal_expansivity": MaterialProperty.from_constant_value(1.56e-4),  # assumed equal to ice Ih
    "viscosity": MaterialProperty.from_constant_value(ref["eta_hp"]),   # constant at its melting-point value (Part 1b);
    #   an Arrhenius law above 273 K would make the HP ice, heated beyond its melting point, a runaway tidal heater
    "elastic_shear_modulus": MaterialProperty.from_constant_value(ref["mu_hp"]),
    "complex_shear_modulus": MaxwellRheology(),
})


####
# 4. Initial state (new)
####

D_SHELL_0 = 10e3   # [m] initial ice shell: warm start, ocean present (Bennacer et al. 2025)

# Starting geometry with the same water mass above the HP ice as the Part 1b model.
# Ocean is denser than ice, so with a thin shell the body starts smaller;
# R comes back to the observed value when the shell reaches Part 1b's 97.2 km.
rho_o, rho_i = ref["rho_ocean"], ref["rho_ice"]
R_ocean_ref = R - ref["D_shell"]   # [m] top of the ocean in Part 1b (2534 km)
m_water = rho_o * (R_ocean_ref**3 - R_hp**3) + rho_i * (R**3 - R_ocean_ref**3)   # water mass / (4 pi / 3)


def water_mass_mismatch(R_oc):
    """Water mass (/ 4pi/3) above the HP ice for an ocean top at R_oc under a D_SHELL_0 shell, minus Part 1b's."""
    return rho_o * (R_oc**3 - R_hp**3) + rho_i * ((R_oc + D_SHELL_0)**3 - R_oc**3) - m_water


R_ocean_0 = brentq(water_mass_mismatch, R_hp, R)   # [m] top of the ocean at t = 0 (one root between R_hp and R)
R_surf_0 = R_ocean_0 + D_SHELL_0                   # [m] surface at t = 0


####
# 5. Layers, from the centre out (source: notebook part 2, DelfTIDE Triton example, default_layers.py)
####

# Liquid core: inert (no heat flux, no evolution), liquid for the tides
core = InviscidCoreLayer(density=ref["rho_core"])
core.thermal_model.set_initial_upper_boundary_radius(R_core)

# Rock mantle: conducts, and convects once Ra > Ra_crit (defaults: gamma 10, Ra_crit 1e3, beta 0.3)
mantle = ConductiveLayer(n_grid=N_GRID, order=7, material=rock)
mantle.thermal_model.set_initial_upper_boundary_radius(R_rock)
mantle.thermal_model.set_uniform_initial_temperature(T_MANTLE_0)
mantle.thermal_model.allow_convection()

# HP ice: conducts with the effective conductivity; starts at the ocean's melting temperature.
# No allow_convection: DelfTIDE's stagnant-lid convection needs a cold lid, but the top is held at the melting point
hp = ConductiveLayer(n_grid=N_GRID, order=7, material=hp_ice)
hp.thermal_model.set_initial_upper_boundary_radius(R_hp)
hp.thermal_model.set_uniform_initial_temperature(T_MELT)

# Ocean: isothermal at 273.15 K, L = 284 kJ/kg (DelfTIDE defaults); only its top moves
ocean = IsothermalOceanLayer(density=ref["rho_ocean"])
ocean.thermal_model.set_initial_upper_boundary_radius(R_ocean_0)

# Ice Ih shell: 110 K at the surface, melting point at the base (set by the ocean)
water = copy.deepcopy(water_properties)
water["density"] = MaterialProperty.from_constant_value(ref["rho_ocean"])   # new melt as dense as our ocean
shell = ConductiveLayer(n_grid=N_GRID, order=7, material=ice,
                        top_boundary=FixedTemperatureBoundary(T_surf),
                        bottom_boundary=FluxBoundary(),
                        basal_heat_flux=True)   # tidal heat enters at the base of the shell: the dissipation peak
#                                                 is too narrow for the grid (DelfTIDE docs); same in all runs
shell.thermal_model.set_initial_upper_boundary_radius(R_surf_0)
shell.thermal_model.set_linear_initial_temperature(T_MELT, T_surf)
shell.thermal_model.allow_melting(water)   # only acts if the ocean freezes away and re-forms
if SHELL_CONVECTION:
    shell.thermal_model.allow_convection(   # stagnant-lid convection over the ocean once Ra > Ra_crit; below Ra_crit
        melting_point_kwargs={"conductive_below_critical": True})   # Nu is floored at 1 (Hussmann & Spohn 2004, Eq. 26)


####
# 6. Bodies and orbit (source: notebook part 2b and Matteo's 2a)
####

interior = LayeredInteriorModel(layers=[core, mantle, hp, ocean, shell])
if TIDES:
    jupiter = PlanetaryObject(name="Jupiter", radius=R_jup, mass=M_jup,
                              interior_model=InteriorModel(), orbital_model=OrbitalModel(), tidal_model=TidalModel())
    if EPISODE:
        orbit = PrescribedOrbit.from_eccentricity_step(
            a=a, e_base=E_TODAY, e_max=E_EPISODE, t_start=T_EPISODE_START,
            duration=T_EPISODE_END - T_EPISODE_START, ramp=0.015e9 * YR, validate_over=[0, T_END])
    else:
        orbit = FrozenOrbit(a=a, e=E_TODAY)
    moon = PlanetaryObject(name="Ganymede", interior_model=interior, orbital_model=orbit,
                           tidal_model=MatrixPropagatorIncompressible(max_log_viscosity_change=0.5,
                                                                      true_mu_for_dissipation=True))
    system = PlanetarySystem(bodies=[jupiter, moon])
else:
    moon = PlanetaryObject(name="Ganymede", interior_model=interior,
                           orbital_model=OrbitalModel(check_eccentricity=False), tidal_model=TidalModel())
    system = PlanetarySystem(bodies=[moon])

# Checks at t = 0: the body as DelfTIDE sees it (new)
state0 = interior.initial_state
radii0 = [layer.get_upper_boundary_radius(state0) for layer in interior.layers]   # [m] tops of the 5 layers
M0 = interior.get_mass(0.0, state0)
rho_layers = [ref["rho_core"], ref["rho_mantle"], ref["rho_hp"], ref["rho_ocean"], ref["rho_ice"]]
r0 = [0.0] + radii0
C0 = sum(8 / 15 * np.pi * rho_layers[i] * (r0[i + 1]**5 - r0[i]**5) for i in range(5))
V_mantle = 4 / 3 * np.pi * (R_rock**3 - R_core**3)
P_rad_today = rock["radioactive_species"].get_total_volumetric_heating_rate(T_END, ref["rho_mantle"]) * V_mantle
print("checks at t = 0:")
print(f"  layer tops [km]: {np.round(np.array(radii0) / 1e3, 1)}")
print(f"  mass {M0:.6e} kg, rel. diff with M: {M0 / M - 1:.1e}")
print(f"  C/(M R_obs^2) = {C0 / (M * R**2):.4f} (Part 1b today: 0.3161; slightly lower with the thin starting shell)")
print(f"  radiogenic power of the mantle today, from the isotopes: {P_rad_today:.3e} W")
print(f"  k_ice_VI(250 K) = {k_ice_VI(250.0):.2f} W/m/K; other fit of Andersson & Inaba (2005, Table 2): "
      f"{183 / 250 + 1.37 - 0.00149 * 250:.2f}")


####
# 7. Integration
####

# Workaround for a DelfTIDE v0.0b2 bug (core/integrator.py, _check_initial_event_triggers): events already true at
# t = 0 are applied, but the remaining events are then checked with the old state vector, which has the wrong size
# once a layer has been split (e.g. the hot mantle convecting from t = 0). We apply them here one at a time,
# re-checking all events after every change, as the integrator would (only local events change the layers).
system._setup_initial_state()   # build the system state vector, as IntegrationHandler does before its t = 0 check
changed = True
while changed:
    changed = False
    for event in system.events:
        if (hasattr(event, "should_trigger_at_initial_state") and not getattr(event, "global_termination", True)
                and event.should_trigger_at_initial_state(0.0, system.initial_state)):
            print(f"t = 0: applying event '{event.name}'")
            event._update_system_after_event(0.0, system.initial_state)
            system._setup_events()          # rebuild the event list for the new layers
            system._setup_initial_state()   # rebuild the state vector for the new layers
            changed = True
            break                           # start again with the new events and state

if TIDES:   # looser rtol (one tidal solve per step); max_step so no edge of the episode is skipped (notebook)
    integ = IntegrationHandler(system, t_span=[0, T_END], method="Radau", rtol=1e-4, atol=1e-9,
                               max_step=0.05e9 * YR, progress_bar=True)
else:
    integ = IntegrationHandler(system, t_span=[0, T_END], method="Radau", rtol=1e-6, atol=1e-9)
print("error:", integ.error)
print(f"reached {integ.ode_results[-1].t[-1] / YR / 1e9:.4f} Gyr (target {T_END / YR / 1e9:.4f})")


####
# 8. Results and checks
####

def ganymede_in(epoch):
    """Ganymede's PlanetaryObject in one epoch of the run (bodies[0] without tides, bodies[1] with Jupiter)."""
    return [body for body in epoch.planetary_system.bodies if body.name == "Ganymede"][0]


# Epochs: a new one starts at every event (convection starts, ocean freezes away, ...)
print("epochs:")
t_shell_convects = np.nan   # [s] start of the first epoch with a convective layer in the shell
for epoch in integ.ode_results:
    names = [type(layer).__name__ for layer in ganymede_in(epoch).interior_model.layers]
    print(f"  {epoch.t[0] / YR / 1e9:.3f} to {epoch.t[-1] / YR / 1e9:.3f} Gyr: {names}")
    if "MeltingPointConvectiveLayer" in names and np.isnan(t_shell_convects):
        t_shell_convects = epoch.t[0]

# Shell and ocean thickness over time, read from the layers of each epoch
# (taking the two outermost boundaries, as the notebook does, fails once the shell is split into a lid and a
# convecting part)
t_out, D_shell, D_ocean = [], [], []
for epoch in integ.ode_results:
    layers = ganymede_in(epoch).interior_model.layers
    oceans = [layer for layer in layers if layer.is_molten]   # the ocean layer, if it still exists
    for t in np.linspace(epoch.t[0], epoch.t[-1], 40):
        s = epoch.sol(t)                                      # state of the whole system at t
        r_surf = layers[-1].get_upper_boundary_radius(s)
        r_ocean = oceans[0].get_upper_boundary_radius(s) if oceans else R_hp   # no ocean: ice down to the HP ice
        t_out.append(t)
        D_shell.append(r_surf - r_ocean)
        D_ocean.append(r_ocean - R_hp)
t_out, D_shell, D_ocean = np.array(t_out), np.array(D_shell), np.array(D_ocean)

# Profiles at 181 times: temperature, viscosity, pressure, radiogenic and tidal heating (notebook)
t_last = integ.ode_results[-1].t[-1]   # [s] end of the run: T_END, or earlier if it stopped
t_map = np.linspace(0, t_last, 181)
evo = SystemDiagnosticsExtractor(system_state=integ.ode_results, t_arr=t_map,
                                 bodies=["Ganymede"]).extract(n_r_vals=400).bodies["Ganymede"]

# State today
end = integ.ode_results[-1]
t_end, s_end = end.t[-1], end.y[:, -1]
interior_end = ganymede_in(end).interior_model
r_ocean_end = R_hp + D_ocean[-1]
R_end = r_ocean_end + D_shell[-1]
print(f"\ntoday: shell {D_shell[-1] / 1e3:.1f} km, ocean {D_ocean[-1] / 1e3:.1f} km, "
      f"radius {R_end / 1e3:.1f} km (observed {R / 1e3:.1f} km; Part 1b shell {ref['D_shell'] / 1e3:.1f} km)")
frozen = D_ocean <= 0
print(f"ocean froze completely at {t_out[frozen][0] / YR / 1e9:.2f} Gyr" if frozen.any()
      else "ocean survives to today")
print(f"convective layer in the shell from {t_shell_convects / YR / 1e9:.3f} Gyr "
      f"(kept with Nu >= 1, so Ra can still be below Ra_crit at first)" if not np.isnan(t_shell_convects)
      else "shell never convects")

# 1. Mass conservation: the freezing ocean must not create or destroy mass
M_end = interior_end.get_mass(t_end, s_end)
print(f"1. mass today {M_end:.6e} kg, rel. diff with M: {M_end / M - 1:.1e}")

# 2. Radiogenic power today, as integrated by DelfTIDE, against the value from the isotopes (section 6)
P_rad = evo.interior.total_radiogenic_heating[-1]
print(f"2. radiogenic power today {P_rad:.3e} W (from the isotopes: {P_rad_today:.3e} W)")

# 3. Shell thickness in conductive steady state, if all of today's radiogenic heat crossed it.
#    Spherical shell, k = C/T, no internal heating: Q = 4 pi C ln(T_m/T_s) / (1/r_ocean - 1/R)
C_ice = 566.8   # [W/m] DelfTIDE ice conductivity k = C/T
r_ocean_eq = 1 / (1 / R_end + 4 * np.pi * C_ice * np.log(T_MELT / T_surf) / P_rad)
print(f"3. conductive steady-state shell for Q = {P_rad:.2e} W: {(R_end - r_ocean_eq) / 1e3:.0f} km "
      f"(model: {D_shell[-1] / 1e3:.0f} km; equal only if the shell conducts and the mantle has no heat left to lose)")

# 4. Shell base must stay in the ice Ih field: below the Ih-III-liquid triple point, 208.566 MPa (IAPWS R14-08)
p_shell_base = interior_end.get_pressure(t_end, s_end, np.array([r_ocean_end]))[0]
print(f"4. pressure at the shell base {p_shell_base / 1e6:.0f} MPa (limit 208.6 MPa)")


# 5. HP ice should not melt at its base: T at the rock surface vs the ice VI melting curve,
#    IAPWS R14-08 Eq. (4): p/p* = 1 - 1.07476 (1 - (T/T*)^4.6), T* = 273.31 K, p* = 632.4 MPa, inverted for T
def T_melt_ice_VI(p):
    return 273.31 * (1 - (1 - p / 632.4e6) / 1.07476)**(1 / 4.6)


print(f"   (IAPWS table 3 check: T_melt_ice_VI(1356.76 MPa) = {T_melt_ice_VI(1356.76e6):.2f} K, expected 320.00 K)")
p_hp_base = interior_end.get_pressure(t_end, s_end, np.array([R_rock]))[0]
T_hp_base = np.array([np.interp(R_rock, r, T) for r, T in zip(evo.interior.radius, evo.interior.temperature)])
i_max = np.argmax(T_hp_base)
print(f"5. base of the HP ice: {T_hp_base[-1]:.0f} K today at {p_hp_base / 1e6:.0f} MPa, where ice VI melts at "
      f"{T_melt_ice_VI(p_hp_base):.0f} K; max over the run {T_hp_base[i_max]:.0f} K at {t_map[i_max] / YR / 1e9:.2f} Gyr")

# 6. Tides: k2 today, and the tidal power two ways. DelfTIDE's volume integral of the dissipation and the
#    Love-number form P = -(21/2) Im(k2) (nR)^5 e^2 / G (Tobie et al. 2025, Eq. 10) should agree.
if TIDES:
    k2_today = evo.tidal.k2_real[-1] + 1j * evo.tidal.k2_imag[-1]
    P_tid = evo.tidal.total_heating_k2[-1]       # Love-number form (the volume integral fails at some times)
    ok = ~np.isnan(evo.tidal.total_heating)      # times where DelfTIDE's volume integral worked
    max_diff = np.max(np.abs(evo.tidal.total_heating[ok] / evo.tidal.total_heating_k2[ok] - 1))
    P_formula = -21 / 2 * k2_today.imag * (n * R_end)**5 * E_TODAY**2 / G
    print(f"6. k2 today: Re = {k2_today.real:.4f}, -Im = {-k2_today.imag:.2e}")
    print(f"   tidal power today {P_tid:.2e} W ({P_tid / P_rad:.1%} of the radiogenic power); "
          f"closed formula with today's R: {P_formula:.2e} W")
    print(f"   volume integral failed at {np.sum(~ok)} of {t_map.size} times; where both exist, "
          f"it differs from the Love-number form by at most {max_diff:.1e}")


####
# 9. Quick-look figures and saved results (report figures: p2b_figures.py)
####

fig, axes = PlanetaryPlotter.plot_temperature(evo, time_scale="linear")                       # notebook
PlanetaryPlotter.plot_boundaries(evo, ax=axes["ax_temp"], time_scale="linear", color="cyan")
plt.savefig(f"figures/p2b_{RUN}_temperature.png", dpi=200)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(t_out / YR / 1e9, D_shell / 1e3, label="ice shell")
ax1.plot(t_out / YR / 1e9, D_ocean / 1e3, label="ocean")
ax1.axhline(ref["D_shell"] / 1e3, color="0.5", ls=":", label="Part 1b shell (97.2 km)")
ax1.set(xlabel="time (Gyr)", ylabel="thickness (km)")
ax1.legend()
ax2.semilogy(t_map / YR / 1e9, evo.interior.total_radiogenic_heating, "k", label="radiogenic")
if TIDES:
    ax2.semilogy(t_map / YR / 1e9, evo.tidal.total_heating_k2, "C1", label="tidal")
ax2.set(xlabel="time (Gyr)", ylabel="heating (W)")
ax2.legend()
plt.tight_layout()
plt.savefig(f"figures/p2b_{RUN}_shell.png", dpi=200)

if TIDES:
    fig, axes = PlanetaryPlotter.plot_k2(evo, time_scale="linear")                            # notebook
    plt.savefig(f"figures/p2b_{RUN}_k2.png", dpi=200)

# Everything p2b_figures.py needs, so the report figures don't need the runs again
os.makedirs("results", exist_ok=True)   # results/ is in .gitignore: the script recreates it
tides = {}
if TIDES:
    tides = dict(k2_real=evo.tidal.k2_real, k2_imag=evo.tidal.k2_imag,
                 tidal_heating=evo.tidal.total_heating, tidal_heating_k2=evo.tidal.total_heating_k2)
if EPISODE:
    tides.update(T_episode=[T_EPISODE_START, T_EPISODE_END], E_episode=E_EPISODE)   # [s], [-]
np.savez(f"results/p2b_{RUN}.npz",
         t=t_out, D_shell=D_shell, D_ocean=D_ocean,                     # [s], [m], [m]: thicknesses, fine in time
         t_map=t_map, radius=evo.interior.radius,                       # [s], [m]: times and radii of the profiles
         temperature=evo.interior.temperature, viscosity=evo.interior.viscosity,   # [K], [Pa s]
         radiogenic_heating=evo.interior.total_radiogenic_heating,      # [W]
         R_core=R_core, R_rock=R_rock, R_hp=R_hp,                       # [m] fixed radii, for the figures
         t_shell_convects=t_shell_convects, **tides)

if len(sys.argv) == 1:   # show the figures only when run without a name (from PyCharm), not from the terminal
    plt.show()
