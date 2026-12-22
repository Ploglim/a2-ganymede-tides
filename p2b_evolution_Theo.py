"""Theotime's copy of p2b_evolution_Matteo.py (commit d921cf9, 17 Dec): reference ice viscosity 1e14 Pa s.
Changes: output names p2bT_* (no clash with Matteo's results), default run = reference, grid-check run,
comment of run_ice_viscosity_3, fixed 2b iii epochs at 1 and 2 Gyr, the 2b ii grid (grid_* runs, section 1).
Physics identical to Matteo's version.

Part 2b: thermal evolution of the layered Ganymede of Part 1b, with DelfTIDE v0.0b2.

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
    figures/p2bT_<run>_temperature.png, _shell.png, _structure.png, _heat_budget.png (and _k2.png with tides)
    results/p2bT_<run>.npz: everything p2b_figures.py needs for the report figures (results/ is not in git)

The HP ice has a constant Nu = 100 because DelfTIDE's convection needs a cold lid, which a layer below an ocean
doesn't have. Layers that already convect at t = 0 are switched on by hand before the integration (section 7).
"""
import copy
import os
import sys

import astropy.units as u
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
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
from delftide.interior.materials.default_properties import ice_Ih_melting_temperature_HS04


from ganymede import G, M, M_jup, MoI, R, R_jup, T_surf, a, n, sigma_MoI, sigma_R, e as E_TODAY  # E_TODAY = 0.0013 (Baland & Van Hoolst 2010)
from p1b_model import fit_deep_radii, observables, ref, tidal_observables
from p1b_model import sigma as JUICE_SIGMA   # JUICE expected 1-sigma errors of Re(k2), Re(h2), -Im(k2)

YR = u.yr.to(u.s)        # [s] 1 yr
T_END = 4.5687e9 * YR    # [s] "today": present-day datum of the DelfTIDE radioisotopes (Piralla et al. 2023)
T_MELT = 273.15          # [K] melting temperature of ice Ih, DelfTIDE default (ice_Ih, water_properties)


####
# 1. Runs and settings
####

# Every 2b run, by name. All other choices are the same for every run (sections 2-6).
RUNS = {
    # radiogenic heating only (2b ii)
    "run_ref": dict(T_mantle_0=1600.0, ice_eta0=1e14, shell_convection=True,mantle='dry'),   # reference without tides
    "run_ice_viscosity_1": dict(T_mantle_0=1600.0, ice_eta0=1e13, shell_convection=True,mantle='dry',tides=True),   # softer ice
    "run_ice_viscosity_3": dict(T_mantle_0=1600.0, ice_eta0=1e15, shell_convection=True,mantle='dry',tides=True),   # stiffer ice
    "run_ref_itdes": dict(T_mantle_0=1600.0, ice_eta0=1e14, shell_convection=True,mantle='dry',tides=True),   # reference with tides
    "run_ref_grid40": dict(T_mantle_0=1600.0, ice_eta0=1e14, shell_convection=True,mantle='dry',tides=True, n_grid=40),   # grid check of the reference
    "run_iceviscosity_2": dict(T_mantle_0=1600.0, ice_eta0=1e16, shell_convection=True,mantle='dry',tides=True),   # stiffer ice
    "run_wet_mantle": dict(T_mantle_0=1600.0, ice_eta0=1e14, shell_convection=True,mantle='wet',tides=True),   # wet mantle
    "run_elastic_mantle": dict(T_mantle_0=1600.0, ice_eta0=1e14, shell_convection=True, mantle='dry', mantle_elastic=True, tides=True),   # elastic mantle (dry olivine viscosity)
    "run_cold_mantle": dict(T_mantle_0=300.0, ice_eta0=1e14, shell_convection=True,mantle='dry',tides=True),   # cold mantle
    "run_hot_mantle": dict(T_mantle_0=2000.0, ice_eta0=1e14, shell_convection=True,mantle='dry',tides=True),   # hot mantle
    "run_kimura_mantle": dict(T_mantle_0='kimura', ice_eta0=1e14, shell_convection=True,mantle='dry',tides=True),   # linear mantle temperature as in Kimura
    "run_hp_up": dict(T_mantle_0=1600.0, ice_eta0=1e14, shell_convection=True, mantle='dry', tides=True, dR_hp=50e3),   # HP ice top 50 km higher
    "run_hp_down": dict(T_mantle_0=1600.0, ice_eta0=1e14, shell_convection=True, mantle='dry', tides=True, dR_hp=-50e3),   # HP ice top 50 km lower
    "run_no_ocean": dict(T_mantle_0=1600.0, ice_eta0=1e14, shell_convection=True, mantle='dry', tides=True, no_ocean=True),   # frozen start
    "run_salty_ocean": dict(T_mantle_0=1600.0, ice_eta0=1e14, shell_convection=True, mantle='dry', tides=True, salty_ocean=True),   # denser (salty) ocean, 1200 kg/m^3
    #"runD": dict(T_mantle_0=2000.0, ice_eta0=1e14, shell_convection=False),  # shell only conducts
    # with tides: reference (2b i), grid check, eccentricity episode (Q5, 2b iii)
    "run_episode1": dict(T_mantle_0=1600.0, ice_eta0=1e14, shell_convection=True,  mantle='dry',tides=True, episode1=True),# first episode from Bland et al
    "run_episode2": dict(T_mantle_0=1600.0, ice_eta0=1e14, shell_convection=True,  mantle='dry',tides=True, episode2=True),# second high eccentricity episode from Showman et al 1997
    #"ref": dict(T_mantle_0=2000.0, ice_eta0=1e14, shell_convection=True, tides=True),
    #"ref_grid40": dict(T_mantle_0=2000.0, ice_eta0=1e14, shell_convection=True, tides=True, n_grid=40),
}

# 2b ii grid: ice viscosity at the melting point x initial mantle temperature, the two choices that change today's
# shell most in the one-at-a-time runs. Without tides (they thin today's shell by ~4 km in the reference, see
# run_ref vs run_ref_itdes) so each run takes ~0.5 min. Ranges:
#   ice eta0: 1e13-1e16 Pa s, the range usually cited for ice at its melting point (Kimura et al. 2009, from
#             Showman et al. 1997), finer between 1e14 and 1e15 where the shell switches from convecting to conducting
#   mantle T0: 1250 K (Kimura et al. 2009), 1400 K, 1600 K (Bland et al. 2008), 1800 K, 2000 K (Bland et al. 2009)
GRID_ETA = [1e13, 3e13, 1e14, 2e14, 5e14, 1e15, 1e16]   # [Pa s]
GRID_T0 = [1250.0, 1400.0, 1600.0, 1800.0, 2000.0]      # [K]


def grid_name(eta0, T0):
    """Run name of one grid point, e.g. grid_eta2e14_T1600."""
    exponent = int(np.floor(np.log10(eta0)))
    return f"grid_eta{round(eta0 / 10**exponent)}e{exponent}_T{T0:.0f}"


for eta0 in GRID_ETA:
    for T0 in GRID_T0:
        RUNS[grid_name(eta0, T0)] = dict(T_mantle_0=T0, ice_eta0=eta0, shell_convection=True, mantle="dry")
        # the same grid with tides (gridtides_*), ~2-3 min per run instead of ~0.5 min
        RUNS["gridtides" + grid_name(eta0, T0)[4:]] = dict(T_mantle_0=T0, ice_eta0=eta0, shell_convection=True,
                                                           mantle="dry", tides=True)

if len(sys.argv) > 1 and sys.argv[1] == "--list":   # used by run_p2b_Theo.py: print the run names and stop
    print("\n".join(RUNS))
    sys.exit()

RUN = sys.argv[1] if len(sys.argv) > 1 else "run_ref_itdes"
settings = RUNS[RUN]
T_MANTLE_0 = settings["T_mantle_0"]   # [K] uniform initial mantle temperature, or "kimura" for a linear profile (section 5)
ICE_ETA0 = settings["ice_eta0"]                  # [Pa s] ice viscosity at the melting point (a stand-in for grain size)
T_CMB_KIMURA = 1723.0   # [K] initial T at the core-mantle boundary: core liquidus, H case of Kimura et al. (2026, Sec. 2.3)       
SHELL_CONVECTION = settings["shell_convection"]  # False: the ice shell only conducts
TIDES = settings.get("tides", False)             # tidal heating, Ganymede orbiting Jupiter
N_GRID = settings.get("n_grid", 20)              # grid points per conductive layer
EPISODE1 = settings.get("episode1", False)
EPISODE2 = settings.get("episode2", False)
         # eccentricity episode instead of today's orbit
MANTLE_RHEOLOGY = settings.get("mantle", "notebook")   # mantle viscosity: "notebook" (reference, ~wet olivine),
#                                                         "dry" or "wet" (olivine diffusion creep, Karato & Wu 1993)
MANTLE_ELASTIC = settings.get("mantle_elastic", False)  # True: elastic mantle for tides (Theotime's original)
NO_OCEAN = settings.get("no_ocean", False)   # True: frozen start, no ocean at t = 0 (section 4)
DR_HP = settings.get("dR_hp", 0.0)          # [m] shift of the top of the HP ice from Part 1b (sensitivity: +-50 km)
SALTY_OCEAN = settings.get("salty_ocean", False)   # True: denser (salty) ocean, 1200 kg/m^3
RHO_OCEAN = 1200.0 if SALTY_OCEAN else None        # [kg/m^3] ocean density; None: Part 1b value (section 2)
print(f"run {RUN}: {settings}")

# Eccentricity episode (Q5): Bland et al. (2009), nominal omega1/omega2 = 2 Laplace-like resonance (Q_J = 1e5):
# e rises to ~0.015 after resonance entry at 180 Ma; the satellites leave the resonance at 3.75 Ga
E_EPISODE1 = 0.015
T1_EPISODE_START, T1_EPISODE_END = 0.18e9 * YR, 3.75e9 * YR

E_EPISODE2 = 0.07
k2_over_Q=1.102e-5
k2_j=0.38
Q_j=k2_j/k2_over_Q
T2_EPISODE_START= 0.18e9 * YR
T2_EPISODE_END = T2_EPISODE_START + 1.1e4 * Q_j * YR   # ~1e4 Q_J yr in resonance + ~1e3 Q_J yr to leave it (Showman & Malhotra 1997, Fig. 2)

####
# 2. Geometry of Part 1b (source: p1b_model)
####

p_geo = dict(ref, R_hp=ref["R_hp"] + DR_HP)   # Part 1b parameters, with the HP ice top shifted by DR_HP
if RHO_OCEAN is not None:
    p_geo["rho_ocean"] = RHO_OCEAN            # salty ocean: the deep radii below are refit with this density
R_core, R_rock = fit_deep_radii(p_geo)   # [m] core and rock radii fitted to M and C/MR^2 = 0.3161

R_hp = p_geo["R_hp"]                   # [m] top of HP ice = ocean floor; a DelfTIDE ocean only moves its top


####
# 3. Materials. Every property is a function of T or a constant. Deep copies, so the DelfTIDE defaults stay untouched
#    (source: course notebook and Matteo's 2a; values from Part 1b where they exist)
####

# Rock mantle: CI chondrite of DelfTIDE (k = 2.4 W/m/K, c_p = 1100 J/kg/K, alpha = 5e-5 1/K)
rock = copy.deepcopy(CI_chondrite_Bagheri)
rock["density"] = MaterialProperty.from_constant_value(ref["rho_mantle"])   # 3250 kg/m^3 of Part 1b, not 3100
rock["radioactive_species"] = RadioactiveSpecies.from_default_species("CI")  # U, Th, K (Hussmann et al. 2010)
rock["elastic_shear_modulus"] = MaterialProperty.from_constant_value(ref["mu_mantle"])   # used by both tidal rheologies

# Mantle viscosity: one of three laws, chosen by the "mantle" setting of the run (section 1)
if MANTLE_RHEOLOGY == "notebook":
    # Course notebook law: eta = 1e19 Pa s at 1500 K, l_a = 27 (Ea = l_a R T0 = 337 kJ/mol).
    # Close to wet olivine diffusion creep with 1 mm grains (factor ~1.5 at 1500 K)
    rock["viscosity"] = ArrheniusViscosity(eta0=1e19, l_a=27, T0=1500.0, eta_max=1e40)
elif MANTLE_RHEOLOGY in ("dry", "wet"):
    # Olivine diffusion creep, Karato & Wu (1993), as in Bland et al. (2008, Eq. 12 and Table 2):
    #   strain rate = A (tau/mu) (b/d)^p exp(-Q/(R T)),  n = 1, so the viscosity does not depend on stress (Newtonian).
    #   Pressure dependence ignored, as in Bland et al. (2008). Viscosity from the uniaxial lab law (Ranalli 1995):
    #   eta = tau / (3 strain rate) = mu / (3 A) * (d/b)^p * exp(Q/(R T))
    R_GAS = 8.314                                   # [J/mol/K] gas constant
    OLIVINE = {"dry": dict(A=8.7e15, Q=300e3),      # [1/s], [J/mol] dry diffusion creep
               "wet": dict(A=5.3e15, Q=240e3)}      # [1/s], [J/mol] wet diffusion creep
    MU_OL = 80e9      # [Pa] olivine shear modulus in the flow law (Karato & Wu 1993; not the tidal mu of Part 1b)
    B_OL = 0.5e-9     # [m] Burgers vector length (Karato & Wu 1993)
    P_OL = 2.5        # [-] grain-size exponent of diffusion creep
    D_GRAIN = 1e-3    # [m] grain size, nominal value of Bland et al. (2008)
    T_REF_OL = 1600.0 # [K] reference temperature of the Arrhenius form; any value gives the same law
    ol = OLIVINE[MANTLE_RHEOLOGY]
    ETA_OL_REF = MU_OL / (3 * ol["A"]) * (D_GRAIN / B_OL)**P_OL * np.exp(ol["Q"] / (R_GAS * T_REF_OL))   # [Pa s]
    rock["viscosity"] = ArrheniusViscosity(eta0=ETA_OL_REF, T0=T_REF_OL, Ea=ol["Q"], eta_max=1e40)   # DelfTIDE form
else:
    raise ValueError(f"unknown mantle rheology '{MANTLE_RHEOLOGY}': use 'notebook', 'dry' or 'wet'")

# Mantle rheology for the tides
if MANTLE_ELASTIC:
    rock["complex_shear_modulus"] = ElasticRheology()   # elastic (Theotime's original): the mantle cannot dissipate
else:
    rock["complex_shear_modulus"] = MaxwellRheology()   # viscoelastic (reference): the mantle can dissipate
print(f"mantle: {MANTLE_RHEOLOGY} law, {'elastic' if MANTLE_ELASTIC else 'Maxwell'} for tides; "
      f"eta(1600 K) = {rock['viscosity'].function(1600.0):.2e} Pa s, eta(2000 K) = {rock['viscosity'].function(2000.0):.2e} Pa s")


# Ice Ih shell: k = 566.8/T, c_p = 7.037 T + 185, melts at 273.15 K (DelfTIDE defaults)
T_m_Ih = ice_Ih_melting_temperature_HS04.function   # ghiaccio Ih: T_m(P) [K], P in Pa (Chizhov 1993)

ice = copy.deepcopy(ice_Ih)
ice["density"] = MaterialProperty.from_constant_value(ref["rho_ice"])        # 937 kg/m^3 of Part 1b, not 920
ice["thermal_expansivity"] = MaterialProperty.from_constant_value(1.56e-4)   # value of DelfTIDE's ice_Ih_HS04;
#   ice_Ih has none, and the Rayleigh number Ra = alpha g rho dT D^3 / (kappa eta) needs it for convection
ice["elastic_shear_modulus"] = MaterialProperty.from_constant_value(ref["mu_ice"])
ice["complex_shear_modulus"] = MaxwellRheology()
ice["melting_temperature"] = ice_Ih_melting_temperature_HS04

def ice_viscosity(T, P):
    """Arrhenius reffered to T at the fusion local pressure: at the fusion point there is ICE_ETA0."""
    exponent = 25 * (T_m_Ih(P) / T - 1)                               # l_a = 25
    return ICE_ETA0 * np.exp(np.minimum(exponent, np.log(1e30 / ICE_ETA0)))   # max 1e30 Pa s
ice["viscosity"] = MaterialProperty(ice_viscosity)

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

# IAPWS R14-08 melting curves of the high-pressure ices.
# Each entry: (T_triple [K], P_triple [Pa], a, b, P_min [Pa], P_max [Pa])
# Melting law: P/P_triple = 1 - a * (1 - (T/T_triple)**b), solved here for T.
IAPWS_HP = {"III": (251.165, 208.566e6, 0.299948, 60.0, 208.566e6, 350.1e6),
            "V":   (256.164, 350.1e6,   1.18721,  8.0,  350.1e6,   632.4e6),
            "VI":  (273.31,  632.4e6,   1.07476,  4.6,  632.4e6,   2216e6)}

def T_melt_HP(P):
    """Melting temperature [K] of ice III/V/VI at pressure P [Pa]; NaN outside 208.6 MPa - 2.216 GPa."""
    P = np.atleast_1d(np.asarray(P, dtype=float))
    T = np.full_like(P, np.nan)                      # start with NaN everywhere
    for T_s, p_s, a_, b_, p_lo, p_hi in IAPWS_HP.values():
        m = (P >= p_lo) & (P <= p_hi)                # pressures that belong to this ice phase
        T[m] = T_s * (1 - (1 - P[m] / p_s) / a_) ** (1 / b_)
    return T

# Activation parameter l_a of the HP ices, for an Arrhenius law eta ~ exp[l_a (T_m/T - 1)].
# Exact mapping from the lab law exp[(E* + P V*)/(R T)]: l_a = (E* + P V*) / (R T_m(P)).
R_GAS = 8.314          # [J/mol/K] gas constant
P_V_VI = 632.4e6       # [Pa] ice V - ice VI - liquid triple point (IAPWS R14-08)
# Durham et al. (1996, JGR 101, "Rheology of water ices V and VI"), dislocation creep:
# E* [J/mol] activation energy, V* [m^3/mol] activation volume
E_V, V_V = 136e3, 29e-6     # ice V  (n = 6)
E_VI, V_VI = 66e3, 11e-6    # ice VI (n = 4.5)

def l_a_HP(P):
    """Activation parameter l_a = (E* + P V*) / (R T_m(P)) of ice V (P < 632.4 MPa) or ice VI, P in Pa."""
    P = np.atleast_1d(np.asarray(P, dtype=float))
    E = np.where(P < P_V_VI, E_V, E_VI)      # pick ice V or ice VI values at each pressure
    V = np.where(P < P_V_VI, V_V, V_VI)
    return (E + P * V) / (R_GAS * T_melt_HP(P))

P_rock_top = 1.47e9   # [Pa] pressure at the top of the rock in the Part 1b model (base of the HP ice)
L_A_HP = float(np.mean(l_a_HP(np.linspace(P_V_VI, P_rock_top, 50))))   # mean over the ice VI part of the HP layer
print(f"HP ice: l_a = {L_A_HP:.1f} (ice VI mean); ice V at 0.55 GPa: {l_a_HP(0.55e9)[0]:.1f}")
####
# 4. Initial state (new)
####
# Water mass above the HP ice in the Part 1b-type model (ocean + ice shell), kept the same at t = 0 in both starts
rho_o = p_geo["rho_ocean"]   # [kg/m^3] ocean density (1200 for the salty ocean)
rho_i =  ref["rho_ice"]
R_ocean_ref = R - ref["D_shell"]   # [m] top of the ocean in Part 1b (2534 km)
m_water = rho_o * (R_ocean_ref**3 - R_hp**3) + rho_i * (R**3 - R_ocean_ref**3)   # water mass / (4 pi / 3)

if NO_OCEAN:
    # Frozen start: no ocean. Ice Ih is stable only above the Ih-III-liquid triple point (208.6 MPa, IAPWS R14-08),
    # so the ice shell is D_SHELL_0 = 140 km thick (base ~190 MPa) and the water below it is frozen as HP ice:
    # the HP layer is extended upward to R_hp (ice III/V lumped with the HP ice, same density 1346 kg/m^3).
    # DelfTIDE cannot melt the HP ice, so an ocean can only form at the base of the Ih shell, above R_hp.
    D_SHELL_0 = 140e3   # [m] initial ice Ih shell


    def water_mass_mismatch(R_top_hp):
        """Water mass (/ 4pi/3) of HP ice up to R_top_hp plus a D_SHELL_0 ice shell above it, minus Part 1b's."""
        return (ref["rho_hp"] * (R_top_hp**3 - R_hp**3)
                + rho_i * ((R_top_hp + D_SHELL_0)**3 - R_top_hp**3) - m_water)


    R_hp = brentq(water_mass_mismatch, R_hp, R)   # [m] new top of the HP ice (= base of the ice shell) at t = 0
    R_surf_0 = R_hp + D_SHELL_0                   # [m] surface at t = 0
    print(f"frozen start: HP ice top {R_hp / 1e3:.1f} km, surface {R_surf_0 / 1e3:.1f} km")
else:
    # Warm start: thin ice shell over a thick ocean (Bennacer et al. 2025).
    # Ocean is denser than ice, so with a thin shell the body starts smaller;
    # R comes back to the observed value when the shell reaches Part 1b's 97.2 km.
    D_SHELL_0 = 10e3   # [m] initial ice shell


    def water_mass_mismatch(R_oc):
        """Water mass (/ 4pi/3) above the HP ice for an ocean top at R_oc under a D_SHELL_0 shell, minus Part 1b's."""
        return rho_o * (R_oc**3 - R_hp**3) + rho_i * ((R_oc + D_SHELL_0)**3 - R_oc**3) - m_water


    R_ocean_0 = brentq(water_mass_mismatch, R_hp, R)   # [m] top of the ocean at t = 0 (one root between R_hp and R)
    R_surf_0 = R_ocean_0 + D_SHELL_0                   # [m] surface at t = 0

# Initial temperature at the shell base: ice Ih melting point at the base pressure
g_surf = G * M / R**2                           # [m/s^2] surface gravity (~1.43)
P_base0 = ref["rho_ice"] * g_surf * D_SHELL_0   # [Pa] pressure at the base of the initial shell (~13 MPa; frozen start ~190 MPa)
T_base0 = float(T_m_Ih(P_base0))                # [K] melting temperature there (~272.1 K; frozen start ~254 K)

####
# 5. Layers, from the centre out (source: notebook part 2, DelfTIDE Triton example, default_layers.py)
####

# Liquid core: inert (no heat flux, no evolution), liquid for the tides
core = InviscidCoreLayer(density=ref["rho_core"])
core.thermal_model.set_initial_upper_boundary_radius(R_core)

# Rock mantle: conducts, and convects once Ra > Ra_crit (defaults: gamma 10, Ra_crit 1e3, beta 0.3)
mantle = ConductiveLayer(n_grid=N_GRID, order=7, material=rock)
mantle.thermal_model.set_initial_upper_boundary_radius(R_rock)
if T_MANTLE_0 == "kimura":
    # Kimura et al. (2026, Sec. 2.3): linear from the core liquidus at the CMB to the water temperature at the top.
    # Top at T_base0 (where our HP ice starts) instead of Kimura's 300 K, so there is no jump at the rock-ice boundary
    mantle.thermal_model.set_linear_initial_temperature(T_CMB_KIMURA, T_base0)
else:
    mantle.thermal_model.set_uniform_initial_temperature(T_MANTLE_0)
mantle.thermal_model.allow_convection()

# HP ice: conducts with the effective conductivity; starts at the ocean's melting temperature.
# No allow_convection: DelfTIDE's stagnant-lid convection needs a cold lid, but the top is held at the melting point
hp = ConductiveLayer(n_grid=N_GRID, order=7, material=hp_ice)
hp.thermal_model.set_initial_upper_boundary_radius(R_hp)
hp.thermal_model.set_uniform_initial_temperature(T_base0)

# Ocean: melting temperature depending on the liquidus; only its top moves
ocean = IsothermalOceanLayer(melting_temperature=ice_Ih_melting_temperature_HS04,
                             density=p_geo["rho_ocean"])
if not NO_OCEAN:
    ocean.thermal_model.set_initial_upper_boundary_radius(R_ocean_0)   # top of the ocean at t = 0 (section 4)

# Ice Ih shell: 110 K at the surface, melting point at the base (set by the ocean)
water = copy.deepcopy(water_properties)
water["density"] = MaterialProperty.from_constant_value(p_geo["rho_ocean"])   # new melt as dense as our ocean
water["melting_temperature"] = ice_Ih_melting_temperature_HS04 

shell = ConductiveLayer(n_grid=N_GRID, order=7, material=ice,
                        top_boundary=FixedTemperatureBoundary(T_surf),
                        bottom_boundary=FluxBoundary(),
                        basal_heat_flux=True)   # tidal heat enters at the base of the shell: the dissipation peak
#                                                 is too narrow for the grid (DelfTIDE docs); same in all runs
shell.thermal_model.set_initial_upper_boundary_radius(R_surf_0)
shell.thermal_model.set_linear_initial_temperature(T_base0, T_surf)
shell.thermal_model.allow_melting(water)   # forms an ocean if the shell base melts (frozen start, or ocean frozen away)
if SHELL_CONVECTION:
    shell.thermal_model.allow_convection(   # stagnant-lid convection over the ocean once Ra > Ra_crit; below Ra_crit
        melting_point_kwargs={"conductive_below_critical": True})   # Nu is floored at 1 (Hussmann & Spohn 2004, Eq. 26)


####
# 6. Bodies and orbit (source: notebook part 2b and Matteo's 2a)
####

layers0 = [core, mantle, hp, shell] if NO_OCEAN else [core, mantle, hp, ocean, shell]   # layers at t = 0
interior = LayeredInteriorModel(layers=layers0)
if TIDES:
    jupiter = PlanetaryObject(name="Jupiter", radius=R_jup, mass=M_jup,
                              interior_model=InteriorModel(), orbital_model=OrbitalModel(), tidal_model=TidalModel())
    if EPISODE1:
        orbit = PrescribedOrbit.from_eccentricity_step(
            a=a, e_base=E_TODAY, e_max=E_EPISODE1, t_start=T1_EPISODE_START,
            duration=T1_EPISODE_END - T1_EPISODE_START, ramp=0.015e9 * YR, validate_over=[0, T_END])
    elif EPISODE2:
        orbit = PrescribedOrbit.from_eccentricity_step(
                    a=a, e_base=E_TODAY, e_max=E_EPISODE2, t_start=T2_EPISODE_START,
                    duration=T2_EPISODE_END - T2_EPISODE_START, ramp=0.015e9 * YR, validate_over=[0, T_END])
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
rho_layers = [ref["rho_core"], ref["rho_mantle"], ref["rho_hp"], p_geo["rho_ocean"], ref["rho_ice"]]   # 5 layers, with ocean
rho_layers0 = [rho for rho in rho_layers if not (NO_OCEAN and rho == p_geo["rho_ocean"])]   # layers present at t = 0
r0 = [0.0] + radii0
C0 = sum(8 / 15 * np.pi * rho_layers0[i] * (r0[i + 1]**5 - r0[i]**5) for i in range(len(rho_layers0)))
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
has_ocean = D_ocean > 0
if NO_OCEAN:   # frozen start: report when the ocean first appears
    print(f"frozen start: ocean forms at {t_out[has_ocean][0] / YR / 1e9:.3f} Gyr" if has_ocean.any()
          else "frozen start: no ocean ever forms")
i_first = np.argmax(has_ocean) if has_ocean.any() else t_out.size   # index of the first time with an ocean
frozen = ~has_ocean & (np.arange(t_out.size) > i_first)              # ocean gone after it had existed
print(f"ocean froze completely at {t_out[frozen][0] / YR / 1e9:.2f} Gyr" if frozen.any()
      else "ocean survives to today" if has_ocean.any() else "no ocean during the whole run")
print(f"convective layer in the shell from {t_shell_convects / YR / 1e9:.3f} Gyr "
      f"(kept with Nu >= 1, so Ra can still be below Ra_crit at first)" if not np.isnan(t_shell_convects)
      else "shell never convects")

# 1. Mass conservation: the freezing ocean must not create or destroy mass
M_end = interior_end.get_mass(t_end, s_end)
print(f"1. mass today {M_end:.6e} kg, rel. diff with M: {M_end / M - 1:.1e}")

# 1b. Radius and moment of inertia today vs the observations (ganymede.py: IAU radius; Gomez Casajus et al. 2022)
def verdict(n_sig):
    """Agreement with an observation, from the model-minus-observed difference in units of sigma."""
    return "OK, within 1 sigma" if abs(n_sig) <= 1 else ("within 2 sigma" if abs(n_sig) <= 2 else "OUTSIDE 2 sigma")


r_end = [0.0, R_core, R_rock, R_hp, r_ocean_end, R_end]   # [m] layer boundaries today, centre to surface
C_end = sum(8 / 15 * np.pi * rho_layers[i] * (r_end[i + 1]**5 - r_end[i]**5) for i in range(5))   # [kg m^2] polar MoI
MoI_end = C_end / (M * R**2)   # normalised with the observed R, as the value derived from gravity data
n_sig_R = (R_end - R) / sigma_R
n_sig_MoI = (MoI_end - MoI) / sigma_MoI
print(f"1b. radius today {R_end / 1e3:.1f} km vs observed {R / 1e3:.1f} +- {sigma_R / 1e3:.1f} km: "
      f"{n_sig_R:+.1f} sigma ({verdict(n_sig_R)})")
print(f"    C/(M R_obs^2) today {MoI_end:.4f} vs observed {MoI:.4f} +- {sigma_MoI:.4f}: "
      f"{n_sig_MoI:+.1f} sigma ({verdict(n_sig_MoI)}); with the model radius C/(M R^2) = {C_end / (M * R_end**2):.4f}")

# 2. Radiogenic power today, as integrated by DelfTIDE, against the value from the isotopes (section 6)
P_rad = evo.interior.total_radiogenic_heating[-1]
print(f"2. radiogenic power today {P_rad:.3e} W (from the isotopes: {P_rad_today:.3e} W)")

# 3. Shell base must stay in the ice Ih field: below the Ih-III-liquid triple point, 208.566 MPa (IAPWS R14-08)
p_shell_base = interior_end.get_pressure(t_end, s_end, np.array([r_ocean_end]))[0]
print(f"3. pressure at the shell base {p_shell_base / 1e6:.0f} MPa (limit 208.6 MPa)")

# 4. Shell thickness in conductive steady state, if all of today's radiogenic heat crossed it.
#    Spherical shell, k = C/T, no internal heating: Q = 4 pi C ln(T_m/T_s) / (1/r_ocean - 1/R)
C_ice = 566.8   # [W/m] DelfTIDE ice conductivity k = C/T
r_ocean_eq = 1 / (1 / R_end + 4 * np.pi * C_ice * np.log(T_m_Ih(p_shell_base) / T_surf) / P_rad)
print(f"4. conductive steady-state shell for Q = {P_rad:.2e} W: {(R_end - r_ocean_eq) / 1e3:.0f} km "
      f"(model: {D_shell[-1] / 1e3:.0f} km; equal only if the shell conducts and the mantle has no heat left to lose)")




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
# 8b. 2b iii and run summary: structure, events, heating, tidal response at chosen epochs, today vs JUICE (new)
####

GYR = 1e9 * YR   # [s] 1 Gyr
epochs = integ.ode_results   # one DelfTIDE epoch per interval between two events


def layer_names(epoch):
    """DelfTIDE class name of every layer of Ganymede in one epoch, centre to surface."""
    return [type(layer).__name__ for layer in ganymede_in(epoch).interior_model.layers]


def layer_label(kind, r):
    """Physical name of a layer, from its DelfTIDE class name (or diagnostics kind) and a radius r [m] inside it.
    Lid and convecting part of the mantle or of the ice shell are told apart, as are mantle and HP ice
    (both ConductiveLayer)."""
    if kind.startswith("InviscidCore"):
        return "iron core"
    if kind == "ocean" or kind.startswith("IsothermalOcean"):
        return "ocean"
    convecting = "Convective" in kind
    if r <= R_rock + 1.0:   # 1 m tolerance: a layer top sits exactly on the boundary
        return "rock mantle, convecting" if convecting else "rock mantle, conducting"
    if r <= R_hp + 1.0:
        return "HP ice"
    return "ice Ih, convecting" if convecting else "ice Ih, conducting"


def print_structure(title, epoch, t):
    """Print every layer of Ganymede at time t [s] (inside epoch): name, bottom, top and thickness."""
    s = epoch.sol(t)
    print(f"  {title}:")
    r_bottom = 0.0
    for layer in ganymede_in(epoch).interior_model.layers:
        r_top = layer.get_upper_boundary_radius(s)
        print(f"    {layer_label(type(layer).__name__, r_top):24s} {r_bottom / 1e3:7.1f} to {r_top / 1e3:7.1f} km"
              f"  ({(r_top - r_bottom) / 1e3:6.1f} km)")
        r_bottom = r_top


def event_label(old_names, new_names):
    """Short description of the event between two epochs, from the layer types before and after it."""
    if "IsothermalOceanLayer" in new_names and "IsothermalOceanLayer" not in old_names:
        return "ocean forms"
    if "IsothermalOceanLayer" in old_names and "IsothermalOceanLayer" not in new_names:
        return "ocean freezes"
    if new_names.count("MeltingPointConvectiveLayer") > old_names.count("MeltingPointConvectiveLayer"):
        return "ice shell starts convecting"
    if new_names.count("MeltingPointConvectiveLayer") < old_names.count("MeltingPointConvectiveLayer"):
        return "ice shell stops convecting"
    if len(new_names) > len(old_names):
        return "convection starts"
    if len(new_names) < len(old_names):
        return "convection stops"
    return "event"


def epoch_at(t):
    """The epoch that contains time t [s]; at an event, the epoch that starts there."""
    for epoch in reversed(epochs):
        if epoch.t[0] <= t <= epoch.t[-1]:
            return epoch
    return epochs[-1]


def tidal_response(epoch, t):
    """Complex k2 and h2 of Ganymede at time t [s] inside one epoch, from the run state (same call DelfTIDE uses
    for its k2 in time; DelfTIDE does not save h2)."""
    resp, _ = ganymede_in(epoch).tidal_model._compute_tidal_response(t, epoch.sol(t), n)
    return complex(np.squeeze(resp.k2)), complex(np.squeeze(resp.h2))


if EPISODE1 or EPISODE2:   # [s] start and end of the eccentricity episode
    t_ep0, t_ep1 = (T1_EPISODE_START, T1_EPISODE_END) if EPISODE1 else (T2_EPISODE_START, T2_EPISODE_END)

print(f"\n==== summary of run {RUN} ====")

# Structure at t = 0 (after the t = 0 events, section 7) and today
print_structure("structure at t = 0", epochs[0], epochs[0].t[0])
print_structure("structure today", epochs[-1], t_last)

# Events: every new epoch starts with one
events = [(new.t[0], event_label(layer_names(old), layer_names(new)), old, new) for old, new in zip(epochs[:-1], epochs[1:])]
print("  events:" if events else "  events: none after t = 0")
for t, label, _, _ in events:
    print(f"    {t / GYR:6.3f} Gyr  {label}  (shell {np.interp(t, t_out, D_shell) / 1e3:.1f} km)")

# Thinnest and thickest shell while the ocean exists
if has_ocean.any():
    i_min, i_max_shell = np.argmin(np.where(has_ocean, D_shell, np.inf)), np.argmax(np.where(has_ocean, D_shell, -np.inf))
    print(f"  shell over the ocean: thinnest {D_shell[i_min] / 1e3:.1f} km at {t_out[i_min] / GYR:.3f} Gyr, "
          f"thickest {D_shell[i_max_shell] / 1e3:.1f} km at {t_out[i_max_shell] / GYR:.3f} Gyr")

# Heating: peak tidal power and when, against the radiogenic power at that time
P_rad_t = evo.interior.total_radiogenic_heating
if TIDES:
    P_tid_t = evo.tidal.total_heating_k2
    i_peak = np.nanargmax(P_tid_t)
    print(f"  tidal power: peak {P_tid_t[i_peak]:.2e} W at {t_map[i_peak] / GYR:.3f} Gyr "
          f"= {P_tid_t[i_peak] / P_rad_t[i_peak]:.2f} x radiogenic ({P_rad_t[i_peak]:.2e} W); "
          f"today {P_tid_t[-1]:.2e} W = {P_tid_t[-1] / P_rad_t[-1]:.3f} x radiogenic")
    i_tid_wins = np.flatnonzero(P_tid_t > P_rad_t)
    if i_tid_wins.size:
        print(f"  tides exceed radiogenic heating from {t_map[i_tid_wins[0]] / GYR:.3f} "
              f"to {t_map[i_tid_wins[-1]] / GYR:.3f} Gyr")
    else:
        print("  tides never exceed radiogenic heating")

if TIDES:
    # k2 and h2 on the profile times (for the time-series figures); k2 must match DelfTIDE's own evo.tidal.k2
    k2_map, h2_map = np.array([tidal_response(epoch_at(t), t) for t in t_map]).T
    print(f"  check: recomputed k2 vs DelfTIDE's, max difference {np.max(np.abs(k2_map.real - evo.tidal.k2_real)):.1e}")

    # 2b iii epochs: just before and just after every event, the episode, two fixed times (the same in every run,
    # so the runs can be compared at equal age), and today
    q3 = []   # (time [s], label, epoch)
    for t, label, old, new in events:
        q3 += [(t, "before: " + label, old), (t, "after: " + label, new)]
    if EPISODE1 or EPISODE2:
        in_episode = (t_out >= t_ep0) & (t_out <= t_ep1)
        t_thin = t_out[in_episode][np.argmin(D_shell[in_episode])]   # thinnest shell during the episode
        q3 += [(t_thin, "episode: thinnest shell", epoch_at(t_thin))]
        t_after = min(t_ep1 + 0.25 * GYR, t_last)
        q3 += [(t_after, "0.25 Gyr after the episode", epoch_at(t_after))]
    # Fixed times at 1.0 and 2.0 Gyr (was 0.5): the grid check (20 vs 40 points) gives Re k2 errors up to ~20 JUICE sigma
    # before ~0.5 Gyr, ~2-4 sigma at 1 Gyr, ~1 sigma at 2 Gyr and < 0.1 sigma today
    for t_fixed in (1.0 * GYR, 2.0 * GYR):
        q3 += [(t_fixed, f"{t_fixed / GYR:.1f} Gyr", epoch_at(t_fixed))]
    q3 += [(t_last, "today", epochs[-1])]
    q3.sort(key=lambda row: row[0])

    q3_t, q3_label, q3_k2, q3_h2 = [], [], [], []
    print("\n  2b iii: tidal response at the epochs")
    print(f"    {'time':>9s}  {'epoch':30s} {'shell':>8s} {'Re k2':>7s} {'-Im k2':>9s} {'Re h2':>7s}")
    for t, label, epoch in q3:
        k2e, h2e = tidal_response(epoch, t)
        q3_t.append(t); q3_label.append(label); q3_k2.append(k2e); q3_h2.append(h2e)
        print(f"    {t / GYR:5.3f} Gyr  {label:30s} {np.interp(t, t_out, D_shell) / 1e3:5.1f} km "
              f"{k2e.real:7.4f} {-k2e.imag:9.2e} {h2e.real:7.4f}")

    # Today against what JUICE will measure. JUICE has not measured yet: the comparison is with the Part 1b model,
    # which fits today's mass, MoI and radius, in units of JUICE's expected 1-sigma errors (p1b_model.sigma)
    k2_now, h2_now = q3_k2[-1], q3_h2[-1]
    today_obs = {"Re(k2)": k2_now.real, "Re(h2)": h2_now.real, "-Im(k2)": -k2_now.imag}
    part1b_obs = tidal_observables(ref)
    print("\n  today vs the Part 1b model, in JUICE 1-sigma errors:")
    for key in observables:
        n_sig = (today_obs[key] - part1b_obs[key]) / JUICE_SIGMA[key]
        print(f"    {key:8s} model {today_obs[key]:.4g}, Part 1b {part1b_obs[key]:.4g}, "
              f"JUICE sigma {JUICE_SIGMA[key]:.1e}: {n_sig:+.1f} sigma ({verdict(n_sig)})")


####
# 9. Quick-look figures and saved results (report figures: p2b_figures.py)
####

fig, axes = PlanetaryPlotter.plot_temperature(evo, time_scale="linear")                       # notebook
PlanetaryPlotter.plot_boundaries(evo, ax=axes["ax_temp"], time_scale="linear", color="cyan")
plt.savefig(f"figures/p2bT_{RUN}_temperature.png", dpi=200)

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
plt.savefig(f"figures/p2bT_{RUN}_shell.png", dpi=200)

if TIDES:
    fig, axes = PlanetaryPlotter.plot_k2(evo, time_scale="linear")                            # notebook
    plt.savefig(f"figures/p2bT_{RUN}_k2.png", dpi=200)

# Interior structure in time, as in the course notebook (PlanetaryPlotter.plot_structure), with the layers named by
# what they are (layer_label, section 8b) instead of DelfTIDE's class names. Top: whole body; bottom: zoom on the
# hydrosphere. Triangles at the top: an ocean forms (filled) or a layer is rebuilt (open)
STRUCTURE_COLORS = {"iron core": "#6b4a3a", "rock mantle, convecting": "#c98b55", "rock mantle, conducting": "#e8c9a4",
                    "HP ice": "#8e9fc9", "ocean": "#257de0", "ice Ih, convecting": "#a8d4f2",
                    "ice Ih, conducting": "#f2f8fc"}
evo_plot = copy.copy(evo)                   # shallow copies: only layer_kind is replaced, evo stays as it is
evo_plot.interior = copy.copy(evo.interior)
evo_plot.interior.layer_kind = np.array([[layer_label(kind, r) if kind else kind for kind, r in zip(kinds_t, r_t)]
                                         for kinds_t, r_t in zip(evo.interior.layer_kind, evo.interior.radius)])
fig = plt.figure(figsize=(11, 8), constrained_layout=True)
grid = fig.add_gridspec(2, 3, width_ratios=[0.6, 8.0, 0.6], height_ratios=[1.0, 1.2])
r_top_plot = np.nanmax(evo.interior.radius) / 1e3 + 10   # [km]
for row, (y_range, title) in enumerate([((0, r_top_plot), f"{RUN}: interior structure"),
                                        ((R_hp / 1e3 - 120, r_top_plot), "zoom: HP ice, ocean and ice shell")]):
    ax_start, ax, ax_end = (fig.add_subplot(grid[row, i]) for i in range(3))
    PlanetaryPlotter.plot_structure(evo_plot, time_scale="linear", colors=STRUCTURE_COLORS, ax=ax,
                                    start_ax=ax_start, end_ax=ax_end, legend=False, ax_title=title)
    for axis in (ax_start, ax, ax_end):
        axis.set_ylim(*y_range)
    if EPISODE1 or EPISODE2:
        ax.axvspan(t_ep0 / GYR, t_ep1 / GYR, color="0.3", alpha=0.12, lw=0, label="eccentricity episode")
    if TIDES and row == 1:   # epochs of 2b iii
        for t, label, _ in q3:
            ax.axvline(t / GYR, color="0.2", ls=":", lw=0.8)
# One legend under both panels, layers listed from the surface down as they appear in the plot
present = [kind for kind in STRUCTURE_COLORS if np.any(evo_plot.interior.layer_kind == kind)]
handles = [Patch(facecolor=STRUCTURE_COLORS[kind], edgecolor="0.15", label=kind) for kind in reversed(present)]
if EPISODE1 or EPISODE2:
    handles.append(Patch(facecolor="0.3", alpha=0.12, label="eccentricity episode"))
if TIDES:
    handles.append(Line2D([], [], color="0.2", ls=":", lw=0.8, label="epochs of 2b iii (zoom)"))
fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=9, frameon=False)
plt.savefig(f"figures/p2bT_{RUN}_structure.png", dpi=200)

# Heat budget (notebook): radiogenic against tidal power, and where in the body each heats, q(r, t).
# Log colour scale, since tidal heating is concentrated in a thin warm layer (DelfTIDE docs)
fig, axes = PlanetaryPlotter.plot_heat_budget(evo, time_scale="linear", color_scale="log", figure_size=(10, 10))
plt.savefig(f"figures/p2bT_{RUN}_heat_budget.png", dpi=200)

# Everything p2b_figures.py needs, so the report figures don't need the runs again
os.makedirs("results", exist_ok=True)   # results/ is in .gitignore: the script recreates it
tides = {}
if TIDES:
    tides = dict(k2_real=evo.tidal.k2_real, k2_imag=evo.tidal.k2_imag,
                 tidal_heating=evo.tidal.total_heating, tidal_heating_k2=evo.tidal.total_heating_k2)
if EPISODE1:
    tides.update(T_episode=[T1_EPISODE_START, T1_EPISODE_END], E_episode=E_EPISODE1)   # [s], [-]
elif EPISODE2:
    tides.update(T_episode=[T2_EPISODE_START, T2_EPISODE_END], E_episode=E_EPISODE2)   # [s], [-]
if TIDES:   # 2b iii: h2 in time, and k2, h2 at the epochs (section 8b)
    tides.update(h2_real=h2_map.real, h2_imag=h2_map.imag,
                 q3_t=np.array(q3_t), q3_label=np.array(q3_label), q3_k2=np.array(q3_k2), q3_h2=np.array(q3_h2))
np.savez(f"results/p2bT_{RUN}.npz",
         t=t_out, D_shell=D_shell, D_ocean=D_ocean,                     # [s], [m], [m]: thicknesses, fine in time
         t_map=t_map, radius=evo.interior.radius,                       # [s], [m]: times and radii of the profiles
         temperature=evo.interior.temperature, viscosity=evo.interior.viscosity,   # [K], [Pa s]
         radiogenic_heating=evo.interior.total_radiogenic_heating,      # [W]
         R_core=R_core, R_rock=R_rock, R_hp=R_hp,                       # [m] fixed radii, for the figures
         t_shell_convects=t_shell_convects,
         t_events=np.array([ev[0] for ev in events]), event_labels=np.array([ev[1] for ev in events], dtype=str),
         settings=repr(settings), **tides)

if len(sys.argv) == 1:   # show the figures only when run without a name (from PyCharm), not from the terminal
    plt.show()
