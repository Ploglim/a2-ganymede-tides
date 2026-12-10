"""Ganymede constants shared by all scripts of Assignment 2. SI units.

One source of truth: import from here instead of typing values in each script,
e.g.  from ganymede import R, M
Values are from Theotime's A1 report unless marked otherwise. Each comment says:
  "Matteo: same"         -> Matteo's A1 report uses the same value
  "Matteo: <value>"      -> Matteo's A1 report uses a different value (his source)
  "NOT IN EITHER A1"     -> in neither A1 report; source given, check it before citing
Tell your partner when you change this file.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Physical constant
# ---------------------------------------------------------------------------
G = 6.67430e-11  # [m^3 kg^-1 s^-2] CODATA 2018 (Tiesinga et al. 2021). Matteo: same (+- 0.00015e-11)



# Jupiter: JPL SSD planetary physical parameters
M_jup = 1898.125e24   # [kg] +- 0.088e24, Jacobson (2013), JUP310 ephemeris
R_jup = 69911e3       # [m] mean radius +- 6 km, Archinal et al. (2018) IAU WGCCRE 2015

# ---------------------------------------------------------------------------
# Bulk observations
# ---------------------------------------------------------------------------
R = 2631.2e3  # [m] IAU mean radius (Archinal et al. 2018). Matteo: same value, cited to Anderson et al. (2001)
sigma_R = 1.7e3  # [m] Matteo: same

GM = 9887.83275e9  # [m^3 s^-2] JPL JUP365 ephemeris (JPL SSD satellite parameters).
#                    Matteo: 9887.83 +- 0.03 km^3/s^2 (Anderson et al. 2001); same to 5 digits
sigma_GM = 0.00247e9  # [m^3 s^-2] Matteo: 0.03e9

M = GM / G  # [kg] = 1.48148e23 +- 0.00003e23. Matteo: same
rho_mean = M / (4 / 3 * np.pi * R**3)  # [kg/m^3] = 1941.5 +- 3.8. Matteo: 1942 +- 4 (same, rounded)

MoI = 0.3161  # C/MR^2, Gomez Casajus et al. (2022), Sect. 5, hydrostatic-limit case
#               (zero non-hydrostaticity). Matteo: same
sigma_MoI = 0.0040  # Matteo: same. Other cases in the paper: 0.3159 +- 0.0052 (Titan-scaled),
#                     0.3156 +0.0117/-0.0133 (4x Titan); Matteo also mentions both

J2 = 133.0e-6  # +- 6.8e-6 (Gomez Casajus et al. 2022). Matteo: not in his report
C22 = 39.56e-6  # +- 1.73e-6 (Gomez Casajus et al. 2022). Matteo: not in his report

# ---------------------------------------------------------------------------
# Temperatures
# ---------------------------------------------------------------------------
T_surf = 110.0  # [K] nominal surface temperature (Vance et al. 2014). Matteo: same, same source
#                 (observed daytime range 90-160 K, Orton et al. 1996; only in Theotime's report)
T_b = 265.0  # [K] temperature at the base of the ice Ih shell, a Vance et al. (2018) scenario.
#              Matteo: 258 K (M2, melting temperature) and 258.6 K (M3, PlanetProfile)

# ---------------------------------------------------------------------------
# Orbit and rotation: NOT IN EITHER A1
# ---------------------------------------------------------------------------
P_orbit = 7.155 * 86400  # [s] Jara-Orue & Vermeersen (2016) Table 3, citing Bills (2005)
n = 2 * np.pi / P_orbit  # [rad/s] mean motion = tidal frequency (synchronous rotation);
#                          = 1.0164e-5, Table 3 gives 1.016e-5
e = 0.0013  # [-] Jara-Orue & Vermeersen (2016) Table 3, citing Baland & Van Hoolst (2010); no uncertainty.
#             Forced vs free eccentricity differ (forced ~0.0010 in some studies)
obliquity_range_deg = (0.0, 0.032, 0.155)  # [deg] values used by Jara-Orue & Vermeersen (2016) Table 3
#                                            (Bills 2005; Baland et al. 2012)
obliquity_deg = None  # [deg] TODO: choose from obliquity_range_deg (or leave out obliquity tides)
# Ganymede orbit: JPL SSD mean elements, JUP365 ephemeris (Jacobson 2021), Laplace plane, epoch J2000
a = 1070400e3         # [m] semi-major axis

# ---------------------------------------------------------------------------
# Layered interior: Theotime's A1 M1 mean model (starting point for Part 1b)
# Matteo's numbers: his M1 pure-water model with R_HP-ice = 2315 km
# ---------------------------------------------------------------------------
D_ice = 70e3  # [m] ice Ih shell, Vance et al. (2018) Table 5, T_b = 265 K.
#               Matteo: ~97 km (top of ocean at 2534 km, geometry of Jara-Orue & Vermeersen 2016)
D_ocean = 361e3  # [m] Vance et al. (2018) Table 5. Matteo: 219 km (2315-2534 km)
R_rock = 1853.3e3  # [m] top of the silicate mantle, fitted to M and MoI. Matteo: 1851.7 km
R_core = 372.1e3  # [m] fitted to M and MoI. Matteo: 498.4 km
# High-pressure ice fills R_rock ... R - D_ice - D_ocean (top at 2200.2 km). Matteo: top at 2315 km

rho_ice = 930.0  # [kg/m^3] ice Ih (Vance et al. 2014, Fig. 4a). Matteo: 937 (Jara-Orue & Vermeersen 2016)
rho_ocean = 1125.0  # [kg/m^3] pure water (Vance et al. 2014). Matteo: 1110 (mean of Vance et al. 2014)
rho_hp = 1340.0  # [kg/m^3] ice VI (Vance et al. 2014; 2018). Matteo: 1346 (Jara-Orue & Vermeersen 2016)
rho_mantle = 3325.0  # [kg/m^3] middle of 3250-3400 (A1 result: no solution above ~3400).
#                      Matteo: 3250 (Vance et al. 2014)
rho_core = 7203.0  # [kg/m^3] Fe-FeS, X_FeS = 20 % (Vance et al. 2018 Table 5).
#                    Matteo: 7030 (X_FeS = 25 %, Vance et al. 2014)

# ---------------------------------------------------------------------------
# Rheology (for the tidal model)
# Shear moduli: NOT IN EITHER A1 (neither report needed them)
# ---------------------------------------------------------------------------
mu_ice = 3.3e9  # [Pa] Tobie et al. (2025) Fig. 3. Jara-Orue & Vermeersen (2016): 3.5 GPa (range 1-10)
mu_hp = 6.6e9  # [Pa] Jara-Orue & Vermeersen (2016) Table 1 (Sohl et al. 2014); range 4.6-7.5 GPa (Sohl et al. 2002)
mu_mantle = 65e9  # [Pa] Jara-Orue & Vermeersen (2016) Table 1 (Turcotte & Schubert 2014);
#                   Tobie et al. (2025) Fig. 3: 70 GPa; range 40-100 GPa
# Core and ocean: liquid in both A1 reports (Theotime: Fe-10 wt% S, liquid for a dynamo) -> LiquidRheology()

eta_ice = 5e13  # [Pa s] ice Ih AT ITS MELTING TEMPERATURE (Vance et al. 2017, Table A.1; range 1e13-1e14).
#                 Matteo: 1e21 (the cold rigid lid of Jara-Orue & Vermeersen 2016).
#                 For tides the shell needs a cold lid + warm base (J-O & V: 20 km at 1e21, rest 1e14-1e17)
eta_hp = 1e14  # [Pa s] ice VI, lab value quoted in Vance et al. (2014). Matteo: 1e17 (Jara-Orue & Vermeersen 2016)
eta_mantle = 1e20  # [Pa s] rock near melting (Nimmo et al. 2026). Matteo: same (Jara-Orue & Vermeersen 2016)
# Andrade parameters: NOT IN EITHER A1. DelfTIDE: AndradeRheology(zeta, n); read its docstring first
andrade_n = None  # [-] TODO: exponent; Tobie et al. (2025): 0.2-0.3 for ice
andrade_zeta = None  # [-] TODO: Andrade time / Maxwell time (the course notebook uses 1.0)


# ---------------------------------------------------------------------------
# Bookkeeping: run  python ganymede.py  to see where the constants stand
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # every number defined above (a constant set to None still has to be defined)
    constants = {name: value for name, value in globals().items()
                 if not name.startswith("_") and isinstance(value, (int, float, tuple, type(None)))}

    # (nature, origin) of each constant; update this when you add or change one above
    # nature: "observed"  measured (or derived from measurements): cite it, no justification needed
    #         "assumed"   modelling choice: justify it in the report, candidate for the sensitivity study
    # origin: "same"       in both A1 reports, same value
    #         "differs"    in both A1 reports, different values -> decide with Matteo
    #         "only_theo"  only in Theotime's A1 report
    #         "literature" in neither A1 report, taken from the literature
    #         (a constant set to None is counted as "to define", whatever its origin says)
    status = {
        # observed
        "G": ("observed", "same"), "M_jup": ("observed", "literature"), "R_jup": ("observed", "literature"),
        "R": ("observed", "same"), "sigma_R": ("observed", "same"),
        "GM": ("observed", "same"), "sigma_GM": ("observed", "differs"),
        "M": ("observed", "same"), "rho_mean": ("observed", "same"),
        "MoI": ("observed", "same"), "sigma_MoI": ("observed", "same"),  # hydrostatic case is itself a choice
        "J2": ("observed", "only_theo"), "C22": ("observed", "only_theo"),
        "T_surf": ("observed", "same"),
        "P_orbit": ("observed", "literature"), "n": ("observed", "literature"), "e": ("observed", "literature"),
        "obliquity_range_deg": ("observed", "literature"), "a": ("observed", "literature"),
        # assumed
        "T_b": ("assumed", "differs"),
        "D_ice": ("assumed", "differs"), "D_ocean": ("assumed", "differs"),
        "R_rock": ("assumed", "differs"), "R_core": ("assumed", "differs"),  # fitted, but under assumed densities
        "rho_ice": ("assumed", "differs"), "rho_ocean": ("assumed", "differs"), "rho_hp": ("assumed", "differs"),
        "rho_mantle": ("assumed", "differs"), "rho_core": ("assumed", "differs"),
        "mu_ice": ("assumed", "literature"), "mu_hp": ("assumed", "literature"), "mu_mantle": ("assumed", "literature"),
        "eta_ice": ("assumed", "differs"), "eta_hp": ("assumed", "differs"), "eta_mantle": ("assumed", "same"),
        "obliquity_deg": ("assumed", "literature"),
        "andrade_n": ("assumed", "literature"), "andrade_zeta": ("assumed", "literature"),
    }

    no_status = [name for name in constants if name not in status]
    unknown = [name for name in status if name not in constants]
    to_define = [name for name in constants if constants[name] is None and name in status]
    differs = [name for name in status if status[name][1] == "differs" and name in constants]

    print(f"{len(constants)} constants in ganymede.py")
    for nature, text in [("observed", "OBSERVED (cite)"), ("assumed", "ASSUMED (justify)")]:
        names = [name for name in status if status[name][0] == nature and name in constants]
        print(f"\n{text}: {len(names)}")
        for origin, label in [("same", "same in both A1"), ("differs", "different in the A1s"),
                              ("only_theo", "only Theotime's A1"), ("literature", "not in A1, literature")]:
            group = [name for name in names if status[name][1] == origin and constants[name] is not None]
            print(f"  {label:23s} {len(group):2d}   {', '.join(group)}")
        group = [name for name in names if constants[name] is None]
        print(f"  {'still to define':23s} {len(group):2d}   {', '.join(group)}")

    print(f"\nDECIDE WITH MATTEO: {len(differs)}   {', '.join(differs)}")
    print(f"STILL TO DEFINE:    {len(to_define)}   {', '.join(to_define)}")
    if no_status:
        print(f"\nWARNING, no status given (add to the status dict): {', '.join(no_status)}")
    if unknown:
        print(f"\nWARNING, in the status dict but not defined: {', '.join(unknown)}")
