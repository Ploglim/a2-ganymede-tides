# Numbers quoted in the Part 1b text that the other 1b scripts do not print.
import numpy as np

from p1b_model import ref, sigma, observables, tidal_observables

reference = tidal_observables(ref)


def show(name, change):
    """Print the Love numbers with one change to the reference, and the difference in JUICE 1-sigma errors."""
    obs = tidal_observables({**ref, **change})
    diff = {o: (obs[o] - reference[o]) / sigma[o] for o in observables}
    print(f"  {name:14s}" + "".join(f"{o} = {obs[o]:.4f} ({diff[o]:+7.1f} sigma)   " for o in observables))
    return obs


# 1b ii: at which viscosities do the changes happen?
print("ductile-ice viscosity [Pa s]:")
for eta in np.logspace(12, 17, 11):
    show(f"{eta:.1e}", {"eta_ductile": eta})
print("HP-ice viscosity [Pa s]:")
for eta in np.logspace(12, 17, 11):
    show(f"{eta:.1e}", {"eta_hp": eta})

# 1b iii, Q3: how many km of shell is an error in Re(k2) worth? Slope of Re(k2) with shell thickness at the reference
dD = 5e3  # [m]
up, down = (tidal_observables({**ref, "D_shell": ref["D_shell"] + s * dD})["Re(k2)"] for s in (1, -1))
slope = (up - down) / (2 * dD / 1e3)  # [1/km]
print(f"\nslope of Re(k2): {slope:.2e} per km of shell")
print(f"  JUICE 3 sigma                      = {3 * sigma['Re(k2)'] / abs(slope):5.1f} km of shell")
# a compressible shell raises k2 by about 1 % (Rovira-Navarro et al. 2025); DelfTIDE is incompressible
print(f"  compressible shell, +1 % in Re(k2) = {0.01 * reference['Re(k2)'] / abs(slope):5.1f} km of shell")

# Lid: 1b assumes 20 km, the thermal evolution of Part 2b gives a 56.7 km lid in a 98.3 km shell (run_ref_itdes)
print("\n98.3 km shell (Part 2b), for three lid thicknesses:")
lids = {D: show(f"lid {D / 1e3:.1f} km", {"D_shell": 98.3e3, "D_lid": D}) for D in (20e3, 40e3, 56.7e3)}
change = lids[56.7e3]["Re(k2)"] - lids[20e3]["Re(k2)"]
print(f"  lid 20 -> 56.7 km: {change / sigma['Re(k2)']:+.0f} sigma in Re(k2) = {abs(change / slope):.0f} km of shell")