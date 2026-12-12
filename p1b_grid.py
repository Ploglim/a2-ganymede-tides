# Part 1b iii: which combinations of ice-shell thickness/ductile-ice viscosity/ocean density
# match a future JUICE measurement (within its 1-sigma error)?
# "Measurement" = synthetic truth: we pretend Ganymede is our reference model (1b i), measured with the JUICE errors.
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from p1b_model import ref, sigma, observables, tidal_observables

truth = tidal_observables(ref)

# grid: same ranges as in 1b ii, ocean density as three panels
D_shell = np.linspace(30e3, 150e3, 31)    # 4 km steps
eta = np.logspace(13, 17, 33)             # 8 points per decade (reference 1e14 is on the grid)
rho_ocean = np.arange(1000.0, 1201.0, 2.0)  # J-O (2016) range, 2 kg/m3 steps (includes the reference 1110)
panels = [1000.0, 1110.0, 1200.0]             # ocean densities shown in figure 1: range ends + reference

# misfit of every grid point in units of sigma: (model - truth) / sigma
misfit = np.full((len(rho_ocean), len(eta), len(D_shell), len(observables)), np.nan)
t0 = time.perf_counter()
for i, rho in enumerate(rho_ocean):
    for j, e in enumerate(eta):
        for k, D in enumerate(D_shell):
            p = ref.copy()
            p.update({"rho_ocean": rho, "eta_ductile": e, "D_shell": D})
            result = tidal_observables(p)
            if result is None:
                continue
            misfit[i, j, k] = [(result[obs] - truth[obs]) / sigma[obs] for obs in observables]
        if i == 0 and j == 0:
            print(f"first row: {time.perf_counter() - t0:.1f} s, "
                  f"whole grid will take ~{(time.perf_counter() - t0) * len(eta) * len(rho_ocean) / 60:.1f} min")
print(f"grid done in {(time.perf_counter() - t0) / 60:.1f} min")

# For each ocean density and each viscosity, we now find the one shell thickness at which the model's Re(k2)
# equals the "measured" one. Linking all these through all viscosities makes the blue curve
k2_curve = np.full((len(rho_ocean), len(eta)), np.nan)
for i in range(len(rho_ocean)):
    for j in range(len(eta)):
        m = misfit[i, j, :, 0]
        crossings = np.where(np.sign(m[:-1]) * np.sign(m[1:]) < 0)[0]
        if len(crossings) > 1:
            print(f"warning: Re(k2) matches more than once for rho_ocean = {rho_ocean[i]}, eta = {eta[j]:.1e}")
        if len(crossings) >= 1:
            k = crossings[0]
            k2_curve[i, j] = D_shell[k] + (D_shell[k + 1] - D_shell[k]) * m[k] / (m[k] - m[k + 1])

# We now go along the blue k2 curve and see whether h2 and Im(k2) also match the measurement there.
# The points that pass are the black "all three" segment and the numbers in the printed ranges.
h2_on_curve = np.full_like(k2_curve, np.nan)
im_on_curve = np.full_like(k2_curve, np.nan)
for i in range(len(rho_ocean)):
    for j in range(len(eta)):
        if not np.isnan(k2_curve[i, j]):
            h2_on_curve[i, j] = np.interp(k2_curve[i, j], D_shell, misfit[i, j, :, 1])
            im_on_curve[i, j] = np.interp(k2_curve[i, j], D_shell, misfit[i, j, :, 2])
k2_and_h2 = np.abs(h2_on_curve) <= 1

# Im(k2) also changes by tens of sigma between neighbouring viscosities, so (as for k2) we look for where its
# misfit changes sign along the k2 curve: those interiors match both Re(k2) and Im(k2).
# Linear interpolation between the two neighbouring curve points (viscosity interpolated in log10).
solutions = []  # (ocean density, shell thickness, viscosity, h2 misfit) of each Re(k2) + Im(k2) match
for i, rho in enumerate(rho_ocean):
    m = im_on_curve[i]
    for j in np.where(m[:-1] * m[1:] < 0)[0]:
        t = m[j] / (m[j] - m[j + 1])  # fraction of the way from curve point j to j+1
        D_match = k2_curve[i, j] + t * (k2_curve[i, j + 1] - k2_curve[i, j])
        eta_match = 10 ** (np.log10(eta[j]) + t * (np.log10(eta[j + 1]) - np.log10(eta[j])))
        h2_match = h2_on_curve[i, j] + t * (h2_on_curve[i, j + 1] - h2_on_curve[i, j])
        solutions.append((rho, D_match, eta_match, h2_match))


def describe(D_values, eta_values):
    """Range of shell thickness and viscosity of the matching points, as text."""
    if len(D_values) == 0:
        return "no match in the grid"
    return (f"D_shell {np.min(D_values) / 1e3:.0f}-{np.max(D_values) / 1e3:.0f} km, "
            f"eta {np.min(eta_values):.1e}-{np.max(eta_values):.1e} Pa s")


print(f"\ntruth (reference model): D_shell = {ref['D_shell'] / 1e3:.1f} km, eta_ductile = {ref['eta_ductile']:.0e} Pa s, "
      f"rho_ocean = {ref['rho_ocean']:.0f} kg/m3")
ETA, D = np.meshgrid(eta, D_shell, indexing="ij")
for rho in panels:
    i = list(rho_ocean).index(rho)
    on_curve = ~np.isnan(k2_curve[i])
    h2_ok = np.abs(misfit[i, :, :, 1]) <= 1
    print(f"\nocean density {rho:.0f} kg/m3")
    print(f"  Re(k2) alone:        {describe(k2_curve[i][on_curve], eta[on_curve])}")
    print(f"  Re(h2) alone:        {describe(D[h2_ok], ETA[h2_ok])}")
    print(f"  Re(k2) + Re(h2):     {describe(k2_curve[i][k2_and_h2[i]], eta[k2_and_h2[i]])}")

# Re(k2) + Im(k2) matches. Check of the interpolation: run the model at each match, its misfits should be close to 0.
print("\nRe(k2) + Im(k2) matches (check run = model run at the match, misfits in sigma: Re(k2), Re(h2), -Im(k2)):")
for rho, D_match, eta_match, h2_match in solutions:
    p = ref.copy()
    p.update({"rho_ocean": rho, "eta_ductile": eta_match, "D_shell": D_match})
    check = tidal_observables(p)
    check_misfit = [(check[obs] - truth[obs]) / sigma[obs] for obs in observables]
    print(f"  rho_ocean {rho:.0f}: D_shell {D_match / 1e3:6.1f} km, eta {eta_match:.2e} Pa s, "
          f"h2 misfit {h2_match:+.2f} -> {'all three' if abs(h2_match) <= 1 else 'ruled out by h2'}   "
          f"(check run: {check_misfit[0]:+.1f}, {check_misfit[1]:+.2f}, {check_misfit[2]:+.1f})")
if not solutions:
    print("  none")

# Figure: one panel per ocean density. Bands = within 1 sigma of the truth; blue line = Re(k2) matches exactly.
colors = {"Re(k2)": "tab:blue", "Re(h2)": "tab:orange", "-Im(k2)": "tab:green"}
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
for ax, rho in zip(axes, panels):
    i = list(rho_ocean).index(rho)
    ax.contourf(D_shell / 1e3, eta, misfit[i, :, :, 1], levels=[-1, 1], colors=[colors["Re(h2)"]], alpha=0.3)
    ax.contour(D_shell / 1e3, eta, misfit[i, :, :, 2], levels=[0], colors=[colors["-Im(k2)"]], linewidths=2)
    ax.plot(k2_curve[i] / 1e3, eta, color=colors["Re(k2)"], lw=2)
    for rho_s, D_match, eta_match, h2_match in solutions:
        if rho_s == rho:
            ax.plot(D_match / 1e3, eta_match, "o", ms=9, mec="black", mfc="black" if abs(h2_match) <= 1 else "white")
    if rho == ref["rho_ocean"]:
        ax.plot(ref["D_shell"] / 1e3, ref["eta_ductile"], "*", color="red", ms=14, mec="black")
    ax.set(yscale="log", xlabel="ice-shell thickness [km]", title=f"ocean density {rho:.0f} kg/m$^3$")
axes[0].set_ylabel("ductile-ice viscosity [Pa s]")
handles = [Line2D([], [], color=colors["Re(k2)"], lw=2, label="Re(k2) = truth (band thinner than line)"),
           Patch(color=colors["Re(h2)"], alpha=0.3, label="Re(h2) within 1 sigma"),
           Line2D([], [], color=colors["-Im(k2)"], lw=2, label="-Im(k2) = truth (band thinner than line)"),
           Line2D([], [], marker="o", color="black", ms=9, ls="", label="Re(k2)+Im(k2) match, h2 within 1 sigma"),
           Line2D([], [], marker="o", mfc="white", mec="black", ms=9, ls="", label="... h2 outside 1 sigma"),]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
plt.tight_layout(rect=(0, 0.12, 1, 1))
fig.savefig("figures/p1b_grid.png", dpi=200)

# Figure 2: the Re(k2) + Im(k2) matches for every ocean density, filled where h2 is also within 1 sigma.
sol = np.array(solutions)  # columns: ocean density, shell thickness, viscosity, h2 misfit
all_ok = np.abs(sol[:, 3]) <= 1
# the matches form two branches that meet at the nose of the Im(k2) curve (~2e14 Pa s, at rho_ocean ~1103):
# below it the soft side of the dissipation peak, above it the branch near the peak
for branch, on_branch in [("soft side of the peak", sol[:, 2] < 2e14), ("near the peak", sol[:, 2] >= 2e14)]:
    ok = all_ok & on_branch
    if ok.any():
        print(f"\nall three match, {branch}: ocean density {sol[ok, 0].min():.0f}-{sol[ok, 0].max():.0f} kg/m3, "
              f"{describe(sol[ok, 1], sol[ok, 2])}")
fig2, (ax_D, ax_eta) = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
for ax, column, scale, label in [(ax_D, 1, 1e-3, "ice-shell thickness [km]"),
                                 (ax_eta, 2, 1.0, "ductile-ice viscosity [Pa s]")]:
    ax.plot(sol[all_ok, 0], sol[all_ok, column] * scale, "o", color="black", label="h2 within 1 sigma")
    ax.plot(sol[~all_ok, 0], sol[~all_ok, column] * scale, "o", mfc="white", mec="black", label="h2 outside 1 sigma")
    ax.plot(ref["rho_ocean"], [ref["D_shell"], ref["eta_ductile"]][column - 1] * scale, "*", color="red", ms=14,
            mec="black", label="truth (reference model)")
    ax.set(xlabel="ocean density [kg/m$^3$]", ylabel=label)
ax_eta.set_yscale("log")
ax_D.axhline(150, color="0.5", ls="--", lw=1, label="upper end of shell range")
for ax in (ax_D, ax_eta):
    ax.set_xlim(1000, 1200)  # full prior range of ocean density (J-O 2016): no matches below ~1103
ax_D.legend(frameon=False, loc="center left")
fig2.suptitle("Interiors matching Re(k2) and Im(k2) exactly")
plt.tight_layout()
fig2.savefig("figures/p1b_grid_ocean_density.png", dpi=200)

# Figure 3: the model itself, independent of the truth: Love numbers over the grid at the reference ocean density.
# White line = the contour equal to the truth (that is the curve used in figure 1).
i = list(rho_ocean).index(ref["rho_ocean"])
values = misfit[i] * np.array([sigma[obs] for obs in observables]) + np.array([truth[obs] for obs in observables])
fig3, axes3 = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for m, (ax, obs) in enumerate(zip(axes3, observables)):
    filled = ax.contourf(D_shell / 1e3, eta, values[:, :, m], levels=20, cmap="viridis")
    fig3.colorbar(filled, ax=ax, label=obs)
    ax.contour(D_shell / 1e3, eta, values[:, :, m], levels=[truth[obs]], colors="white", linewidths=2)
    ax.plot(ref["D_shell"] / 1e3, ref["eta_ductile"], "*", color="red", ms=14, mec="black")
    ax.set(yscale="log", xlabel="ice-shell thickness [km]", title=f"{obs}, ocean density {ref['rho_ocean']:.0f} kg/m$^3$")
axes3[0].set_ylabel("ductile-ice viscosity [Pa s]")
plt.tight_layout()
fig3.savefig("figures/p1b_grid_love_numbers.png", dpi=200)

plt.show()