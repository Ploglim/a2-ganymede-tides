"""Part 1a: k2 of a homogeneous Ganymede against viscosity, Maxwell and Andrade (report figure, replaces two older ones).

Labels:  [MATTEO]  copied from 1A_Matteo.py (sweep behind his Maxwell vs Andrade figure)
         [CHANGED] copied from 1A_Matteo.py and adapted (original in the comment)
         [NEW]     not in 1A_Matteo.py

Run from the Code folder (a few seconds):  python p1a_figure.py
Makes figures/p1a_love_vs_eta.png. h2 isn't drawn: for a homogeneous incompressible body h2 = 5/3 k2 (checked below).
"""
import matplotlib.pyplot as plt  # [MATTEO]
import numpy as np  # [MATTEO]
from matplotlib.lines import Line2D  # [NEW]
from matplotlib.patches import Patch  # [NEW]

from delftide.interior.materials import AndradeRheology, MaxwellRheology  # [MATTEO]
from delftide.tidal.matrix_propagator_incompressible_machinery import (  # [MATTEO]
    TidalInterior, TidalLayer, TidalResponse)

from ganymede import G, M, R, rho_mean, n, mu_ice, mu_mantle  # [MATTEO]

omega = n  # [rad/s] tidal frequency = mean motion (synchronous rotation)  [MATTEO]
g = G * M / R**2  # [m/s^2] surface gravity  [MATTEO]
zeta, alpha = 1, 0.3  # [-] Andrade parameters (Tobie et al. 2025)  [MATTEO]
eta_v = np.logspace(8, 24, 161)  # [Pa s]  [CHANGED] Matteo: logspace(10, 20, 100); now covers the realistic rock range

# name, shear modulus [Pa], colour, realistic viscosity range [Pa s] (the ranges of Table 2 in the report)
materials = [("ice", mu_ice, "#257de0", (1e13, 1e16)),  # [CHANGED] report colours, ranges added
             ("rock", mu_mantle, "#f47230", (1e19, 1e21))]
rheologies = [("Maxwell", MaxwellRheology(), "--"), ("Andrade", AndradeRheology(zeta, alpha), "-")]  # [MATTEO]

# Same style as the figures of 1b and 2b: drawn at print size (6.5 in = text width), 8 pt text  [NEW]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7})
fig, (ax_re, ax_im) = plt.subplots(1, 2, figsize=(6.5, 2.5), layout="constrained")

for name, mu, color, eta_range in materials:
    mu_eff = 19 * mu / (2 * rho_mean * g * R)  # [-] effective rigidity, Eq. 2 of the report
    for rheo_name, rheology, ls in rheologies:
        k2, h2 = [], []
        for eta in eta_v:  # [MATTEO] one homogeneous layer per viscosity
            layer = [TidalLayer("homogeneous", thickness=R, density=rho_mean,
                                viscosity=eta, shear_modulus=mu, rheology=rheology)]
            t = TidalResponse(TidalInterior("homogeneous", layer), omega)
            k2.append(t.k2.item())
            h2.append(t.h2.item())
        k2, h2 = np.array(k2), np.array(h2)
        ax_re.semilogx(eta_v, k2.real, color=color, ls=ls, lw=1.3)
        ax_im.loglog(eta_v, -k2.imag, color=color, ls=ls, lw=1.3)

        # Checks: fluid limit 1.5, elastic limit 1.5/(1 + mu_eff), h2/k2 = 5/3 for any rheology  [NEW]
        print(f"{name:4s} {rheo_name}: Re(k2) = {k2[0].real:.4f} at {eta_v[0]:.0e} Pa s (fluid 1.5), "
              f"{k2[-1].real:.4f} at {eta_v[-1]:.0e} Pa s (elastic {1.5 / (1 + mu_eff):.4f}), "
              f"max |h2/k2 - 5/3| = {np.max(np.abs(h2 / k2 - 5 / 3)):.0e}, "
              f"peak of -Im(k2) = {-k2.imag.min():.3f} at {eta_v[np.argmin(k2.imag)]:.1e} Pa s")

    # Maxwell peak of -Im(k2): with k2 = 1.5/(1 + mu_eff * x/(1 + x)), x = i*omega*eta/mu, the maximum is at
    # eta = mu/[omega (1 + mu_eff)], where -Im(k2) = 0.75 * mu_eff/(1 + mu_eff)  [NEW]
    eta_peak = mu / (omega * (1 + mu_eff))
    im_peak = 0.75 * mu_eff / (1 + mu_eff)
    print(f"{name:4s} analytical Maxwell peak: {im_peak:.3f} at {eta_peak:.1e} Pa s (mu/omega = {mu / omega:.1e} Pa s)")
    ax_im.plot(eta_peak, im_peak, "o", ms=4, color=color, mec="#333333", mew=0.6, zorder=5)
    for ax in (ax_re, ax_im):
        ax.axvline(mu / omega, color=color, ls=":", lw=1)  # [MATTEO] Maxwell time = 1/omega
        ax.axvspan(*eta_range, color=color, alpha=0.12, lw=0)  # [NEW] realistic viscosities

ax_re.set_ylabel("Re($k_2$)")
ax_im.set_ylabel("−Im($k_2$)")
ax_im.set_ylim(1e-6, 3)  # [CHANGED] Matteo: 1e-5 to 2
ax_re.set_title("(a)", loc="left")
ax_im.set_title("(b)", loc="left")
for ax in (ax_re, ax_im):
    ax.set_xlabel("viscosity (Pa s)")
    ax.set_xlim(eta_v[0], eta_v[-1])
    ax.set_xticks([1e8, 1e12, 1e16, 1e20, 1e24])

# One legend for both panels  [NEW]
grey = "#333333"
handles = [Line2D([], [], color=materials[0][2], lw=1.3, label="ice"),
           Line2D([], [], color=materials[1][2], lw=1.3, label="rock"),
           Line2D([], [], color=grey, lw=1.3, ls="--", label="Maxwell"),
           Line2D([], [], color=grey, lw=1.3, label="Andrade"),
           Line2D([], [], color=grey, lw=1, ls=":", label="$\\eta = \\mu/\\omega$"),
           Line2D([], [], color="0.7", marker="o", mec=grey, mew=0.6, ms=4, ls="", label="Maxwell peak"),
           Patch(color=grey, alpha=0.12, lw=0, label="realistic range")]
fig.legend(handles=handles, loc="outside lower center", ncol=7, frameon=False, columnspacing=1.2, handlelength=1.8)
fig.savefig("figures/p1a_love_vs_eta.png", dpi=300)
