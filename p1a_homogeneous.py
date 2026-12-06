"""Part 1a: homogeneous Ganymede. Verification of DelfTIDE against the analytical
k2 and h2 of a homogeneous incompressible sphere (elastic and Maxwell), and the fluid limit.

Labels:  [IO]      copied unchanged from DelfTIDE examples/tidal/Io.ipynb (cells 1, 3, 4)
         [CHANGED] copied from the Io example and adapted (Io original in the comment)
         [OURS]    not in the Io example
"""
import matplotlib.pyplot as plt  # [IO]
import numpy as np  # [IO]

from delftide.interior.materials import ElasticRheology  # [OURS]
from delftide.tidal.matrix_propagator_incompressible_machinery import (  # [IO]
    TidalInterior, TidalLayer, TidalResponse)

# all Ganymede numbers come from ganymede.py, so every script uses the same values
from ganymede import G, M, R, rho_mean, n, mu_ice, mu_mantle  # [OURS]

# Ganymede always shows the same face to Jupiter, so the tide it feels repeats once per orbit:
# the forcing frequency is just the mean motion n
omega = n  # [CHANGED] Io: omega_io = 2*pi/(1.769*24*3600)
# surface gravity from G, M and R ourselves, so the analytical side doesn't borrow anything from DelfTIDE
g = G * M / R**2  # [OURS]

# ---------------------------------------------------------------------------
# A. Elastic body: DelfTIDE vs analytical  [OURS, the Io example has no elastic case]
#    k2 = 1.5/(1+mu_t), h2 = 2.5/(1+mu_t), mu_t = 19 mu/(2 rho g R)
#    (Love 1911; Munk & MacDonald 1960; Murray & Dermott 1999, ch. 4)
# ---------------------------------------------------------------------------
# two end members for the stiffness: all ice and all rock. a homogeneous Ganymede is neither,
# so we just check both
for mu in [mu_ice, mu_mantle]:
    # one layer from the centre to the surface, mean density everywhere.
    # ElasticRheology = a pure spring, no flow, so no viscosity needed. that's exactly the case the
    # textbook formula is for, so whatever difference is left can only come from the code
    layer = [TidalLayer("homogeneous", thickness=R, density=rho_mean,
                        shear_modulus=mu, rheology=ElasticRheology())]
    # stack the layers into a body. DelfTIDE works out the radii, mass and gravity here
    interior = TidalInterior("homogeneous elastic", layer)
    # put a degree-2 tide on it at frequency omega and solve how it deforms
    tides = TidalResponse(interior, omega)

    # DelfTIDE's Love numbers. complex in general, but for a pure spring the imaginary part should be 0
    k2_num = complex(tides.k2)
    h2_num = complex(tides.h2)
    # mu_t compares how stiff the material is (mu) with how hard gravity pulls it back into a sphere
    # (rho g R). big mu_t: rigid, barely deforms. small mu_t: acts like a fluid
    mu_t = 19 * mu / (2 * rho_mean * g * R)
    # textbook answer for the same body
    k2_ana = 1.5 / (1 + mu_t)
    h2_ana = 2.5 / (1 + mu_t)

    # compare the two. the errors should be at round-off level (~1e-15)
    print(f"mu = {mu / 1e9:.1f} GPa, mu_t = {mu_t:.3g}")
    print(f"  k2: DelfTIDE {k2_num.real:.6f}, analytical {k2_ana:.6f}, "
          f"rel. error {abs(k2_num.real - k2_ana) / k2_ana:.1e}, Im(k2) = {k2_num.imag:.1e} (should be 0)")
    print(f"  h2: DelfTIDE {h2_num.real:.6f}, analytical {h2_ana:.6f}, "
          f"rel. error {abs(h2_num.real - h2_ana) / h2_ana:.1e}")
    # also check that DelfTIDE built the body we think it did (same mass, same surface gravity)
    print(f"  check: DelfTIDE mass {interior.mass:.6e} kg vs M {M:.6e} kg, "
          f"g {interior.surf_gravity:.5f} vs {g:.5f} m/s2")

# ---------------------------------------------------------------------------
# B. Maxwell body: mu-eta sweep vs analytical
#    Adapted from examples/tidal/Io.ipynb, cells 3-4
#    Maxwell: mu_eff = mu / (1 - i mu/(eta omega)), same formula with mu -> mu_eff
# ---------------------------------------------------------------------------
# Maxwell = spring and dashpot in series: elastic on short timescales, flows on long ones.
# the analytical check is the same formula as in A, just with mu swapped for the complex mu_eff,
# so this tests the bit of DelfTIDE that turns a rheology into mu_eff (part A skips that bit)

# one layer again, same size and density. no rheology given, so DelfTIDE uses Maxwell by default.
# mu and eta here are only starting values, the loop below overwrites them
layers_homog = [  # [IO]
    TidalLayer(
        "Homogeneous",  # [IO]
        thickness=R,  # [CHANGED] Io: 1821.6e3
        density=rho_mean,  # [CHANGED] Io: 3.5275e3
        viscosity=1e14,  # [IO] placeholder
        shear_modulus=6e10,  # [IO] placeholder
    )
]
model_homog = TidalInterior("Ganymede (homogeneous)", layers_homog)  # [CHANGED] Io: "Io (Homogeneous)"

# grid of stiffnesses and viscosities, log-spaced because they span orders of magnitude.
# mu goes from very soft to stiffer than rock (ice 3.3 GPa and rock 65 GPa are inside),
# eta from "flows easily within one orbit" to "basically elastic over 7 days"
mu_v = np.logspace(8, 12, 30)  # [CHANGED] Io: logspace(9, 15, 10)
eta_v = np.logspace(10, 20, 30)  # [CHANGED] Io: logspace(9, 20, 10). more points for smoother contours

# empty tables to fill in: one row per mu, one column per eta
k2_num = np.zeros((len(mu_v), len(eta_v)), dtype=complex)  # [IO]
k2_ana = np.zeros((len(mu_v), len(eta_v)), dtype=complex)  # [IO]
h2_num = np.zeros((len(mu_v), len(eta_v)), dtype=complex)  # [OURS] Io only checks k2
h2_ana = np.zeros((len(mu_v), len(eta_v)), dtype=complex)  # [OURS]

# go through every (mu, eta) pair
for i, mu in enumerate(mu_v):  # [IO]
    for j, eta in enumerate(eta_v):  # [IO]
        # change the layer in place instead of building a new one, then let DelfTIDE redo its scaling.
        # it takes its reference values from the layer, so this has to be called after every change
        model_homog.layers[0].mu = mu  # [IO]
        model_homog.layers[0].eta = eta  # [IO]
        model_homog.normalize_parameters()  # [IO]

        # solve the tide for this pair and store DelfTIDE's Love numbers
        t = TidalResponse(model_homog, omega)  # [CHANGED] Io: omega_io
        k2_num[i, j] = t.k2.item()  # [IO]
        h2_num[i, j] = t.h2.item()  # [OURS]

        # analytical side. mu_eff is the Maxwell modulus at our frequency: close to mu when eta is huge
        # (elastic), close to zero when eta is small (fluid). its imaginary part is what makes the lag
        mu_eff = mu / (1 - 1j * mu / (eta * omega))  # [CHANGED] Io: omega_io
        # same scaling as in A (19/2 * mu_nd is mu_t), just with mu_eff instead of mu
        mu_nd = mu_eff / (R * rho_mean * g)  # [CHANGED] Io: model_homog.radius * rho_avg * surf_gravity
        k2_ana[i, j] = (3 / 2) / (1 + 19 / 2 * mu_nd)  # [IO]
        h2_ana[i, j] = (5 / 2) / (1 + 19 / 2 * mu_nd)  # [OURS]

# lowest viscosity = the body has loads of time to flow during one tidal cycle, so it should
# behave like a fluid and land on k2 = 3/2, h2 = 5/2  [OURS]
print(f"\nFluid limit (eta = {eta_v[0]:.0e} Pa s): k2 = {k2_num[:, 0].real.min():.5f} to "
      f"{k2_num[:, 0].real.max():.5f} (expected 1.5), h2 = {h2_num[:, 0].real.min():.5f} to "
      f"{h2_num[:, 0].real.max():.5f} (expected 2.5)")

# 3x3 figure: numerical | analytical | relative error, for Re(k2), -Im(k2) and Re(h2).
# the first two columns are log10 of the value so the colour scale stays readable
fig, axes = plt.subplots(3, 3, figsize=(13, 12))  # [CHANGED] Io: (2, 3), figsize=(13, 8); extra row for h2
datasets = [  # [IO] first two rows
    (np.log10(k2_num.real), r"Re($k_2$) Numerical"),
    (np.log10(k2_ana.real), r"Re($k_2$) Analytical"),
    ((k2_ana.real - k2_num.real) / k2_num.real, r"Relative error Re($k_2$)"),
    (np.log10(-k2_num.imag), r"$-$Im($k_2$) Numerical"),
    (np.log10(-k2_ana.imag), r"$-$Im($k_2$) Analytical"),
    ((k2_ana.imag - k2_num.imag) / k2_num.imag, r"Relative error Im($k_2$)"),
    (np.log10(h2_num.real), r"Re($h_2$) Numerical"),  # [OURS] third row
    (np.log10(h2_ana.real), r"Re($h_2$) Analytical"),
    ((h2_ana.real - h2_num.real) / h2_num.real, r"Relative error Re($h_2$)"),
]
# same settings for every panel: x = log viscosity, y = log stiffness
for ax, (data, title) in zip(axes.flat, datasets):  # [IO]
    c = ax.contourf(np.log10(eta_v), np.log10(mu_v), data, levels=50)
    fig.colorbar(c, ax=ax)
    ax.set_xlabel(r"$\log_{10}(\eta)$ [Pa s]")
    ax.set_ylabel(r"$\log_{10}(\mu)$ [Pa]")
    ax.set_title(title)
fig.suptitle(r"Homogeneous Ganymede: $k_2$, $h_2$ sweep", fontsize=14, y=1.01)  # [CHANGED] Io: "Homogeneous Io"
plt.tight_layout()  # [IO]
# save with the other report figures (run the script from the Code folder)
fig.savefig("figures/p1a_maxwell_verification.png", dpi=200, bbox_inches="tight")  # [OURS]
plt.show()  # [OURS]
