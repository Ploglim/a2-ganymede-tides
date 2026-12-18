import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gamma


from delftide.interior.materials import AndradeRheology, LiquidRheology, MaxwellRheology
from delftide.tidal.matrix_propagator_incompressible_machinery import (
    TidalInterior, TidalLayer, TidalResponse)
from delftide.utility import TidalPlotter
from delftide.interior.materials import ElasticRheology

from ganymede import G, M, R, rho_mean, n, mu_ice, mu_mantle, MoI  


"""
Inputs needed:

For omega:
- Ganymede Orbital Period

For one-layer model:
- Ganymede Radius
- Ganymede Density
- Ganymede Shear Modulus
- Ganymede Viscosity

"""
omega = n
g = G * M / R**2

shear_modulus = [("ice", mu_ice), ("rock mantle", mu_mantle)]  # Two possible value of the shear modulus 

# Elastic Rheology:
# Homogeneous one-layer model (loops for both values of mu)
for name, mu in shear_modulus:
    Homogenous_elastic = [
        TidalLayer("homogeneous", thickness=R, density=rho_mean,
                   shear_modulus=mu, rheology=ElasticRheology())
    ]
    elastic_interior = TidalInterior("homogeneous elastic", Homogenous_elastic)
    tides_elastic = TidalResponse(elastic_interior, omega)
    
    k2_num = complex(tides_elastic.k2)
    h2_num = complex(tides_elastic.h2)

    #theoretical  mu
    mu_t = 19 * mu / (2 * rho_mean * g * R)

    #Analytical Love numbers for a homogeneous incompressible sphere
    k2_ana = 1.5 / (1 + mu_t)  
    h2_ana = 2.5 / (1 + mu_t) 

    print(f"Elastic Rheology:")
    print(f"Material: {name} | mu = {mu / 1e9:.1f} GPa | mu_t = {mu_t:.3g}")
    print(f"k2_num = {k2_num.real:.3g}   k2_ana = {k2_ana:.3g}   rel_err = {abs(k2_num.real - k2_ana) / k2_ana:.1e}   Im(k2) = {k2_num.imag:.1e}")
    print(f"h2_num = {h2_num.real:.3g}   h2_ana = {h2_ana:.3g}   rel_err = {abs(h2_num.real - h2_ana) / h2_ana:.1e}   Im(h2) = {h2_num.imag:.1e}\n")
    print(f"M_num = {elastic_interior.mass:.5e} kg   M_ref = {M:.5e} kg   |   g_num = {elastic_interior.surf_gravity:.5f} m/s2   g_ref = {g:.5f} m/s2\n")
     


# Andrade Rehology:

zeta=1  # Andrade parameter, dimensionless
alpha=0.3  # Andrade parameter, dimensionless


Homogenous_Andrade = [
        TidalLayer("homogeneous",
                    thickness=R, 
                    density=rho_mean,
                    viscosity=1e14,
                    shear_modulus=6e10, 
                    rheology=AndradeRheology(zeta,alpha))
    ]
Andrade_interior = TidalInterior("homogeneous Andrade", Homogenous_Andrade)


# Comparing with the analytical model for a homogenous incompressible sphere, the Love numbers are given by:
# k2 = 1.5/(1+μ̃) and h2 = 2.5/(1+μ̃) where μ̃ = 19 μ/(2 ρ g R)

mu_v = np.logspace(9, 15, 10)
eta_v = np.logspace(9, 20, 10)

k2_num = np.zeros((len(mu_v), len(eta_v)), dtype=complex)
h2_num = np.zeros((len(mu_v), len(eta_v)), dtype=complex)
k2_ana = np.zeros((len(mu_v), len(eta_v)), dtype=complex)
h2_ana = np.zeros((len(mu_v), len(eta_v)), dtype=complex)


for i, mu in enumerate(mu_v):
    for j, eta in enumerate(eta_v):
        Andrade_interior.layers[0].mu = mu
        Andrade_interior.layers[0].eta = eta
        Andrade_interior.normalize_parameters()

        t = TidalResponse(Andrade_interior, omega)
        k2_num[i, j] = t.k2.item()
        h2_num[i, j] = t.h2.item()
        mu_eff = mu / (1 - 1j * mu / (omega * eta) + (1j * zeta * (eta / mu) * omega)**(-alpha) * gamma(alpha + 1))
        mu_nd = mu_eff / (
            Andrade_interior.radius * Andrade_interior.rho_avg * Andrade_interior.surf_gravity
        )
        k2_ana[i, j] = (3 / 2) / (1 + 19 / 2 * mu_nd)
        h2_ana[i, j] = (5 / 2) / (1 + 19 / 2 * mu_nd)

fig1, axes = plt.subplots(2, 3, figsize=(13, 8))
datasets = [
    (np.log10(k2_num.real), r"Re($k_2$) Numerical"),
    (np.log10(k2_ana.real), r"Re($k_2$) Analytical"),
    ((k2_ana.real - k2_num.real) / k2_num.real, r"Relative error Re($k_2$)"),
    (np.log10(-k2_num.imag), r"$-$Im($k_2$) Numerical"),
    (np.log10(-k2_ana.imag), r"$-$Im($k_2$) Analytical"),
    ((k2_ana.imag - k2_num.imag) / k2_num.imag, r"Relative error Im($k_2$)"),
]
for ax, (data, title) in zip(axes.flat, datasets):
    c = ax.contourf(np.log10(eta_v), np.log10(mu_v), data, levels=50)
    fig1.colorbar(c, ax=ax)
    ax.set_xlabel(r"$\log_{10}(\eta)$ [Pa s]")
    ax.set_ylabel(r"$\log_{10}(\mu)$ [Pa]")
    ax.set_title(title)
fig1.suptitle(r"Homogeneous Ganymede: $k_2$ sweep", fontsize=14, y=1.01)
plt.tight_layout()


fig2, axes2 = plt.subplots(2, 3, figsize=(13, 8))
datasets_h2 = [
    (np.log10(h2_num.real), r"$\log_{10}$ Re($h_2$) Numerical"),
    (np.log10(h2_ana.real), r"$\log_{10}$ Re($h_2$) Analytical"),
    (np.abs(h2_ana.real - h2_num.real) / np.abs(h2_ana.real), r"Relative error Re($h_2$)"),
    (np.log10(-h2_num.imag), r"$\log_{10}[-$Im($h_2$)] Numerical"),
    (np.log10(-h2_ana.imag), r"$\log_{10}[-$Im($h_2$)] Analytical"),
    (np.abs(h2_ana.imag - h2_num.imag) / np.abs(h2_ana.imag), r"Relative error Im($h_2$)"),
]
for ax, (data, title) in zip(axes2.flat, datasets_h2):
    c = ax.contourf(np.log10(eta_v), np.log10(mu_v), data, levels=50)
    fig2.colorbar(c, ax=ax)
    ax.set_xlabel(r"$\log_{10}(\eta)$ [Pa s]")
    ax.set_ylabel(r"$\log_{10}(\mu)$ [Pa]")
    ax.set_title(title)
fig2.suptitle(r"Homogeneous Ganymede (Andrade): $h_2$ sweep", fontsize=14, y=1.01)
plt.tight_layout()

# omega limit check: as omega -> 0, the body should behave like a fluid and land on k2 = 3/2

Andrade_interior.layers[0].mu = mu_ice
Andrade_interior.layers[0].eta = 1e14
Andrade_interior.normalize_parameters()

omega_fluid = 1e-20  
t_fluid = TidalResponse(Andrade_interior, omega_fluid)
print(f" ω -> 0 check: k2 = {t_fluid.k2.real:.5f} (expected 1.5), "
      f"h2 = {t_fluid.h2.real:.5f} (expected 2.5)")

# Diffrence between Addrade e Maxwell Rheology:
eta_1d = np.logspace(10, 20, 100)
fig3, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

materials = [("Ice", mu_ice, "tab:blue"), ("Rock mantle", mu_mantle, "tab:orange")]
rheologies = [("Maxwell", MaxwellRheology(), "--"), ("Andrade", AndradeRheology(zeta, alpha), "-")]

for mat_name, mu, color in materials:
    for rheo_name, rheology, linestyle in rheologies:
        k2_list = []
        for viscosity in eta_1d:
            Homogenous_layer = [
                TidalLayer(
                    "homogeneous",
                    thickness=R,
                    density=rho_mean,
                    viscosity=viscosity,
                    shear_modulus=mu,
                    rheology=rheology,
                )
            ]
            interior = TidalInterior(f"homogeneous {rheo_name}", Homogenous_layer)
            t = TidalResponse(interior, omega)
            k2_list.append(t.k2.item())

        k2_arr = np.array(k2_list)
        ax1.semilogx(
            eta_1d,
            k2_arr.real,
            color=color,
            ls=linestyle,
            label=f"{mat_name} ({rheo_name}, μ = {mu / 1e9:g} GPa)",
        )
        ax2.loglog(eta_1d, -k2_arr.imag, color=color, ls=linestyle)

    ax1.axvline(mu / omega, color=color, ls=":", alpha=0.7, label=f"{mat_name}: η = μ/ω")
    ax2.axvline(mu / omega, color=color, ls=":", alpha=0.7)

ax1.set_ylabel(r"Re($k_2$)")
ax1.set_title("Maxwell vs Andrade Rheology for Homogeneous Ganymede")
ax1.grid(True, which="both", ls="--", alpha=0.4)
ax1.legend(fontsize=9)

ax2.set_xlabel(r"Viscosity $\eta$ [Pa s]")
ax2.set_ylabel(r"$-\mathrm{Im}(k_2)$")
ax2.set_ylim(1e-5, 2)
ax2.grid(True, which="both", ls="--", alpha=0.4)

plt.tight_layout()
   

# 1a ii computing Love Number from Radau-Darwin approximation

X = (25 / 4) * (1 - 1.5 * MoI) ** 2
Kf = (4 - X) / (1 + X)


print(f"Radau-Darwin approximation: k2 = {Kf:.3f} (1.5 for an homogenous body)")

k2_mod = np.abs(k2_num)
h2_mod = np.abs(h2_num)

print("=== Love Number Modulus Range across (mu, eta) Sweep ===")
print(f"|k2| range: [{np.min(k2_mod):.4e} - {np.max(k2_mod):.4e}]")
print(f"|h2| range: [{np.min(h2_mod):.4e} - {np.max(h2_mod):.4e}]")
print(f"Kamat et al. 2016:")
print(f"Subsurface ocean: |k2|=0.36-0.57  |h2|=1.1-1.7")
print(f"No subsurface ocean: |k2|=0.03-0.57  |h2|=0.05-1.7")

# 1a ii: k2 and h2 range varying eta only in the realistic range of each material
eta_ranges = {"Ice": np.logspace(13, 16, 50), "Rock mantle": np.logspace(19, 21, 50)}

print("=== Love numbers with realistic eta (mu fixed) ===")
for mat_name, mu, color in materials:
    eta_range = eta_ranges[mat_name]
    for rheo_name, rheology, linestyle in rheologies:
        k2_list = []
        h2_list = []
        for viscosity in eta_range:
            layer = [TidalLayer("homogeneous", thickness=R, density=rho_mean,
                                viscosity=viscosity, shear_modulus=mu, rheology=rheology)]
            t = TidalResponse(TidalInterior("homogeneous", layer), omega)
            k2_list.append(abs(t.k2.item()))
            h2_list.append(abs(t.h2.item()))

        print(f"{mat_name} ({rheo_name}), eta = {eta_range[0]:.0e} - {eta_range[-1]:.0e} Pa s: "
              f"|k2| = {min(k2_list):.3f} - {max(k2_list):.3f}   |h2| = {min(h2_list):.3f} - {max(h2_list):.3f}")

plt.show()