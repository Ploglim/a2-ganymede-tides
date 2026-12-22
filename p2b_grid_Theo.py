"""Part 2b ii and iii: what controls the evolution and what today's k2 shows of it. Three figures from the saved runs of p2b_evolution_Theo.py.

How to run (from the Code folder), after the runs:
    python run_p2b_Theo.py grid --max 2        the 35 grid_* runs (ice viscosity x mantle start, no tides), ~15 min
    python run_p2b_Theo.py gridtides --max 2   the same grid with tides (gridtides_* runs), ~1 h
    python p2b_grid_Theo.py gridtides          grid figure with tides  -> the report version
    python p2b_grid_Theo.py                    grid figure without tides
The one-at-a-time runs (run_*) come from: python run_p2b_Theo.py all

Figures (drawn at their print size: 6.5 in = the text width, fonts 7-8 pt)
    figures/p2bT_ii_one_at_a_time.png
        today's ice shell minus the reference (run_ref_itdes) for each one-at-a-time run, largest change on top;
        white hatched: end state not Ganymede (radius > 2 sigma or shell base beyond ice Ih), the reason on the right
    figures/p2bT_ii_grid_tides.png (tidal grid) or p2bT_ii_grid.png (no-tide grid)
        today's ice shell over the grid of ice viscosity at the melting point x initial mantle temperature
        (equal-width columns); black outline: the runs that fit Ganymede;
        markers: when the shell started to convect (the history of the shell)
    figures/p2bT_iii_grid_love.png (tidal grid only)
        today's Re(k2) and -Im(k2) over the same grid, minus the reference, in JUICE 1-sigma errors
Printed: the grid as a table (shell, ocean, radius in sigma, convection onset, flags) and the thinnest ocean today
over all runs in the figure (Q4: does the ocean survive?).
"""
import glob
import os
import re
import sys

from matplotlib import patheffects
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from ganymede import G, M, R, sigma_R   # observed mass, radius and its 1-sigma error (ganymede.py)
from p1b_model import ref               # Part 1b densities (ice shell: rho_ice)

GRID = sys.argv[1] if len(sys.argv) > 1 else "grid"   # grid of panel (b): "grid" (no tides) or "gridtides"
REFERENCE = "run_ref_itdes"   # reference run with tides (dry olivine mantle from 1600 K, ice 1e14 Pa s)
NO_TIDES = "run_ref"          # the same without tides
ETA_REF, T0_REF = 1e14, 1600.0   # [Pa s], [K] the reference choices
P_IH_MAX = 208.566e6          # [Pa] ice Ih-III-liquid triple point (IAPWS R14-08): no ice Ih at higher pressure
GYR = 3.15576e16              # [s] 1 Gyr
SIGMA_RE_K2 = 1.0e-4          # JUICE 1-sigma error of Re(k2) (Cappuccio et al. 2020)
SIGMA_IM_K2 = 6.8e-5          # JUICE 1-sigma error of Im(k2) (Cappuccio et al. 2020)

# Panel (a): the one-at-a-time runs (all with tides except NO_TIDES). Left out: the frozen start (artefact of the
# lumped HP ice, radius -19 sigma) and the eccentricity episodes (history, part of 2b iii)
ONE_AT_A_TIME = {
    "run_ice_viscosity_1": "ice η₀ = 1e13 Pa s", "run_ice_viscosity_3": "ice η₀ = 1e15 Pa s",
    "run_iceviscosity_2": "ice η₀ = 1e16 Pa s",
    "run_cold_mantle": "mantle start 300 K", "run_kimura_mantle": "Kimura mantle profile",
    "run_hot_mantle": "mantle start 2000 K", "run_wet_mantle": "wet olivine mantle",
    "run_elastic_mantle": "elastic mantle (tides)",
    "run_hp_up": "HP-ice top +50 km", "run_hp_down": "HP-ice top −50 km",
    "run_salty_ocean": "salty ocean 1200 kg/m³",
    NO_TIDES: "no tides",
}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7})   # sizes as printed (6.5 in wide), as p2b_figures_Theo.py


def load(name):
    """Saved results of one run, or None if it has not been made yet."""
    path = f"results/p2bT_{name}.npz"
    if not os.path.exists(path):
        print(f"  (skipped: {path} not found)")
        return None
    return dict(np.load(path, allow_pickle=False))


def load_grid(prefix):
    """Grid runs, found from their file names results/p2bT_<prefix>_eta<m>e<exp>_T<T0>.npz:
    dict (eta0 [Pa s], T0 [K]) -> run."""
    runs = {}
    for path in glob.glob(f"results/p2bT_{prefix}_eta*_T*.npz"):
        m, exponent, T0 = re.search(rf"{prefix}_eta(\d+)e(\d+)_T(\d+)\.npz$", path.replace("\\", "/")).groups()
        runs[(int(m) * 10.0**int(exponent), float(T0))] = dict(np.load(path, allow_pickle=False))
    return runs


def radius_today(run):
    """Radius today [m]: top of the HP ice + ocean + ice shell."""
    return float(run["R_hp"]) + run["D_ocean"][-1] + run["D_shell"][-1]


def shell_base_pressure(run):
    """Hydrostatic pressure [Pa] at the base of today's ice shell: p = int rho_ice g(r) dr, g(r) = G M(r) / r^2,
    M(r) = the whole body minus the ice above r (same values as check 3 of the evolution script)."""
    R_top = radius_today(run)
    r = np.linspace(R_top - run["D_shell"][-1], R_top, 400)                  # [m] through the shell
    M_r = M - ref["rho_ice"] * 4 / 3 * np.pi * (R_top**3 - r**3)            # [kg] mass below r
    return ref["rho_ice"] * np.trapezoid(G * M_r / r**2, r)


def sigma_radius(run):
    """Today's radius minus the observed one, in units of its 1-sigma error."""
    return (radius_today(run) - R) / sigma_R


def flag(run):
    """Why a run's end state is not Ganymede: '' if it fits (MoI fits in every run, so it is not checked here)."""
    notes = []
    if run["D_ocean"][-1] <= 0:
        notes.append("ocean frozen")
    if shell_base_pressure(run) > P_IH_MAX:
        notes.append("beyond ice Ih")
    if abs(sigma_radius(run)) > 2:
        notes.append(f"R {sigma_radius(run):+.1f}σ")
    return ", ".join(notes)


def convection_onset(run):
    """Time [Gyr] the convecting layer appears in the ice shell (NaN: never). With conductive_below_critical the layer
    is kept once it exists (Nu >= 1), so it is still there today. A layer that appears only late (after ~1 Gyr) is
    close to critical today and carries little more heat than conduction."""
    return float(run["t_shell_convects"]) / GYR


def convects_today(run):
    """True if the ice shell has a convecting layer today (also when it was there from t = 0, which is not an event)."""
    return np.isfinite(convection_onset(run)) and run["D_ocean"][-1] > 0


os.makedirs("figures", exist_ok=True)
ref_run = load(REFERENCE)
if ref_run is None:
    raise SystemExit(f"the reference run is needed: python p2b_evolution_Theo.py {REFERENCE}")
D_ref = ref_run["D_shell"][-1] / 1e3   # [km]

grid = load_grid(GRID)            # panel (b)
etas = sorted({key[0] for key in grid})
T0s = sorted({key[1] for key in grid})
print(f"{GRID}: {len(grid)} runs, {len(etas)} ice viscosities x {len(T0s)} mantle temperatures")


####
# Figure 1: one at a time, today's shell minus the reference, largest change on top
####

fig, ax1 = plt.subplots(figsize=(6.5, 2.7), layout="constrained")
bars = []   # (label, change in shell [km], flag)
oceans = [ref_run["D_ocean"][-1]]   # [m] today's ocean in every run of the figures (Q4)
for name, label in ONE_AT_A_TIME.items():
    run = load(name)
    if run is not None:
        bars.append((label, run["D_shell"][-1] / 1e3 - D_ref, flag(run)))
        oceans.append(run["D_ocean"][-1])
bars.sort(key=lambda bar: abs(bar[1]))   # smallest first: barh draws from the bottom
y = np.arange(len(bars))
for yi, (label, dD, note) in zip(y, bars):
    # grey: end state fits Ganymede; white hatched: it does not
    ax1.barh(yi, dD, color="0.45" if not note else "white", edgecolor="0.25", hatch="//" if note else None)
    ax1.text(dD + (1.0 if dD >= 0 else -1.0), yi, f"{dD:+.1f}", va="center", ha="left" if dD >= 0 else "right",
             fontsize=7)
    if note:   # why the end state is not Ganymede: right of the axes, as in p2bT_iii_today
        ax1.text(1.02, yi, note, transform=ax1.get_yaxis_transform(), va="center", fontsize=7)
ax1.axvline(0, color="k", lw=0.8)
ax1.set_yticks(y, [bar[0] for bar in bars])
span = max(abs(bar[1]) for bar in bars)
ax1.set_xlim(-1.3 * span, 1.3 * span)   # room for the value labels at the bar ends
ax1.set_xlabel(f"today's ice shell − reference ({D_ref:.1f} km)  [km]")
fig.legend(handles=[Patch(facecolor="0.45", edgecolor="0.25", label="end state fits Ganymede"),
                    Patch(facecolor="white", edgecolor="0.25", hatch="//",
                          label="does not fit (reason on the right)")],
           loc="outside lower center", ncol=2, frameon=False)
plt.savefig("figures/p2bT_ii_one_at_a_time.png", dpi=300)

####
# Grid figures: ice viscosity x initial mantle temperature, equal-width columns
####

if grid:
    x = np.arange(len(etas))   # column index (equal widths: 1e15 and 1e16 would otherwise take a quarter of the panel)
    fits = np.array([[(eta, T0) in grid and not flag(grid[(eta, T0)]) for eta in etas] for T0 in T0s])
    # Cell edges as pcolormesh with shading="nearest": halfway between the grid points
    T_mid = (np.array(T0s[1:]) + np.array(T0s[:-1])) / 2
    T_edges = np.concatenate([[2 * T0s[0] - T_mid[0]], T_mid, [2 * T0s[-1] - T_mid[-1]]])
    x_edges = np.arange(len(etas) + 1) - 0.5


def grid_panel(ax, values, cmap, norm, number_format=None):
    """One grid panel: the values as colours, a black outline around the runs that fit Ganymede, and the reference
    choices as a star. With number_format, each cell also gets its value, centred in the cell (the reference cell
    gets "ref" instead of the star, which would cover the number)."""
    ax.pcolormesh(x, T0s, values, shading="nearest", cmap=cmap, norm=norm)
    for j in range(len(T0s)):
        for i in range(len(etas)):
            if fits[j, i]:   # outline: the sides of a fitting cell that border a non-fitting cell or the edge
                for di, dj, xs, ys in [(-1, 0, [x_edges[i]] * 2, T_edges[j:j + 2]),
                                       (1, 0, [x_edges[i + 1]] * 2, T_edges[j:j + 2]),
                                       (0, -1, x_edges[i:i + 2], [T_edges[j]] * 2),
                                       (0, 1, x_edges[i:i + 2], [T_edges[j + 1]] * 2)]:
                    ii, jj = i + di, j + dj
                    if not (0 <= ii < len(etas) and 0 <= jj < len(T0s)) or not fits[jj, ii]:
                        ax.plot(xs, ys, "k-", lw=2, solid_capstyle="projecting")
            if number_format:
                # centred in the cell (the cells are not all equally tall: T0 steps of 150 and 200 K), in black or
                # white, whichever reads better on the cell colour
                rgb = np.array(plt.get_cmap(cmap)(norm(values[j, i]))[:3])
                light = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] > 0.45
                is_ref = (etas[i], T0s[j]) == (ETA_REF, T0_REF)
                ax.text(i, (T_edges[j] + T_edges[j + 1]) / 2, "ref" if is_ref else number_format.format(values[j, i]),
                        ha="center", va="center", fontsize=7, color="k" if light else "white")
    if (ETA_REF, T0_REF) in grid and not number_format:
        ax.plot(etas.index(ETA_REF), T0_REF, "*", ms=11, mfc="none", mec="orange", mew=1.2)
    ax.set_xticks(x, [f"{eta:.0e}".replace("e+", "e") for eta in etas])
    ax.set(xlabel="ice viscosity at the melting point η₀ (Pa s)", ylabel="initial mantle temperature (K)")


####
# Figure 2: today's ice shell over the grid, with the convection history of the shell
####

if grid:
    fig, ax2 = plt.subplots(figsize=(6.5, 3.3), layout="constrained")
    D = np.array([[grid[(eta, T0)]["D_shell"][-1] / 1e3 for eta in etas] for T0 in T0s])   # [km], rows: T0
    norm = Normalize(D.min(), D.max())
    grid_panel(ax2, D, "viridis", norm)
    fig.colorbar(plt.cm.ScalarMappable(norm, "viridis"), ax=ax2, label="today's ice shell (km)", pad=0.02)
    for (eta, T0), run in grid.items():
        i = etas.index(eta)
        # history of the shell: filled circle = convects from early on (< 1 Gyr); half-filled = only later
        # (close to critical today); cross = only conducts. Black with a thin white rim, so they read on any colour
        rim = [patheffects.withStroke(linewidth=2.2, foreground="white")]
        if not convects_today(run):
            ax2.plot(i, T0, "x", ms=4, color="k", mew=1, path_effects=rim)
        elif convection_onset(run) < 1.0:
            ax2.plot(i, T0, "o", ms=4, mfc="k", mec="k", path_effects=rim)
        else:
            ax2.plot(i, T0, "o", ms=4, fillstyle="bottom", mfc="k", mfcalt="white", mec="k", path_effects=rim)
    if GRID == "grid":
        ax2.set_title("no tides", loc="right")
    fig.legend(handles=[
        Line2D([], [], color="k", lw=2, label="fits Ganymede (radius within 2σ,\nshell base in ice Ih)"),
        Line2D([], [], ls="", marker="*", ms=9, mfc="none", mec="orange", label="reference"),
        Line2D([], [], ls="", marker="o", ms=4, mfc="k", mec="k", label="shell convects since < 1 Gyr"),
        Line2D([], [], ls="", marker="o", ms=4, fillstyle="bottom", mfc="k", mfcalt="white", mec="k",
               label="convects only since > 1 Gyr"),
        Line2D([], [], ls="", marker="x", ms=4, color="k", mew=1, label="only conducts")],
        loc="outside right center", frameon=False, handlelength=1.5)
    oceans += [run["D_ocean"][-1] for run in grid.values()]
    plt.savefig(f"figures/p2bT_ii_grid{'' if GRID == 'grid' else '_tides'}.png", dpi=300)

####
# Figure 3 (tidal grid only): today's Re(k2) and -Im(k2) over the grid, minus the reference, in JUICE 1-sigma errors.
# Shows whether runs that all fit Ganymede can be told apart by JUICE
####

if grid and "k2_real" in next(iter(grid.values())):
    re_sig = np.array([[(grid[(eta, T0)]["k2_real"][-1] - ref_run["k2_real"][-1]) / SIGMA_RE_K2 for eta in etas]
                       for T0 in T0s])
    im_sig = np.array([[(-grid[(eta, T0)]["k2_imag"][-1] + ref_run["k2_imag"][-1]) / SIGMA_IM_K2 for eta in etas]
                       for T0 in T0s])   # -Im(k2): positive = more dissipation than the reference
    fig, (ax3, ax4) = plt.subplots(1, 2, figsize=(6.5, 3.0), layout="constrained")
    for ax, values, name in [(ax3, re_sig, "Re($k_2$)"), (ax4, im_sig, "−Im($k_2$)")]:
        limit = np.abs(values).max()
        norm = Normalize(-limit, limit)   # white = the reference, blue = lower, red = higher
        grid_panel(ax, values, "RdBu_r", norm, "{:+.0f}")
        fig.colorbar(plt.cm.ScalarMappable(norm, "RdBu_r"), ax=ax, pad=0.02, label=f"{name} − reference (JUICE σ)")
    ax3.set_title("(a) Re($k_2$) today", loc="left")
    ax4.set_title("(b) −Im($k_2$) today", loc="left")
    ax4.set_ylabel("")
    ax4.tick_params(labelleft=False)
    for ax in (ax3, ax4):
        ax.tick_params(axis="x", labelsize=6.5)
    fig.legend(handles=[Line2D([], [], color="k", lw=2, label="inside: fits Ganymede (radius within 2σ, "
                                                              "shell base in ice Ih)")],
               loc="outside lower center", frameon=False, handlelength=1.5)
    plt.savefig("figures/p2bT_iii_grid_love.png", dpi=300)

####
# Figure 4 (tidal grid only): report figure, the three grids side by side with one legend underneath
####

if grid and "k2_real" in next(iter(grid.values())):
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.55), sharey=True, layout="constrained")
    limit_re, limit_im = np.abs(re_sig).max(), np.abs(im_sig).max()
    panels = [(D, "viridis", Normalize(D.min(), D.max()), "{:.0f}", "(a) ice shell today (km)"),
              (re_sig, "RdBu_r", Normalize(-limit_re, limit_re), "{:+.0f}", "(b) Re($k_2$) − ref. (JUICE σ)"),
              (im_sig, "RdBu_r", Normalize(-limit_im, limit_im), "{:+.0f}", "(c) −Im($k_2$) − ref. (JUICE σ)")]
    rows = np.arange(len(T0s))   # row index: equal heights, so the numbers fit (T0 steps are 150 and 200 K)
    i_ref, j_ref = etas.index(ETA_REF), T0s.index(T0_REF)
    for ax, (values, cmap, norm, number, title) in zip(axes, panels):
        ax.pcolormesh(x, rows, values, shading="nearest", cmap=cmap, norm=norm)
        for j in rows:
            for i in x:
                # the value, in black or white, whichever reads better on the cell colour
                rgb = np.array(plt.get_cmap(cmap)(norm(values[j, i]))[:3])
                color = "k" if 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] > 0.45 else "white"
                text = "ref" if ax is not axes[0] and (i, j) == (i_ref, j_ref) else number.format(values[j, i])
                ax.text(i, j + (0.17 if ax is axes[0] else 0), text, ha="center", va="center", fontsize=6.5, color=color)
                if ax is axes[0]:   # history of the shell, under the value
                    run = grid[(etas[i], T0s[j])]
                    if not convects_today(run):
                        ax.plot(i, j - 0.24, "x", ms=3, color=color, mew=0.9)
                    else:
                        early = convection_onset(run) < 1.0
                        ax.plot(i, j - 0.24, "o", ms=3, mec=color, mew=0.7, mfc=color if early else "none")
                if fits[j, i]:   # black outline around the runs that fit Ganymede
                    for di, dj, xs, ys in [(-1, 0, [i - 0.5] * 2, [j - 0.5, j + 0.5]), (1, 0, [i + 0.5] * 2, [j - 0.5, j + 0.5]),
                                           (0, -1, [i - 0.5, i + 0.5], [j - 0.5] * 2), (0, 1, [i - 0.5, i + 0.5], [j + 0.5] * 2)]:
                        ii, jj = i + di, j + dj
                        if not (0 <= ii < len(etas) and 0 <= jj < len(T0s)) or not fits[jj, ii]:
                            ax.plot(xs, ys, "k-", lw=2, solid_capstyle="projecting", clip_on=False)
        ax.add_patch(plt.Rectangle((i_ref - 0.44, j_ref - 0.44), 0.88, 0.88, fill=False, ec="orange", lw=1.3))   # reference
        ax.set_title(title, loc="left", fontsize=7.5)
        ax.set_xticks(x, [f"{eta:.0e}".replace("e+", "e") for eta in etas])
        ax.set_yticks(rows, [f"{T0:.0f}" for T0 in T0s])
        ax.tick_params(axis="x", labelsize=6)
    axes[0].set_ylabel("initial mantle temperature (K)")
    axes[1].set_xlabel("ice viscosity at the melting point η₀ (Pa s)")
    fig.legend(handles=[
        Line2D([], [], color="k", lw=2, label="fits Ganymede"),
        Line2D([], [], ls="", marker="s", ms=6, mfc="none", mec="orange", mew=1.3, label="reference"),
        Line2D([], [], ls="", marker="o", ms=3, color="k", label="shell convects since < 1 Gyr"),
        Line2D([], [], ls="", marker="o", ms=3, mfc="none", mec="k", mew=0.7, label="only since > 1 Gyr"),
        Line2D([], [], ls="", marker="x", ms=3, color="k", mew=0.9, label="only conducts")],
        loc="outside lower center", ncol=5, frameon=False, handlelength=1.2, columnspacing=1.2, fontsize=6.5)
    plt.savefig("figures/p2bT_grid_combined.png", dpi=300)

# Q4: does the ocean survive in every run?
oceans = np.array(oceans) / 1e3   # [km]
print(f"\nOcean today: liquid in {np.sum(oceans > 0)} of {len(oceans)} runs in the figure, "
      f"thinnest {oceans.min():.0f} km (reference {ref_run['D_ocean'][-1] / 1e3:.0f} km)")

# The grid as a table
print(f"\n  {'eta0':>7s} {'T0':>6s}  {'shell':>7s} {'ocean':>7s} {'R':>7s}  convects from  "
      f"{'Re k2':>6s} {'-Im k2':>6s} [σ vs ref]  flag")
for eta in etas:
    for T0 in T0s:
        if (eta, T0) not in grid:
            continue
        run = grid[(eta, T0)]
        print(f"  {eta:7.0e} {T0:6.0f}  {run['D_shell'][-1] / 1e3:5.1f} km {run['D_ocean'][-1] / 1e3:5.1f} km "
              f"{sigma_radius(run):+5.1f} σ  "
              f"{f'{convection_onset(run):5.2f} Gyr' if convects_today(run) else '  never  ':13s}  "
              + (f"{(run['k2_real'][-1] - ref_run['k2_real'][-1]) / SIGMA_RE_K2:+6.0f} "
                 f"{(ref_run['k2_imag'][-1] - run['k2_imag'][-1]) / SIGMA_IM_K2:+6.0f}            " if "k2_real" in run
                 else " " * 26) + flag(run))
