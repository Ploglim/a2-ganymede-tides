"""Part 2b: report figures from Theotime's copy (results/p2bT_<run>.npz of p2b_evolution_Theo.py).
Copy of p2b_figures_Matteo.py (commit d921cf9) with: reference ice 1e14 Pa s in the labels, the three ice-viscosity
runs (1e13, 1e15, 1e16), file names p2bT_*.

Separate from p2b_figures.py (Theotime's, made for the runs of p2b_evolution.py), which stays as it is.

How to run (from the repository folder), after the runs:
    python p2b_evolution_Theo.py <run>     for every run in RUNS below (a missing run is skipped)
    python p2b_figures_Matteo.py             takes ~15 s (it recomputes the Part 1b Love numbers once)

Figures
    figures/p2bT_i_reference.png         2b i:   reference run: temperature of the outer layers, shell and ocean,
                                                 heat sources
    figures/p2bT_ii_sensitivity.png      2b ii:  shell and ocean of every run, grouped by what changes
    figures/p2bT_iii_tidal_response.png  2b iii: Re(k2), -Im(k2), Re(h2) in time, with the epochs of each run
    figures/p2bT_iii_memory.png          2b iii: the same for the history runs, minus the reference, in JUICE sigmas
    figures/p2bT_iii_today.png           2b iii: today's Love numbers of every run against the reference,
                                                 in JUICE's 1-sigma errors: does the tidal response remember?
Printed: today's Love numbers of every run, their difference from the reference in JUICE sigmas, and the spread
of the runs that differ only in their history.

Per-run figures (structure in time as in the notebook, heat budget) are made by p2b_evolution_Matteo.py itself,
because they need the full DelfTIDE results: figures/p2bT_<run>_structure.png and _heat_budget.png.
"""
import os

import astropy.units as u
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from ganymede import G, M, R, sigma_R   # observed mass, radius and its 1-sigma error (ganymede.py)
from p1b_model import observables, ref, sigma, tidal_observables   # JUICE 1-sigma errors (Cappuccio et al. 2020)

GYR = u.Gyr.to(u.s)   # [s] 1 Gyr
JUNO_MWR = (101 - 27, 101 + 27)   # [km] conductive-layer thickness from Juno MWR (Brown et al. 2023)
DETECT_SIGMA = 3.0   # a difference counts as visible to JUICE above 3 sigma (below: not distinguishable)
P_IH_MAX = 208.566e6   # [Pa] ice Ih-III-liquid triple point (IAPWS R14-08): no ice Ih at higher pressure
REFERENCE = "run_ref_itdes"   # reference run with tides (dry olivine mantle, 1600 K, ice 1e14 Pa s)
NO_TIDES = "run_ref"          # the same without tides

# Colours: the reference is always dark grey; the other runs take the categorical slots in a fixed order,
# so a run keeps its colour in every figure (frozen start = aqua, episodes = blue and orange)
REF_COLOR = "#333333"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]

# Runs grouped by what changes with respect to the reference. "history" runs start or evolve differently but end
# with the same materials and orbit: if they end with the same Love numbers, the tidal response has no memory
GROUPS = {
    "ice viscosity": {"run_ice_viscosity_1": "ice η₀ = 1e13 Pa s", "run_ice_viscosity_3": "ice η₀ = 1e15 Pa s",
                      "run_iceviscosity_2": "ice η₀ = 1e16 Pa s"},
    "mantle": {"run_wet_mantle": "wet olivine", "run_elastic_mantle": "elastic mantle (tides)",
               "run_cold_mantle": "mantle starts at 300 K", "run_hot_mantle": "mantle starts at 2000 K",
               "run_kimura_mantle": "Kimura linear mantle profile"},
    "structure": {"run_hp_up": "HP-ice top +50 km", "run_hp_down": "HP-ice top −50 km",
                  "run_no_ocean": "frozen start (no ocean)", "run_salty_ocean": "salty ocean, 1200 kg/m³"},
    "orbit": {"run_episode1": "e = 0.015, 0.18–3.75 Gyr (Bland 2009)",
              "run_episode2": "e = 0.07, ~0.4 Gyr (Showman 1997)"},
}
# The frozen start is not among them: DelfTIDE cannot melt the HP ice, so it ends with a thicker HP layer (section 4
# of p2b_evolution_Matteo.py), i.e. a different structure, not only a different history
HISTORY_RUNS = ["run_cold_mantle", "run_hot_mantle", "run_kimura_mantle", "run_episode1", "run_episode2"]
# Runs that end almost on top of another curve get a dashed line, so both stay visible
LINESTYLES = {"run_elastic_mantle": "--", "run_iceviscosity_2": "--"}   # on the reference / on ice 1e15
COLORS = {REFERENCE: REF_COLOR}
LABELS = {REFERENCE: "reference (dry mantle, 1600 K, ice 1e14 Pa s)", NO_TIDES: "reference without tides"}
for group in GROUPS.values():
    for i, (name, label) in enumerate(group.items()):
        COLORS[name], LABELS[name] = SLOTS[i], label


def load(run):
    """The saved results of one run, as a dict of arrays, or None if the run has not been made yet."""
    path = f"results/p2bT_{run}.npz"
    if not os.path.exists(path):
        print(f"  (skipped: {path} not found; run python p2b_evolution_Theo.py {run})")
        return None
    run = dict(np.load(path, allow_pickle=False))
    if "k2_real" in run and "q3_t" not in run:   # saved before section 8b existed: no h2 and no epochs
        print(f"  (skipped: {path} was made by an older version; run python p2b_evolution_Theo.py {run_name(path)})")
        return None
    return run


def run_name(path):
    """Run name from its results path."""
    return os.path.basename(path)[len("p2bT_"):-len(".npz")]


def radius_today(run):
    """Radius today [m]: top of the HP ice + ocean + ice shell."""
    return float(run["R_hp"]) + run["D_ocean"][-1] + run["D_shell"][-1]


def shell_base_pressure(run):
    """Hydrostatic pressure [Pa] at the base of today's ice shell: p = int rho_ice g(r) dr, with g(r) = G M(r) / r^2
    and M(r) the mass below r (the whole body minus the ice above r). Same values as check 3 of the evolution script."""
    R_top = radius_today(run)
    r = np.linspace(R_top - run["D_shell"][-1], R_top, 400)                  # [m] through the shell
    M_r = M - ref["rho_ice"] * 4 / 3 * np.pi * (R_top**3 - r**3)            # [kg] mass below r
    return ref["rho_ice"] * np.trapezoid(G * M_r / r**2, r)


def flag(run):
    """Why a run's end state is not Ganymede: '' if fine; ice Ih beyond its stability limit (unphysical);
    radius more than 2 sigma from the observed one (ruled out by the observation)."""
    notes = []
    if shell_base_pressure(run) > P_IH_MAX:
        notes.append("shell base beyond ice Ih limit")
    n_sig_R = (radius_today(run) - R) / sigma_R
    if abs(n_sig_R) > 2:
        notes.append(f"radius {n_sig_R:+.1f} σ")
    return "; ".join(notes)


print("loading runs:")
runs = {name: load(name) for name in [REFERENCE, NO_TIDES] + [n for g in GROUPS.values() for n in g]}
runs = {name: run for name, run in runs.items() if run is not None}
if REFERENCE not in runs:
    raise SystemExit(f"the reference run is needed: python p2b_evolution_Theo.py {REFERENCE}")
ref_run = runs[REFERENCE]
SHORT_LABELS = dict(LABELS)   # labels without the flags, for the y axis of the "today" figure
SHORT_LABELS.update({"run_episode1": "e = 0.015 episode (Bland 2009)", "run_episode2": "e = 0.07 episode (Showman 1997)"})
for name, run in runs.items():   # mark in every legend the runs whose end state is not Ganymede
    if flag(run):
        LABELS[name] = f"{LABELS[name]} [{flag(run)}]"
os.makedirs("figures", exist_ok=True)


def shell_where_ocean(run):
    """Time [Gyr] and shell thickness [km] while an ocean exists (without one, the 'shell' is the whole ice)."""
    has_ocean = run["D_ocean"] > 0
    return run["t"][has_ocean] / GYR, run["D_shell"][has_ocean] / 1e3


def shade_episode(ax, run, color):
    """Shade the eccentricity episode of a run, if it has one."""
    if "T_episode" in run:
        ax.axvspan(*(run["T_episode"] / GYR), color=color, alpha=0.10, lw=0)


####
# 2b i: the reference run
####

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)

# (a) Temperature of the outer layers (HP ice, ocean, shell). The mantle (up to ~2000 K) is left out so the colour
# scale shows the 100-350 K of the ice. The profiles are on a grid that follows the body: interpolate on one grid
r_fix = np.linspace(ref_run["R_rock"], ref_run["radius"].max(), 300)   # [m] top of the rock to the surface
T_fix = np.array([np.interp(r_fix, r, T, right=np.nan) for r, T in zip(ref_run["radius"], ref_run["temperature"])])
mesh = ax1.pcolormesh(ref_run["t_map"] / GYR, r_fix / 1e3, T_fix.T, shading="nearest", cmap="inferno",
                      vmin=100, vmax=350)
fig.colorbar(mesh, ax=ax1, label="temperature (K)", extend="max")
t = ref_run["t"] / GYR
r_ocean = (ref_run["R_hp"] + ref_run["D_ocean"]) / 1e3   # [km] top of the ocean
ax1.axhline(ref_run["R_hp"] / 1e3, color="cyan", lw=0.8)
ax1.plot(t, r_ocean, color="cyan", lw=0.8)
ax1.plot(t, r_ocean + ref_run["D_shell"] / 1e3, color="cyan", lw=0.8)
ax1.text(0.1, (ref_run["R_rock"] + ref_run["R_hp"]) / 2e3, "HP ice", color="cyan", fontsize=8)
ax1.text(0.1, (ref_run["R_hp"] / 1e3 + r_ocean[-1]) / 2, "ocean", color="cyan", fontsize=8)
ax1.set(xlabel="time (Gyr)", ylabel="radius (km)", title="(a) temperature of the outer layers")

# (b) Shell and ocean, with and without tides, against Part 1b and Juno
ax2.axhspan(*JUNO_MWR, color="0.9", lw=0, label="Juno MWR, 101 ± 27 km")
ax2.axhline(ref["D_shell"] / 1e3, color="0.5", ls=":", label=f"Part 1b shell ({ref['D_shell'] / 1e3:.1f} km)")
ax2.plot(t, ref_run["D_shell"] / 1e3, color=SLOTS[0], lw=2, label="ice shell")
ax2.plot(t, ref_run["D_ocean"] / 1e3, color=SLOTS[1], lw=2, label="ocean")
if NO_TIDES in runs:
    nt = runs[NO_TIDES]
    # drawn dark on top: with today's eccentricity the curves almost coincide with those with tides
    ax2.plot(nt["t"] / GYR, nt["D_shell"] / 1e3, color=REF_COLOR, lw=1, ls="--", label="shell and ocean, no tides")
    ax2.plot(nt["t"] / GYR, nt["D_ocean"] / 1e3, color=REF_COLOR, lw=1, ls="--")
if np.isfinite(ref_run["t_shell_convects"]):
    ax2.axvline(ref_run["t_shell_convects"] / GYR, color="0.5", ls="-.", lw=0.8, label="shell convects")
ax2.set(xlabel="time (Gyr)", ylabel="thickness (km)", title="(b) ice shell and ocean")
ax2.legend(fontsize=8)

# (c) Heat sources: radiogenic (mantle) against tidal (today's eccentricity)
ax3.semilogy(ref_run["t_map"] / GYR, ref_run["radiogenic_heating"], color=REF_COLOR, lw=2, label="radiogenic")
ax3.semilogy(ref_run["t_map"] / GYR, ref_run["tidal_heating_k2"], color=SLOTS[1], lw=2, label="tidal, e = 0.0013")
ax3.set(xlabel="time (Gyr)", ylabel="heating (W)", title="(c) heat sources")
ax3.legend(fontsize=8)
plt.savefig("figures/p2bT_i_reference.png", dpi=200)


####
# 2b ii: shell and ocean of every run, one column per group
####

fig, axes = plt.subplots(2, len(GROUPS), figsize=(18, 9.5), sharex=True, sharey="row", constrained_layout=True)
for col, (group, members) in enumerate(GROUPS.items()):
    ax_s, ax_o = axes[0, col], axes[1, col]
    ax_s.axhspan(*JUNO_MWR, color="0.9", lw=0, label="Juno MWR")
    ax_s.axhline(ref["D_shell"] / 1e3, color="0.5", ls=":", lw=1, label="Part 1b shell")
    for name in [REFERENCE] + list(members):
        if name not in runs:
            continue
        run = runs[name]
        shade_episode(ax_s, run, COLORS[name])
        shade_episode(ax_o, run, COLORS[name])
        ls = LINESTYLES.get(name, "-")
        ax_s.plot(*shell_where_ocean(run), color=COLORS[name], lw=2, ls=ls, label=LABELS[name])
        ax_o.plot(run["t"] / GYR, run["D_ocean"] / 1e3, color=COLORS[name], lw=2, ls=ls)
    ax_s.set_title(f"({'abcd'[col]}) {group}")
    ax_o.set_xlabel("time (Gyr)")
    handles, names = ax_s.get_legend_handles_labels()   # legend under the column, so it never hides a curve
    ax_o.legend(handles, names, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16))
axes[0, 0].set_ylabel("ice shell thickness (km)\n(while the ocean exists)")
axes[1, 0].set_ylabel("ocean thickness (km)")
plt.savefig("figures/p2bT_ii_sensitivity.png", dpi=200)


####
# 2b iii (1): Love numbers in time for the runs that differ only in their history, with the epochs of each run.
# (The frozen start is left out: without an ocean k2 ~ 0.05, which would flatten the scale; see its own figures)
####

tidal_runs = [name for name in [REFERENCE, "run_episode1", "run_episode2", "run_hot_mantle", "run_cold_mantle",
                                "run_kimura_mantle"] if name in runs]
quantities = [("Re(k2)", lambda r: r["k2_real"], lambda r: r["q3_k2"].real),
              ("-Im(k2)", lambda r: -r["k2_imag"], lambda r: -r["q3_k2"].imag),
              ("Re(h2)", lambda r: r["h2_real"], lambda r: r["q3_h2"].real)]
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), constrained_layout=True)
for ax, (title, series, at_epochs) in zip(axes, quantities):
    for name in tidal_runs:
        run = runs[name]
        shade_episode(ax, run, COLORS[name])
        ax.plot(run["t_map"] / GYR, series(run), color=COLORS[name], lw=2, label=LABELS[name])
        if "q3_t" in run:   # the epochs of 2b iii (events, episode, 1 and 2 Gyr, today)
            ax.plot(run["q3_t"] / GYR, at_epochs(run), "o", ms=7, mfc=COLORS[name], mec="white", mew=1.5)
    ax.set(xlabel="time (Gyr)", ylabel=title, title=title)
    if title == "-Im(k2)":
        ax.set_yscale("log")
axes[0].plot([], [], "o", color="0.4", mec="white", label="epochs of 2b iii")
axes[0].legend(fontsize=8)
plt.savefig("figures/p2bT_iii_tidal_response.png", dpi=200)


####
# 2b iii (1b): does the tidal response remember? Each history run minus the reference, in JUICE 1-sigma errors,
# over time. All runs are saved on the same 181 times (t_map). Before ~1 Gyr the grid check (20 vs 40 points) gives
# Re(k2) errors of up to ~20 sigma, so that part is shaded
####

memory_series = [("Re(k2)", lambda r: r["k2_real"]), ("-Im(k2)", lambda r: -r["k2_imag"]),
                  ("Re(h2)", lambda r: r["h2_real"])]
fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), sharey=True, constrained_layout=True)
for ax, (key, series) in zip(axes, memory_series):
    ax.axhspan(-DETECT_SIGMA, DETECT_SIGMA, color="0.9", lw=0, label=f"within {DETECT_SIGMA:g}σ (not distinguishable)")
    ax.axvspan(0, 1.0, facecolor="none", edgecolor="0.6", hatch="//", lw=0, label="before 1 Gyr: grid uncertainty up to ~20σ in Re(k2)")
    ax.axhline(0, color=REF_COLOR, lw=1)
    for name in [n for n in HISTORY_RUNS if n in runs]:
        run = runs[name]
        n_sig = (series(run) - series(ref_run)) / sigma[key]   # [sigma] on the shared times t_map
        ls = "--" if flag(run) else "-"   # dashed: end state not Ganymede
        ax.plot(run["t_map"] / GYR, n_sig, color=COLORS[name], lw=2, ls=ls, label=LABELS[name])
        fixed = [i for i, label in enumerate(run["q3_label"]) if str(label) in ("1.0 Gyr", "2.0 Gyr", "today")]
        q3 = run["q3_k2"] if "k2" in key else run["q3_h2"]
        ref_q3 = {str(l): v for l, v in zip(ref_run["q3_label"], ref_run["q3_k2"] if "k2" in key else ref_run["q3_h2"])}
        for i in fixed:   # the 2b iii epochs at equal age: 1 Gyr, 2 Gyr, today
            value = -q3[i].imag if key == "-Im(k2)" else q3[i].real
            ref_value = -ref_q3[str(run["q3_label"][i])].imag if key == "-Im(k2)" else ref_q3[str(run["q3_label"][i])].real
            ax.plot(run["q3_t"][i] / GYR, (value - ref_value) / sigma[key], "o", ms=7, mfc=COLORS[name],
                    mec="white", mew=1.5)
    ax.set_yscale("symlog", linthresh=1)   # linear within +-1 sigma, logarithmic outside
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set(xlabel="time (Gyr)", title=f"{key}: run − reference, σ = {sigma[key]:.1e}")
axes[0].set_ylabel("(run − reference) / σ_JUICE")
axes[0].plot([], [], "o", color="0.4", mec="white", label="1 Gyr, 2 Gyr, today")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=8)   # under the panels
plt.savefig("figures/p2bT_iii_memory.png", dpi=200)


####
# 2b iii (2): today's Love numbers of every run, minus the reference, in JUICE's 1-sigma errors
####

def today(run):
    """Today's Re(k2), Re(h2), -Im(k2) of a run with tides (last epoch of 2b iii)."""
    k2, h2 = run["q3_k2"][-1], run["q3_h2"][-1]
    return {"Re(k2)": k2.real, "Re(h2)": h2.real, "-Im(k2)": -k2.imag}


ref_today = today(ref_run)
part1b = tidal_observables(ref)   # the Part 1b model, which fits today's mass, MoI and radius
property_runs = [n for g in GROUPS.values() for n in g if n in runs and n not in HISTORY_RUNS]
history_runs = [n for n in HISTORY_RUNS if n in runs]
rows = history_runs + [None] + property_runs   # None: gap between the two blocks
y = np.arange(len(rows))[::-1]

fig, axes = plt.subplots(1, 3, figsize=(17, 0.42 * len(rows) + 2.2), sharey=True, constrained_layout=True)
for ax, key in zip(axes, observables):
    ax.axvspan(-DETECT_SIGMA, DETECT_SIGMA, color="0.94", lw=0, label=f"within {DETECT_SIGMA:g}σ (not distinguishable)")
    ax.axvspan(-1, 1, color="0.85", lw=0, label="within JUICE 1σ")
    ax.axvline(0, color=REF_COLOR, lw=1)
    for yi, name in zip(y, rows):
        if name is None:
            continue
        n_sig = (today(runs[name])[key] - ref_today[key]) / sigma[key]
        filled = not flag(runs[name])   # open marker: end state not Ganymede (see the label)
        ax.plot(n_sig, yi, "o", ms=8, color=REF_COLOR, mfc=REF_COLOR if filled else "white")
    ax.set_xscale("symlog", linthresh=1)   # linear within ±1 sigma, logarithmic outside
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))   # 100 instead of 10^2
    ax.set(xlabel=f"(run − reference) / σ_JUICE", title=f"{key}: reference {ref_today[key]:.4g}, "
                                                        f"σ = {sigma[key]:.1e}\n(Part 1b: {part1b[key]:.4g})")
axes[0].set_yticks([yi for yi, name in zip(y, rows) if name], [SHORT_LABELS[name] for name in rows if name])
for yi, name in zip(y, rows):   # why an end state is not Ganymede: right of the last panel, not in the y labels
    if name and flag(runs[name]):
        axes[-1].text(1.03, yi, flag(runs[name]).replace("shell base beyond ice Ih limit", "beyond ice Ih"),
                      transform=axes[-1].get_yaxis_transform(), va="center", fontsize=8, color="0.3")
axes[0].text(-0.02, y[0] + 0.6, "different history", transform=axes[0].get_yaxis_transform(), ha="right",
             fontweight="bold", fontsize=9)
if property_runs:
    axes[0].text(-0.02, y[len(history_runs) + 1] + 0.6, "different properties", ha="right", fontweight="bold",
                 fontsize=9, transform=axes[0].get_yaxis_transform())
axes[0].plot([], [], "o", ms=8, color=REF_COLOR, label="end state fits Ganymede")
axes[0].plot([], [], "o", ms=8, color=REF_COLOR, mfc="white", label="end state not Ganymede (reason on the right)")
axes[0].legend(fontsize=8, loc="lower left")
plt.savefig("figures/p2bT_iii_today.png", dpi=200)


####
# Printed: today's tidal response of every run, and the memory test
####

print(f"\n2b iii: today's tidal response, difference from the reference in JUICE 1-sigma errors")
print(f"  {'run':22s} {'shell':>8s} {'Re k2':>8s} {'Re h2':>7s} {'-Im k2':>9s}   "
      f"{'dRe k2':>7s} {'dRe h2':>7s} {'d-Im k2':>8s}  [sigma]   {'R':>7s}  flag")
for name in [REFERENCE] + history_runs + property_runs:
    obs = today(runs[name])
    d = {key: (obs[key] - ref_today[key]) / sigma[key] for key in observables}
    print(f"  {name:22s} {runs[name]['D_shell'][-1] / 1e3:5.1f} km {obs['Re(k2)']:8.4f} {obs['Re(h2)']:7.4f} "
          f"{obs['-Im(k2)']:9.2e}   {d['Re(k2)']:+7.1f} {d['Re(h2)']:+7.1f} {d['-Im(k2)']:+8.1f}   "
          f"{(radius_today(runs[name]) - R) / sigma_R:+5.1f} σ  {flag(runs[name])}")
print(f"  {'Part 1b model':22s} {ref['D_shell'] / 1e3:5.1f} km {part1b['Re(k2)']:8.4f} {part1b['Re(h2)']:7.4f} "
      f"{part1b['-Im(k2)']:9.2e}")

# Memory: runs that only differ in their history. Below DETECT_SIGMA JUICE could not tell the histories apart
for name in history_runs:
    obs = today(runs[name])
    worst = max(abs(obs[key] - ref_today[key]) / sigma[key] for key in observables)
    print(f"  memory of {name:18s}: largest difference {worst:8.1f} sigma -> "
          f"{'forgotten (JUICE cannot see it)' if worst < DETECT_SIGMA else 'remembered (JUICE could see it)'}"
          + (f"   [{flag(runs[name])}]" if flag(runs[name]) else ""))

# What a difference in Re(k2) means: Re(k2) mostly follows today's shell thickness, so a difference of one sigma
# equals a small change of shell. Slope from the runs with the same structure and materials as the reference, which
# differ only in their history (linear fit)
same_structure = [REFERENCE] + history_runs
with_ocean = [n for n in same_structure if runs[n]["D_ocean"][-1] > 0
              and shell_base_pressure(runs[n]) <= P_IH_MAX]   # leave out shells beyond the ice Ih limit
if len(with_ocean) >= 3:
    D = np.array([runs[n]["D_shell"][-1] / 1e3 for n in with_ocean])
    k2 = np.array([today(runs[n])["Re(k2)"] for n in with_ocean])
    slope = np.polyfit(D, k2, 1)[0]   # [1/km]
    print(f"  Re(k2) vs today's shell over {len(with_ocean)} runs that differ only in history: {slope:.2e} per km, so 1 JUICE sigma "
          f"= {abs(sigma['Re(k2)'] / slope):.2f} km of shell")
