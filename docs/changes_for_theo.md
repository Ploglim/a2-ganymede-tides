# Changes to p2b_evolution.py (Matteo's copy) — log to report to Théotime

Status legend: [proposed] = discussed, not yet in Matteo's copy; [applied] = in Matteo's copy.
Lives in docs/changes_for_theo.md (repo); Claude edits this file, Matteo edits the Python.
Matteo's copy: p2b_evolution_Matteo.py (Théotime's original p2b_evolution.py untouched). This log is kept up to date by Claude.

## Melting curves
1. [applied] Ice Ih + ocean: replace constant T_MELT = 273.15 K with the pressure-dependent
   liquidus `ice_Ih_melting_temperature_HS04` (DelfTIDE built-in, valid to 208.6 MPa).
   Applied to `ice["melting_temperature"]`, `water["melting_temperature"]` and the IsothermalOceanLayer.
2. [applied] Ice viscosity referenced to T_m(P) instead of 273.15 K:
   eta = eta0 * exp(25 * (T_m(P)/T - 1)), capped at 1e30 Pa s.
3. [applied] Initial shell: base temperature = T_m(P_base) (~272 K for 10 km) instead of 273.15 K;
   HP ice initial temperature set to the same value.
4. [applied, function only] HP-ice melting curves from IAPWS R14-08 (ice III, V, VI) as a function T_melt_HP(P).
   Used for: HP viscosity referenced to its own melting curve (with a floor at eta_hp),
   check 5 extended to III/V/VI, post-hoc check of where the ocean floor should be.

## Code fixes found while editing
- [applied] `water["melting_temperature"]` was set before `water` existed (NameError): moved after `water = copy.deepcopy(water_properties)` in section 5.
- [applied] Restored `ocean.thermal_model.set_initial_upper_boundary_radius(R_ocean_0)`, lost when the ocean line was rewritten.
- [applied] Italian comments translated to English (lines 107, 118).
- Shell-base pressure at t=0: analytic rho*g*D = 13.38 MPa vs DelfTIDE get_pressure 13.53 MPa -> T_base0 differs by 0.01 K.
- Test run runB (no tides) with all changes above: completes; shell 69.8 km, ocean 273.3 km, R 2627.2 km, mass error 1e-11.

## Mantle rheology switch (applied, 16 Dec)
- [applied] New settings in RUNS: "mantle" = "notebook" (default = reference, notebook law ~ wet olivine) / "dry" / "wet"
  (Karato & Wu 1993 diffusion creep, item 9), and "mantle_elastic" = False (default, Maxwell) / True (Theotime's elastic mantle).
- [applied] rock["elastic_shear_modulus"] moved out of the if (both tidal rheologies need it).
- [applied] Reference model = notebook viscosity law + Maxwell mantle (Matteo's choice).
- [applied] Restored again `ocean.thermal_model.set_initial_upper_boundary_radius(R_ocean_0)`; check numbers 3/4 in the output fixed.
- Test, reference "ref" (T_mantle_0 2000 K, eta0_ice 1e15, tides, notebook + Maxwell): shell 69.2 km, ocean 273.9 km,
  R -2.4 sigma, MoI OK, shell convects from 4.37 Gyr; k2 = 0.4709, -Im k2 = 1.59e-3, tidal 5.8e9 W today (1.9% of radiogenic);
  max tidal power 1.4e10 W at t = 0 (radiogenic 2.4e12 W then): no runaway even with eta(2000 K) = 1.2e16 Pa s near the peak.
  Same run without tides (run_ref): shell 69.8 km.

## R_hp sensitivity and no-ocean start (applied, 16 Dec)
- [applied] Fixes: ICE_ETA0 line restored; RUNS keys are mantle= / mantle_elastic= (MANTLE_RHEOLOGY= was ignored,
  so those runs had used the notebook law); flags read as NO_OCEAN and DR_HP (the old `if 'no_ocean'==True` was always False).
- [applied] HP shift: setting "dR_hp" [m]; p_geo = dict(ref, R_hp=ref["R_hp"] + DR_HP), R_core, R_rock = fit_deep_radii(p_geo)
  (mass and MoI stay fitted; without the refit ~0.5% mass error for +50 km). Runs run_hp_up / run_hp_down (+-50 km).
- [applied] Frozen start ("no_ocean": True): ice Ih only where stable, D_SHELL_0 = 140 km (base ~190 MPa < 208.6 MPa);
  below it the HP layer is extended upward (ice III/V lumped with HP ice, rho 1346) so that the Part 1b water mass is kept:
  HP top 2284 -> 2465.2 km, surface 2605.2 km at t = 0. No ocean layer at t = 0; the shell's allow_melting makes one.
  DelfTIDE cannot melt the HP ice (an ocean only moves its top), so the ocean floor stays at 2465 km.
  t = 0 checks and the "ocean froze" message handle the missing ocean ("ocean forms at ... Gyr").
- Tests (dry olivine, 1600 K, eta0_ice 1e15, tides):
  | run          | R_core/R_rock [km] | shell | ocean | R today | R sigma | MoI sigma | -Im k2  | tidal today |
  | run_hp_down  | 435.6 / 1874.5     | 64.3  | 328.1 | 2626.3  | -2.9    | -0.0      | 7.8e-4  | 2.8e9 W     |
  | run_hp_up    | 514.1 / 1845.6     | 66.5  | 226.1 | 2626.7  | -2.7    | -0.0      | 1.44e-3 | 5.2e9 W     |
  | run_no_ocean | 473.6 / 1860.9     | 62.2  | 66.5  | 2593.9  | -22     | -0.6      | 3.10e-3 | 1.05e10 W   |
  Frozen start: ocean forms at ~0.03 Gyr; DelfTIDE volume integral of the dissipation failed at 51/181 times (k2 form used).
  Radius -22 sigma is an artefact of the lumped dense HP ice (ice III/V/water replaced by rho 1346), to state in the report.

## Fixes before the runs (applied, 16 Dec 16:45)
- [applied] Episode 2 (Showman & Malhotra 1997): e = 0.07 from 0.18 Gyr for 1.1e4 Q_J yr (~380 Myr; Q_J = 0.38/1.102e-5 = 3.45e4).
- [applied] Saving block: `elif EPISODE2` added (the old `if EPISODE` would have stopped the run before saving).
- [applied] Salty ocean: RHO_OCEAN = 1200 put in p_geo -> deep radii refit (core 571.9 km, rock 1825.0 km) and used for
  the ocean layer, the melt, rho_layers and the water mass.
- [applied] run_elastic_mantle uses mantle='dry' (same viscosity as the reference, only the tidal rheology changes).
- Tests (dry olivine, 1600 K, eta0_ice 1e15, tides):
  | run                | shell | ocean | R sigma | MoI | Re k2  | -Im k2  | tidal today |
  | run_salty_ocean    | 68.9  | 272.4 | -3.5    | OK  | 0.5214 | 1.32e-3 | 4.8e9 W     |
  | run_elastic_mantle | 65.3  | 277.2 | -2.8    | OK  | 0.4730 | 1.04e-3 | 3.8e9 W     |
  | run_episode2       | 65.2  | 277.3 | -2.8    | OK  | 0.4731 | 1.05e-3 | 3.8e9 W     |
  Episode 2: tidal power up to 7.5e12 W (3.5x radiogenic) at 0.23 Gyr; shell thins from 15.7 km to 5.5 km (0.47 Gyr);
  today identical to the run without episode -> the present-day tidal response does not remember the episode (2b iii).
  Elastic vs Maxwell mantle: same today (mantle dissipation negligible at eta ~1e19-1e20 Pa s).
## 2b iii plan
- k2, h2 at epochs [0.5, 2.0, today] Gyr from the run state: ganymede_in(epoch).tidal_model._compute_tidal_response(t, epoch.sol(t), n)
  (same internal call DelfTIDE uses for k2; today's k2 matches evo.tidal to 4 digits). Save epochs, k2_epochs, h2_epochs in the npz.
- Memory test across runs: spread of today's Re k2, Re h2, -Im k2 between runs divided by the JUICE sigma (1e-4, 0.026, 6.8e-5).
- Figures: PlanetaryPlotter.plot_structure (layer kinds, ocean, melt markers; zoom on the hydrosphere, relabelled legend),
  plot_heat_budget, k2/h2/-Im k2 vs time per run, today's values per run with JUICE error bars.
- Test (dry olivine, Kimura start, tides): t = 0.5/2.0/4.57 Gyr: Re k2 0.4506/0.4613/0.4578, -Im k2 3.10/2.38/2.65e-3, Re h2 1.330/1.361/1.350;
  today shell 92.3 km, R 2630.5 km.

## Checks
5. [applied] Check 3 (conductive steady-state shell) must use T_m(P_shell_base), not T_MELT.
6. [proposed] New check 1b after the mass check: radius vs 2631.2 +- 1.7 km and C/(M R_obs^2) vs 0.3161 +- 0.004
   (Gomez Casajus et al. 2022), printed in units of sigma with a verdict (1 sigma / 2 sigma / outside).
   MoI from the nested shells today, normalised with the observed R like the gravity-derived value.
   Test (runB, no tides): R = 2627.2 km, -2.4 sigma (OUTSIDE 2 sigma: the shell is 70 km instead of Part 1b's 97 km);
   MoI = 0.3160, -0.0 sigma (OK). To discuss in the report: the radius misfit follows from the thinner shell.
7. [proposed] `oceans[0]` (line 302) assumes one ocean: adapt if allow_melting is used on HP ice.

## Rheology / initial state (planned reference model)
8. [proposed] eta0_ice = 1e15 Pa s for the reference.
9. [proposed] Mantle rheology: olivine diffusion creep (Karato & Wu 1993, as Bland et al. 2008 Eq. 12, Table 2),
   eta = mu/(3A) (d/b)^p exp(Q/(R T)); dry A = 8.7e15 1/s, Q = 300 kJ/mol; wet A = 5.3e15 1/s, Q = 240 kJ/mol;
   mu = 80 GPa, b = 0.5 nm, p = 2.5, d = 1 mm; no pressure dependence (as Bland). Passed to DelfTIDE as
   ArrheniusViscosity(eta0 = eta(1600 K), T0 = 1600, Ea = Q) (exact same law). New setting "mantle": "dry" (default) / "wet".
   Dry: eta(1600 K) = 1.08e20, eta(2000 K) = 1.19e18 Pa s; wet: ~2e18 at 1600 K (close to the notebook law, 1.9e18).
   Tides: mantle Maxwell (MaxwellRheology) instead of ElasticRheology.
   Caveats: grain size uncontrolled (eta ~ d^2.5: 0.1 mm gives 300x lower); factor 2-3 from the uniaxial/shear convention.
   Test with T_mantle_0 = 2000 K, eta0_ice = 1e15 (Claude's test copy):
     runB (no tides): shell 64.2 km, ocean 278.2 km, R -2.9 sigma, MoI OK, shell never convects.
     ref (tides): shell 63.8 km, k2 = 0.4739, -Im k2 = 1.04e-3, tidal 3.8e9 W (1.3% of radiogenic), no runaway;
     the DelfTIDE volume integral of the dissipation now works at all 181 times (agrees with the k2 form within 1.6%).
10. [proposed] Mantle initial temperature 1600 K (Bland et al. 2008, Fig. 8) instead of 2000 K.
10b. [proposed] Kimura-like initial mantle: T_mantle_0 = "kimura" -> linear profile from T_CMB_KIMURA = 1723 K
   (core liquidus, H case of Kimura et al. 2026, Sec. 2.3) at the CMB to T_base0 (~272 K, where the HP ice starts)
   at the top of the rock (Kimura uses 300 K; T_base0 avoids a jump at the rock-ice boundary). Volume-mean ~760 K.
   We take Kimura's criterion, not his geometry (his core 840 km / rock top ~1707 km; ours 474 / 1861 km).
   Test "mantle_kimura" (eta0_ice 1e15, tides, notebook + Maxwell): shell 76.2 km, ocean 267.9 km, R -1.8 sigma (within 2),
   MoI OK, shell convects from 0.044 Gyr, -Im k2 = 1.93e-3, tidal 7.0e9 W today (2.4%), HP-ice base max 305 K (467 K with 2000 K start).
11. [proposed] Core: conductive high-k layer starting at the Fe–FeS liquidus at the CMB (~1710–1770 K, Kimura et al. 2026), if a test works; otherwise keep inert.

## Sensitivity runs (all with tides)
- ice eta0 1e14 / 1e15 / 1e16; R_hp ±50 km (refit radii); cold no-ocean start (HP + Ih);
  wet vs dry olivine; mantle T cold / 1600 / 2000 / Kimura linear (1723 K at CMB);
  ocean density 1000 / 1110 / 1250; eccentricity episodes e = 0.015 and 0.07 (also with no-ocean start);
  small grid eta0 x mantle for ocean survival.

## HP-ice rheology: activation parameter l_a
12. [proposed] Replace the placeholder l_a = 25 (copied from ice Ih) with a value from lab data.
    - Exact mapping: Arrhenius eta ~ exp[(E* + P V*)/R (1/T - 1/T_m)] = exp[l_a (T_m/T - 1)] with l_a = (E* + P V*) / (R T_m(P)).
    - Durham et al. (1996, JGR 101, "Rheology of water ices V and VI"), dislocation creep:
      ice V: E* = 136 kJ/mol, V* = 29 cm3/mol, n = 6; ice VI: E* = 66 kJ/mol, V* = 11 cm3/mol, n = 4.5.
    - With T_m(P) from IAPWS R14-08: ice VI l_a = 30.4-32.1 over 0.63-1.47 GPa (mean 30.9); ice V l_a ~ 68.
    - Our HP layer (0.55-1.47 GPa) is ~90% ice VI (ice V only in the top ~40 km) -> reference l_a = 31; sensitivity 25 and 68.
    - Computed in code by l_a_HP(P) and L_A_HP (mean over the ice VI pressures).
    - Caveats for the report:
      * The lab values are for dislocation creep (non-Newtonian, n = 4.5-6). DelfTIDE's viscosity is Newtonian,
        so we only take the temperature (and pressure) dependence, not the stress dependence.
      * Durham et al. (1996) note that above ~250 K ice VI may switch to a mechanism with a higher E*;
        our HP ice is at 270-470 K, so l_a = 31 may be a lower bound.
      * The reference viscosity eta_hp = 1e14 Pa s (Part 1b) stays an assumption (grain size unknown).
      * l_a only matters if the HP viscosity becomes T-dependent (hp_viscosity); now it is constant at 1e14 Pa s.

## How to run Matteo's version (from the repository folder, environment active)
- One run: `python p2b_evolution_Matteo.py <run>` (a key of RUNS, e.g. `run_ref_itdes`). Without a name it runs `"ref"`
  (Theo's old reference) and opens the figure windows. Prints go to the terminal; figures to `figures/p2b_<run>_*.png`
  (temperature, shell, k2, structure, heat_budget); results to `results/p2b_<run>.npz`. ~0.5 min without tides, 3-5 min with.
- Several, one after another (PowerShell):
  `foreach ($r in "run_ref_itdes", "run_episode1") { python p2b_evolution_Matteo.py $r }`
- Several at once: `python run_p2b_Matteo.py all` (or a list of run names; `--max N` runs at a time, default cores - 1;
  `--no-figures`). Each run's prints go to `results/log_<run>.txt` (the terminal only shows started / finished);
  at the end it runs `p2b_figures_Matteo.py`. Follow a run live: `Get-Content results\log_<run>.txt -Wait`.
- Report figures: `python p2b_figures_Matteo.py` (~15 s, after the runs; missing or old .npz files are skipped):
  `figures/p2bM_i_reference.png`, `p2bM_ii_sensitivity.png`, `p2bM_iii_tidal_response.png`, `p2bM_iii_today.png`.
  In `p2bM_iii_tidal_response.png` the dots are the 2b iii epochs of each run (q3_t in the npz).

## 2b iii, run summary and figures (16 Dec, 17:15)
- **New section 8b in p2b_evolution_Matteo.py** (after check 6):
  - Prints the structure at t = 0 and today, layer by layer, with physical names ("rock mantle, convecting", "HP ice",
    "ice Ih, conducting", ...): `layer_label()` tells mantle and HP ice apart (both ConductiveLayer) by radius.
  - Events: every new DelfTIDE epoch (`integ.ode_results`) starts with one; `event_label()` names it by comparing the
    layer types before and after ("ocean forms", "ice shell starts convecting", ...).
  - Thinnest and thickest shell over the ocean; peak tidal power, when, and the ratio to radiogenic; interval when tides win.
  - With tides: k2 and h2 on the 181 profile times (`tidal_response()`, the same internal call DelfTIDE uses for k2;
    checked against evo.tidal.k2, max diff 1e-6). DelfTIDE does not save h2.
  - 2b iii epochs: just before and after every event, the episode (thinnest shell, 0.25 Gyr after its end), 0.5 and
    2 Gyr (same in every run) and today. Table of shell, Re k2, -Im k2, Re h2.
  - Today vs the Part 1b model (`p1b_model.tidal_observables(ref)`) in JUICE 1-sigma errors (`p1b_model.sigma`).
- **Section 9, new per-run figures**: `figures/p2b_<run>_structure.png` (notebook's plot_structure, layers renamed and
  coloured by what they are, whole body + zoom on the hydrosphere, episode shaded, 2b iii epochs) and
  `figures/p2b_<run>_heat_budget.png` (plot_heat_budget, log colour scale).
- **npz now also has**: h2_real, h2_imag (t_map), q3_t, q3_label, q3_k2, q3_h2, t_events, event_labels, settings.
  Old npz files without these are skipped by the figures script.
- **New script p2b_figures_Matteo.py** (p2b_figures.py, Theo's, is untouched): loads every run of the Matteo script that
  exists and makes `p2bM_i_reference.png`, `p2bM_ii_sensitivity.png` (shell and ocean by group: ice viscosity, mantle,
  structure, orbit), `p2bM_iii_tidal_response.png` (Re k2, -Im k2, Re h2 in time with the epochs) and
  `p2bM_iii_today.png` (today's values of every run minus the reference, in JUICE sigmas, "history" vs "properties").
  Prints the table and the memory test. The frozen start counts as a structure change, not history (its HP ice stays thicker).
- **First results** (test runs, dry mantle 1600 K, ice 1e15): 1 JUICE sigma of Re(k2) = 0.17 km of shell (fit over runs
  that differ only in history). Episode e = 0.07: 0.9 sigma today, forgotten. Episode e = 0.015 (ends 3.75 Gyr): 6.6 sigma.
  Mantle at 2000 K: 9 sigma. Re(h2) and -Im(k2) differ < 1 sigma between history runs. Part 1b -Im(k2) = 0.011 vs ~0.001
  in the runs (different shell rheology in 1b): ~150 sigma.

## Findings from Matteo's full set of runs (16 Dec, 18:30)
- **Soft ice (1e14 Pa s) no longer freezes the ocean, because of the P-dependent liquidus (HS04).** Test: Theo's runA
  settings (notebook mantle, 2000 K, no tides) in Matteo's script -> ocean survives, shell 109 km. Same script with a
  constant 273.15 K liquidus -> ocean freezes at 3.9 Gyr (as runA) and the "ice Ih" shell reaches 385 km, i.e. far below
  208.6 MPa where ice Ih is not stable. With HS04 the base gets colder as the shell thickens (~263 K at 133 MPa), the
  shell carries less heat and freezing slows. runA's freeze-out is partly an artefact of the constant melting point.
- **Reference shell ~65 km (eta0 1e15, never convects)**: heat out of the shell today ~6.6e11 W ~ 2.2 x radiogenic
  (check 4: 138 km for radiogenic only): the dry mantle (eta ~1e20) still releases stored heat. Radius -2.7 sigma.
  run_ice_viscosity_1 (1e14, convecting shell): 98 km, R +0.1 sigma, MoI exact -> best fit to the observations.
- **Tidal power with soft ice tracks the shell thickness**: warm convecting ice near the Maxwell peak dissipates;
  -Im(k2) grows with the convecting layer (42 km today); 1.3e10 W at 1.2 Gyr, 1.2e10 W at 2 Gyr, 2.8e10 W today.
- **Episode 2: -Im(k2) drops (7.8e-4 -> 7.2e-4)** while the power rises x2900 (e^2): the shell thins to 5.7 km, so less
  warm ice. Checked (17 Dec) with tidal heat deposited where it is made, as the course notebook does for strong tides
  (basal_heat_flux=False, 40 shell grid points): episode 2 identical within 1% (-Im k2 7.26e-4 at the thinnest shell,
  same 5.5 km, peak 7.55e12 W); episode 1 and reference also unchanged today (Re k2 within 1e-4). So the drop is
  physical, not an artefact of basal_heat_flux: with eta0 = 1e15 the shell conducts and its base is pinned at the
  melting point, so heat made near the base melts ice in both cases.
- **Distinguishability**: pairwise distance today (3 observables combined, JUICE sigmas): ref-hot 9.0, ref-ep1 6.6,
  ref-ep2 0.9, hot-ep1 2.4, ref-hp_up 8.3. Almost all in Re(k2), which tracks today's shell (1 sigma ~ 0.17 km);
  h2 and -Im(k2) < 1 sigma among history runs. JUICE would see the shell thickness, not the path (degenerate).

## HP-ice melting at its base: results of Matteo's runs (18 Dec)

Matteo switched on `hp.thermal_model.allow_melting(hp_melt)` in every run (melt = water at rho_ocean, freezing on the
IAPWS ice III/V/VI curve). New reference ice_eta0 = 1e14. What the 17 runs show:
- A deep ocean forms under the HP ice at ~0.005 Gyr in every run with a warm mantle (1600-2000 K). Kimura,
  "not homogeneous" and cold mantle never melt it (HP base max 282-287 K vs ~325 K liquidus).
- 1600 K dry mantle (ref, hp_up/down, salty, elastic, ice viscosity runs): the deep ocean refreezes at 0.6-2.6 Gyr;
  today's structure equals the run without HP melting (ref_itdes: shell 98.3 km, R 2631.4 km, +0.1 sigma).
- Hot mantle (2000 K), wet mantle, both eccentricity episodes and the frozen start: the whole HP layer melts in
  0.2-0.5 Gyr (HP thickness -> 0, deep ocean ~495 km with 1110 kg/m3 water). DelfTIDE cannot merge the two oceans or
  remove a zero-thickness layer: these runs stop or crash (negative radii in get_mass, or NaN). Their npz files on disk
  are from the earlier batch. Test with deep water at 1280 kg/m3 (hot mantle): still stalls at 0.27 Gyr.
  Energy check: melting all the HP ice needs ~1e28 J, i.e. ~1.6e12 W over 0.2 Gyr, comparable with the early
  radiogenic power (~2.2e12 W). So complete melting is energetically plausible; the crash is a model limitation.
- Post-processing bugs with two oceans (Matteo's copy still has them, fixes in edits/p2b_evolution_Matteo_hp_melting_TESTED.py):
  oceans[0] is the deep ocean (wrong shell "758 km", "ocean froze at 0.00 Gyr"); the HP ice above the deep ocean is
  labelled "ice Ih" because its top rises above R_hp (lighter water); the deep ocean appears as "ocean";
  events "convection starts/stops" are really "deep ocean forms/freezes".
- Proposed: HP melting as a per-run setting (hp_melting=True) used only where the HP layer survives; for the other
  runs state in the report that the HP layer would melt completely and the oceans would merge.

## Open questions
- HP ice can melt only at its BASE in DelfTIDE (allow_melting checks the layer base and inserts an ocean below it), never from the top.
  Check 5 in today's runs: HP base reaches 386-467 K in the first 0.05-0.1 Gyr vs ice VI melting ~325 K -> it should melt at the base early on;
  our HP layer has no allow_melting. To state in the report, or test allow_melting(T_melt_HP) on the HP layer (two oceans; fix oceans[0]).
- Second eccentricity episode e ~ 0.07: Showman & Malhotra (1997, Icarus 127, 93-111); thermal coupling in Showman, Stevenson & Malhotra
  (1997, Icarus 129, 367-383): runaways over 1e7-1e8 yr. Showman & Malhotra (1997), read in full: e ~ 0.07 is the
  equilibrium e in the omega1/omega2 ~ 3/2 or 2 resonances (Fig. 7, depends on Q_Gany/Q_J); reached 1-2e4 Q_J yr after
  capture; in their runs the resonance lasts ~1e4 Q_J yr until Io's Q changes. All times scale linearly with Q_J
  (Sec. 2.2: Fig. 2 evolution = 4 Gyr for Q_J = 3e5, 400 Myr for Q_J = 3e4); "no special significance to the origin on the time axis".
  -> episode timing is a free choice tied to Q_J, to justify in the report.
  Q_J today: Lainey et al. (2009, Nature 459) astrometry k2/Q = (1.102 +- 0.203)e-5 (constant Q assumed) -> Q/k2 = 9.1e4;
  Showman & Malhotra use k_J = 0.38 -> equivalent Q_J ~ 3.4e4 (2.9-4.2e4); with Juno k2 ~ 0.565 the true Q_J ~ 5.1e4.
  Durations then: in-resonance ~1e4 Q_J yr ~ 340 Myr; e equilibration 1-2e4 Q_J yr ~ 0.35-0.7 Gyr.
  Caveat: Q_J may be frequency- and time-dependent (resonance locking, Fuller et al. 2016; Lainey et al. 2017, 2020);
  JUICE + Europa Clipper should refine it (A&A 687, A132, 2024). A 2026 study of the Ganymede-Callisto 7:3 crossing uses k2/Q = 1.3e-5.
- FeS 20% or 25% in the core (core density 7203 vs 7030 kg/m3, changes the 1b radii).
