# Part 2b: notes on the thermal evolution (Théotime, 13–14 Dec 2026)

These notes explain how Part 2b is set up and why it looks the way it does. The tables with every value and its source are in the Overleaf (section "Part 2b"); this file is the short version that lives next to the code.

## The questions
- **Q4:** is radiogenic heating enough to keep Ganymede's ocean from freezing?
- **Q5:** would a past period of higher eccentricity still show in today's k2?

## The two scripts
- **`p2b_evolution.py`** runs one evolution, chosen by name: `python p2b_evolution.py ref`. It evolves the Part 1b interior (`p1b_model.ref`) from t = 0 (CAI) to today (4.5687 Gyr) with DelfTIDE v0.0b2. It prints the checks, saves quick-look figures (`figures/p2b_<run>_*.png`) and saves everything else in `results/p2b_<run>.npz`. The sections of the script are numbered:
  1. runs and settings;
  2. Part 1b geometry;
  3. materials;
  4. initial state;
  5. layers;
  6. bodies and orbit, plus the checks at t = 0;
  7. integration;
  8. results and checks;
  9. quick-look figures and saved results.
- **`p2b_figures.py`** makes the report figures from the saved results, in a few seconds. It needs all the runs below first. It also prints the tidal response at the three epochs of 2b iii.
  - `figures/p2b_i_reference.png` (2b i): temperature of the HP ice, ocean and shell; shell and ocean thickness against Juno and Part 1b; heat sources.
  - `figures/p2b_ii_sensitivity.png` (2b ii): ocean and shell of the runs without tides, with the depth below which ice Ih can't exist (156 km, 208.6 MPa).
  - `figures/p2b_iii_tidal_response.png` (2b iii): shell, Re(k2) and the k2 difference between `episode` and `ref`, against JUICE's errors.
  - `figures/p2b_grid_check.png` (verification): `ref` with 20 and 40 grid points.

## The runs

| Run | What it is for | Differs from `ref` | Used in | Runtime |
|---|---|---|---|---|
| `ref` | reference evolution | – | 2b i, 2b iii | ~1 min |
| `ref_grid40` | grid check | 40 grid points per conductive layer | verification | ~2 min |
| `episode` | eccentricity episode (Q5) | e = 0.015 from 0.18 to 3.75 Gyr (Bland et al. 2009) | 2b iii | ~1 min |
| `runB` | reference without tides | no tides | 2b ii | < 1 min |
| `runA` | softer ice | no tides, ice viscosity 1e14 Pa s | 2b ii | < 1 min |
| `runC` | stiffer ice | no tides, ice viscosity 1e16 Pa s | 2b ii | < 1 min |
| `runD` | shell that only conducts | no tides, 1e14 Pa s, shell convection off | 2b ii | < 1 min |
| `run1` | cold mantle start | no tides, 1e14 Pa s, mantle starts at 300 K | 2b ii | < 1 min |

Runtimes are for Théotime's PC, with the runs one after another: all eight take about 6 minutes. Started in parallel they slow each other down a lot (`ref` then took 5 min).

To redo everything:

```
for run in ref ref_grid40 episode runB runA runC runD run1; do python p2b_evolution.py $run; done
python p2b_figures.py
```

## The model in a few lines
- **Layers:** liquid core (inert), rock mantle, high-pressure (HP) ice, ocean, ice Ih shell, with the radii and densities of Part 1b. Only the boundary between the shell and the ocean moves; the ocean floor stays at the top of the HP ice.
- **Start:** everything already separated into layers; a 10 km ice shell over a thick ocean (with the same water mass as Part 1b, so the radius is right when the shell is 97 km); the mantle at 2000 K.
- **Heating:** U, Th and K in the rock (CI abundances), plus tides on today's orbit (e = 0.0013).
- **Heat transport:**
  - mantle and ice shell conduct, and switch to convection when their Rayleigh number gets high enough;
  - the HP ice conducts with 100× the conductivity of ice VI, which stands in for efficient convection;
  - the ocean sits at the melting point.
- **The one choice that decides the result:** the viscosity of the ice at its melting point, which stands in for the grain size of the ice. The reference uses 1e15 Pa s.

## Main results so far

| | Shell today | Ocean today | Re(k2) | −Im(k2) | Tidal heating |
|---|---|---|---|---|---|
| `ref` | 76.6 km | 267.6 km | 0.4669 | 2.47e-3 | 8.9e9 W (3 % of radiogenic) |
| `episode` | 75.8 km | 268.2 km | 0.4673 | 2.40e-3 | 8.7e9 W |

- **Q4:** radiogenic heating keeps an ocean until today, but only if the ice shell is stiff enough not to convect early. With 1e14 Pa s the ocean freezes at 3.9 Gyr (`runA`); with 1e15 it survives. This matches Bland et al. (2009): their ocean closes at 4.3 Ga with 1 mm ice grains and survives with 1 cm or larger. A cold mantle (`run1`) keeps the heat in the rock and the ocean freezes in 0.3 Gyr.
- **Q5 (first look):**
  - **During the episode:** the shell is much thinner (36 vs 55 km at 3.5 Gyr), and Re(k2) differs by about 0.012, which is about 120 times JUICE's expected error of 1e-4.
  - **After the episode:** the shell catches up quickly.
  - **Today:** the shells differ by 0.8 km. Re(k2) differs by 4e-4 (about 4 sigma) and Im(k2) by 7e-5 (about 1 sigma). But that is the same change in k2 that any other reason for a 0.8 km thinner shell would give. So today's k2 can't tell the episode apart from, say, a slightly different ice viscosity: the memory is practically gone.

## Development log: why things look the way they do
Things that went wrong on the way, and what we changed:

1. **HP ice can't use DelfTIDE's convection.** DelfTIDE only has stagnant-lid convection, which needs a cold lid on top of the layer. The top of the HP ice touches the ocean, so it is held at the melting point and can never be the coldest part. The run stopped with an error. We now give the HP ice 100× the conductivity of ice VI. Nu = 100 comes from the same scaling DelfTIDE uses elsewhere, Nu = (Ra/Ra_c)^0.3, which gives 110–190 for an HP-ice viscosity of 1e14 Pa s.
2. **DelfTIDE bug at t = 0.** If a layer already convects at t = 0 (the hot mantle does), the integrator applies that change and then checks the remaining events with the old, too-short state vector, and crashes. The script now applies those events itself before the integrator starts (section 7). To report to the TAs.
3. **A cold mantle traps the heat.** Starting the mantle at 300 K, the rock is too stiff to convect for 1.6 Gyr; its heat stays inside and the ocean freezes in 0.3 Gyr. We now start at 2000 K, as Bland et al. (2009) do. That is above the melting point of rock, which DelfTIDE doesn't model.
4. **Soft ice freezes the ocean.** With 1e14 Pa s the shell starts convecting at 1.6 Gyr and freezes the ocean by 3.9 Gyr, which contradicts the magnetic evidence for an ocean (Kivelson et al. 2002). The reference uses 1e15 Pa s.
5. **Shell convection flickered.** With the setting that removes the convecting layer when it becomes subcritical, the shell switched between conduction and convection dozens of times near the threshold, and the result changed with the grid. We now keep the layer with Nu ≥ 1 below the threshold (Hussmann & Spohn 2004, Eq. 26). That removed both problems.
6. **Runaway tidal heating in the eccentricity episode.** The episode run would have taken tens of hours. Profiling showed two runaway tidal heaters:
   - the HP ice, whose temperature-dependent viscosity dropped to ~1e9 Pa s once it was heated above its melting point (we don't model HP-ice melting);
   - the hot mantle, whose viscosity (~1e16 Pa s at 2000 K) sits right at the tidal dissipation peak.

   Together they gave ~1e13 W. We now keep the HP-ice viscosity constant at 1e14 Pa s, its value at the melting point, as in Part 1b, and let the mantle respond elastically to tides, like the 1e20 Pa s mantle of Part 1b. This changes only the tidal model, so the runs without tides are unaffected. Afterwards the two ways of computing the tidal heating agree to 1.7 % (before: 10–14 %).
7. **DelfTIDE's volume integral of the tidal heating fails at 10–30 % of the sampled times** (19 of 181 with 20 grid points, 55 of 181 with 40). It's only a diagnostic; we use the Love-number form instead. To report to the TAs.
8. **DelfTIDE's radiogenic power has a small step.** It stays within ±0.5 % of the value straight from the isotopes, but steps down by ~1 % once per run, at a different time in each run (2.94 Gyr in `ref`, 3.81 Gyr in `episode`, 0.25 Gyr in `run1`). So it's numerical, not the isotope data, and too small to matter. It shows as a tiny kink in panel (c) of the 2b i figure. Also one for the TAs.

## Checks (printed by `p2b_evolution.py` for every run)
- At t = 0: layer tops, mass (difference with M ~5e-13), moment of inertia (0.3159, slightly below Part 1b's 0.3161 because of the thin starting shell), radiogenic power, ice VI conductivity (two fits agree, 1.73 W/m/K).
- Today:
  1. mass conserved (< 1e-8);
  2. radiogenic power (DelfTIDE's integral against the isotopes, 2.97e11 W; see log item 8);
  3. conductive steady-state shell (142 km, an upper bound: the mantle is still cooling);
  4. shell base pressure below the ice Ih–III limit of 208.6 MPa;
  5. HP-ice base below the ice VI melting point (true today; not during the first ~0.1 Gyr, a known limitation);
  6. k2 and the tidal heating, two ways.
- Grid check (`p2b_figures.py`): 20 and 40 grid points differ during the first ~0.4 Gyr (the thin starting shell), then agree to ~1e-7 in Re(k2); the shell today is 76.59 km in both.
- Without tides, runs C and D are identical to every digit: the ice viscosity only matters through convection.

## Known limitations
- Fixed ocean floor.
- One melting temperature (273.15 K).
- Ice Ih only in the shell.
- No melting of HP ice or rock.
- Inert core.
- Incompressible tidal model.
- In the tidal model: HP-ice viscosity constant and mantle elastic.

## Open items
- 2b iii: write up the tidal response at the three epochs (3.5 Gyr, 4.0 Gyr, today) against JUICE and Part 1b. The key point for Q5 (today 4.4 sigma in Re(k2), but the same as a 0.8 km thinner shell) is not on the figure, so it has to be in the text and the caption.
- Report the three DelfTIDE issues to the TAs (log items 2, 7 and 8).
- Placeholder references in the bib: Bennacer2025, Bagheri2022, DelfTIDE.
