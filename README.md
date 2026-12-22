# Ganymede: tides, interior and evolution

Code for Assignment 2B of AE4893 Physics of Planetary Interiors (TU Delft, 2026–27).
Every figure in the report can be reproduced from this repository.

Authors: Théotime Pinchart, Matteo Zappa

## Setup

1. Python 3.11 or later, and git on your PATH.
2. Create a new environment (not the Assignment 1 one) and install:
   ```
   pip install -r requirements.txt
   ```
   This installs DelfTIDE v0.0b2 from https://github.com/planetdyn/delftide.
3. Check the installation:
   ```
   python check_setup.py
   ```

The DelfTIDE example notebooks are not installed by pip. To read them, clone DelfTIDE
somewhere outside this repository: `git clone https://github.com/planetdyn/delftide.git`
(see `examples/tidal/Ganymede.ipynb`, `examples/tidal/Europa.ipynb` and
`examples/interior_tides/homogeneous_Io.ipynb`).

## Layout

| Path | Content |
|---|---|
| `ganymede.py` | Observed values of Ganymede with sources, imported by every script |
| `p1a_*.py`, `p1b_*.py`, `p2a_*.py`, `p2b_*.py` | One script per assignment item (e.g. `p1a_homogeneous.py`) |
| `data/` | Inputs, e.g. the Assignment 1 interior models (see `data/README.md`) |
| `figures/` | Figures for the report; each script saves its own, named after the script |
| `results/` | Cached model output (not in git; the scripts recreate it) |
| `scratch/` | Personal experiments (not in git) |

## Reproducing the figures

Run each script from the repository folder, in this order:

| Script | Figures | Report section |
|---|---|---|
| `p1a_homogeneous.py`, `1A_Matteo.py` | none, they print the numbers | Tables 1 and 2, Appendix A |
| `p1a_figure.py` | `p1a_love_vs_eta.png` | 1a |
| `p1b_model.py` | `p1b_validation_jaraorue.png` | Appendix A |
| `p1b_sensitivity.py` | `p1b_sensitivity_tornado.png` | 1b ii |
| `p1b_grid.py` | `p1b_constraints.png` | 1b iii |
| `p1b_report_numbers.py` | none, it prints the numbers | 1b |
| `p2a_homogenous_compact.py` | `p2a_*.png` | 2a, Appendix A |
| `run_p2b_Theo.py all` (runs `p2b_evolution_Theo.py`, then `p2b_figures_Theo.py`) | `p2bT_i_reference.png`, `p2bT_ii_sensitivity.png`, `p2bT_iii_memory.png`, `p2bT_iii_today.png` | 2b, Appendix B |
| `run_p2b_Theo.py gridtides --max 2`, then `p2b_grid_Theo.py gridtides` | `p2bT_grid_combined.png`, `p2bT_ii_one_at_a_time.png` | 2b ii, iii, Appendix B |
| `run_p2b_Theo.py grid --max 2`, then `p2b_grid_Theo.py` | none needed, it prints the ocean thickness without tides | 2b ii |
