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
| (fill in as you go) | | |

## Working together

- Pull before you start working, commit small steps with a clear message, push when a step works.
- Each script has one owner. Ask before editing your partner's script.
- Announce changes to `ganymede.py`, since both of us use it.
