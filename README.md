# Ganymede: tides, interior and evolution

Code for Assignment 2B of AE4893 Physics of Planetary Interiors (TU Delft, 2026–27).
Every figure in the report can be reproduced from this repository.

Authors: Théotime Pinchart, Matteo Zappa

## Every session

**Before you start:** get your partner's latest work.
```
git pull
```
**When a step works, and before you stop:** save your work and share it.
```
git status                     # what changed? only files you meant to change?
git add <files>                # or: git add -A, once git status looks right
git commit -m "p1a: elastic k2 and h2 against the analytical solution"
git push
```
If `git push` is refused because your partner pushed first: run `git pull`, then `git push` again.

In PyCharm: **Ctrl+T** pulls (Update Project), **Ctrl+K** commits (tick the files, write the message, then **Commit and Push**), **Ctrl+Shift+K** pushes.

In VS Code: open Source Control (**Ctrl+Shift+G**). Pull with **Ctrl+Shift+P** → `Git: Pull`; stage files with the **+** next to them, type the message and commit with **Ctrl+Enter**; then push with **Ctrl+Shift+P** → `Git: Push` (or the **Sync Changes** button, which pulls and pushes).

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
| `p2b_evolution.py <run>`, for each run in `docs/p2b_notes.md` | `results/p2b_<run>.npz` (+ quick looks `figures/p2b_<run>_*.png`, not in the report) | 2b i–iii |
| `p2b_figures.py` (after all 8 runs) | `p2b_i_reference.png`, `p2b_ii_sensitivity.png`, `p2b_iii_tidal_response.png`, `p2b_grid_check.png` | 2b i, ii, iii |

## Working together

- Commit small steps with a clear message (see *Every session* above).
- Each script has one owner. Ask before editing your partner's script.
- Announce changes to `ganymede.py`, since both of us use it.
