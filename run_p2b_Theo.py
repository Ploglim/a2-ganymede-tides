"""Launch several runs of p2b_evolution_Theo.py at the same time, then p2b_figures_Theo.py (or p2b_grid_Theo.py).

How to run (from the repository folder, with the environment active):
    python run_p2b_Theo.py run_ref run_episode1 run_episode2    # these runs
    python run_p2b_Theo.py all                                  # every run_* of the RUNS table
    python run_p2b_Theo.py all --max 2                          # at most 2 at the same time
    python run_p2b_Theo.py grid --max 2                         # every grid_* run (2b ii grid), then p2b_grid_Theo.py
    python run_p2b_Theo.py gridtides --max 2                    # the same grid with tides (gridtides_* runs)

Each run prints into results/log_<run>.txt (results/ is not in git). A run that fails does not stop the others.
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

SCRIPT = "p2b_evolution_Theo.py"

# Every run name of the RUNS table, including the generated grid_* runs: the script prints them with --list
listed = subprocess.run([sys.executable, SCRIPT, "--list"], capture_output=True, text=True, check=True)
ALL_RUNS = listed.stdout.split()

parser = argparse.ArgumentParser(description="Run several p2b runs at once, then the figures.")
parser.add_argument("runs", nargs="+", help="run names, 'all' (every run_*), 'grid' (every grid_*) or 'gridtides'")
parser.add_argument("--max", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="runs at the same time (default: number of cores - 1)")
parser.add_argument("--no-figures", action="store_true", help="do not run p2b_figures_Theo.py at the end")
args = parser.parse_args()

if args.runs == ["all"]:
    runs = [r for r in ALL_RUNS if r.startswith("run_")]
elif args.runs == ["grid"]:
    runs = [r for r in ALL_RUNS if r.startswith("grid_")]
elif args.runs == ["gridtides"]:
    runs = [r for r in ALL_RUNS if r.startswith("gridtides_")]
else:
    runs = args.runs
unknown = [r for r in runs if r not in ALL_RUNS]
if unknown:
    sys.exit(f"unknown run(s): {unknown}. Known: {ALL_RUNS}")
os.makedirs("results", exist_ok=True)
env = dict(os.environ, MPLBACKEND="Agg")   # no figure windows


def one_run(run):
    """Run one simulation in its own Python process; return its name, exit code and duration [min]."""
    start = time.time()
    print(f"started  {run}", flush=True)
    with open(f"results/log_T_{run}.txt", "w", encoding="utf-8") as log:
        code = subprocess.run([sys.executable, SCRIPT, run], stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    minutes = (time.time() - start) / 60
    print(f"finished {run} in {minutes:.1f} min" + ("" if code == 0 else f"  FAILED, see results/log_T_{run}.txt"),
          flush=True)
    return run, code, minutes


print(f"{len(runs)} runs, {args.max} at a time")
with ThreadPoolExecutor(max_workers=args.max) as pool:
    results = list(pool.map(one_run, runs))

failed = [run for run, code, _ in results if code != 0]
print("all runs OK" if not failed else f"failed: {failed}")
if not args.no_figures:   # grid runs: the 2b ii grid figure; other runs: the report figures
    if all(r.startswith("gridtides_") for r in runs):
        figure_call = ["p2b_grid_Theo.py", "gridtides"]
    elif all(r.startswith("grid_") for r in runs):
        figure_call = ["p2b_grid_Theo.py"]
    else:
        figure_call = ["p2b_figures_Theo.py"]
    subprocess.run([sys.executable] + figure_call, env=env)
