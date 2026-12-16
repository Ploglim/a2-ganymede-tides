"""Launch several runs of p2b_evolution_Matteo.py at the same time, then p2b_figures_Matteo.py.

How to run (from the repository folder, with the environment active):
    python run_p2b_Matteo.py run_ref run_episode1 run_episode2    # these runs
    python run_p2b_Matteo.py all                                  # every run_* of the RUNS table
    python run_p2b_Matteo.py all --max 2                          # at most 2 at the same time

Each run prints into results/log_<run>.txt (results/ is not in git). A run that fails does not stop the others.
"""
import argparse
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

SCRIPT = "p2b_evolution_Matteo.py"

# Every run name of the RUNS table, read from the script's text (importing it would start a run)
with open(SCRIPT, encoding="utf-8") as f:
    ALL_RUNS = [name for name in re.findall(r'^\s*"(\w+)":\s*dict\(', f.read(), flags=re.M)
                if name.startswith("run_")]

parser = argparse.ArgumentParser(description="Run several p2b runs at once, then the figures.")
parser.add_argument("runs", nargs="+", help="run names, or 'all' for: " + ", ".join(ALL_RUNS))
parser.add_argument("--max", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="runs at the same time (default: number of cores - 1)")
parser.add_argument("--no-figures", action="store_true", help="do not run p2b_figures_Matteo.py at the end")
args = parser.parse_args()

runs = ALL_RUNS if args.runs == ["all"] else args.runs
unknown = [r for r in runs if r not in ALL_RUNS]
if unknown:
    sys.exit(f"unknown run(s): {unknown}. Known: {ALL_RUNS}")
os.makedirs("results", exist_ok=True)
env = dict(os.environ, MPLBACKEND="Agg")   # no figure windows


def one_run(run):
    """Run one simulation in its own Python process; return its name, exit code and duration [min]."""
    start = time.time()
    print(f"started  {run}", flush=True)
    with open(f"results/log_{run}.txt", "w", encoding="utf-8") as log:
        code = subprocess.run([sys.executable, SCRIPT, run], stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    minutes = (time.time() - start) / 60
    print(f"finished {run} in {minutes:.1f} min" + ("" if code == 0 else f"  FAILED, see results/log_{run}.txt"),
          flush=True)
    return run, code, minutes


print(f"{len(runs)} runs, {args.max} at a time")
with ThreadPoolExecutor(max_workers=args.max) as pool:
    results = list(pool.map(one_run, runs))

failed = [run for run, code, _ in results if code != 0]
print("all runs OK" if not failed else f"failed: {failed}")
if not args.no_figures:
    subprocess.run([sys.executable, "p2b_figures_Matteo.py"], env=env)
