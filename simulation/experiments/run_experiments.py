#!/usr/bin/env python
"""Run experiments and record them under simulation/results/.

    python simulation/experiments/run_experiments.py --mode quick            # all, a few minutes
    python simulation/experiments/run_experiments.py --mode full             # all, full grids
    python simulation/experiments/run_experiments.py --mode full adaptive    # selected experiments
"""
import argparse
import time

from adaptive_trotter.experiments import EXPERIMENTS, run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", default=list(EXPERIMENTS))
    ap.add_argument("--mode", choices=("quick", "full"), default="quick")
    args = ap.parse_args()
    for name in args.names:
        t0 = time.time()
        out = run(name, args.mode)
        print(f"[{args.mode}] {name}: {out['meta']['status']} in {time.time() - t0:.1f}s -> {out['meta']['run_id']}", flush=True)
