#!/usr/bin/env python
"""Regenerate all figures from the latest recorded results:  python simulation/experiments/make_figures.py --mode full"""
import argparse

import matplotlib
matplotlib.use("Agg")

from adaptive_trotter import plotting as P
from adaptive_trotter.runlog import load_latest


def main(mode: str) -> None:
    def get(name):
        try:
            return load_latest(name, mode)["data"]
        except FileNotFoundError:
            print(f"  (no {mode} results for {name}; skipped)")
            return None

    P.save(P.fig1_method(), "fig1_method_overview")
    d_orders, d_sweep = get("trotter_orders"), get("noise_sweep")
    jobs = [("fig2_trotter_steps_vs_error", lambda: P.fig2_trotter_error(d_orders), d_orders),
            ("figS1_correlation_spreading", lambda: P.fig_official_correlations(d_orders), d_orders),
            ("fig3_noise_vs_optimal_parameters", lambda: P.fig3_noise_optimum(d_sweep), d_sweep),
            ("fig7_cost_accuracy_tradeoff", lambda: P.fig7_cost_accuracy(d_orders, d_sweep), d_orders and d_sweep)]
    for name, key, fn in (("fig4_baseline_comparison", "adaptive", P.fig4_baselines), ("fig5_floquet_dynamics", "floquet", P.fig5_floquet),
                          ("fig6_system_size_scaling", "scaling", P.fig6_scaling), ("figS2_attenuation_model", "attenuation", P.figS_attenuation),
                          ("figS3_symmetry_verification", "symmetry", P.figS_symmetry),
                          ("figS4_recovered_magnetization_curve", "recover_curve", P.fig_recover_curve)):
        d = get(key)
        jobs.append((name, (lambda fn=fn, d=d: fn(d)), d))
    for name, make, ok in jobs:
        if ok:
            print(" ", *P.save(make(), name))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("quick", "full"), default="full")
    main(ap.parse_args().mode)
