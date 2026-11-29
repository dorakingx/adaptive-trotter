#!/usr/bin/env python
"""End-to-end NAT + error-mitigation pipeline through the Qiskit *backend* interface.

    python simulation/experiments/run_iqm.py --dry-run          # IQMFakeGarnet (local, noisy, free)
    IQM_TOKEN=... python simulation/experiments/run_iqm.py --execute --max-shots 20000   # live IQM Garnet

The --execute path spends IQM Resonance credits (pay-as-you-go 0.5 credits per QPU second on Garnet)
and was NOT run for the hackathon submission (the account had 0 credits).  The dry run exercises the
same code (transpilation to the device topology and native gates, job submission, counts post-processing)
against the SDK's fake backend.
"""
import argparse
import time

import numpy as np

from adaptive_trotter import hardware as HW
from adaptive_trotter.adaptive import (MITIGATIONS, Candidate, Problem, candidate_grid, exact_observables,
                                       fit_attenuation, loss, mirror_attenuation, pilot_trotter_table,
                                       readout_calibration, run_setting, select)
from adaptive_trotter.runlog import RunRecorder


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--execute", action="store_true")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--t", type=float, default=1.0)
    ap.add_argument("--max-shots", type=int, default=20000, help="total shot budget of the NAT + EM run")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.dry_run:
        from iqm.qiskit_iqm import IQMFakeGarnet
        backend, mode = IQMFakeGarnet(), "dryrun"
    else:
        backend, mode = HW.get_iqm_backend("garnet"), "hardware"

    profile = HW.fake_garnet_profile()            # chain choice from the calibration snapshot
    ranked = HW.rank_chains(profile, args.n)
    params = vars(args) | {"backend": getattr(backend, "name", str(backend))}
    with RunRecorder("iqm", params, seed=args.seed, mode=mode) as rec:
        prob = Problem(n=args.n, t=args.t)
        ref = exact_observables(prob)             # N is small: exact reference for scoring only
        cands = candidate_grid(steps=(1, 2, 3, 4, 6, 8, 12, 16), n=args.n, max_cz=400)
        pilot = pilot_trotter_table(prob, cands, n_pilot=min(4, args.n))
        out = {}
        for name, (score, chain) in {"best chain": ranked[0], "worst chain": ranked[-1]}.items():
            layout = [int(q[2:]) - 1 for q in chain]
            runner = HW.BackendRunner(backend, layout, seed=args.seed)
            rng = np.random.default_rng(args.seed)
            t0 = time.time()
            rc = readout_calibration(runner, args.n, 1000, rng)
            pts = [mirror_attenuation(runner, prob, 2, k, 1000, rng, rc) for k in (1, 2, 4, 8)]
            model = fit_attenuation(pts, "rm", {"Z": args.n, "ZZ": args.n - 1}, 1000)
            budget = args.max_shots - 6 * 1000
            sel = select(cands, model, pilot, args.n, budget, MITIGATIONS)
            est = run_setting(runner, prob, sel.cand, sel.mitigation, budget, rng, model, rc)
            fixed = Candidate(2, max(1, round(args.t / 0.2)))
            raw = run_setting(runner, prob, fixed, "none", budget, rng)
            out[name] = {"chain": list(chain), "score": score, "selected": f"{sel.cand.label()} {sel.mitigation}",
                         "predicted_error": sel.predicted["total"], "error_nat_em": loss(est, ref),
                         "fixed": fixed.label(), "error_fixed_raw": loss(raw, ref),
                         "Mz_exact": ref["Mz"], "Mz_nat_em": float(np.mean(est["Z"])), "Mz_fixed_raw": float(np.mean(raw["Z"])),
                         "mirror_points": pts, "jobs": runner.log, "seconds": time.time() - t0}
            print(f"[{mode}] {name} {'-'.join(chain)}: NAT+EM -> {out[name]['selected']}, error {out[name]['error_nat_em']:.4f} "
                  f"(predicted {sel.predicted['total']:.4f}); fixed {fixed.label()} raw error {out[name]['error_fixed_raw']:.4f}")
        rec.data.update({"results": out, "is_real_hardware": bool(args.execute)})
    print("recorded:", rec.run_id)


if __name__ == "__main__":
    main()
