"""All numerical experiments.  Each ``exp_*`` function takes a parameter dict and returns plain data.

Run from the command line (see simulation/experiments/run_experiments.py) or from the notebook via
``run("name", mode)``, which records provenance in simulation/results/<run_id>/.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any, Dict, List

import numpy as np

from . import circuits as C
from . import freefermion as ff
from . import mitigation as M
from . import statevector as sv
from .adaptive import (MITIGATIONS, OBS, Candidate, Problem, attenuation_from_calibration, benchmark_condition,
                       candidate_grid, exact_observables, fit_attenuation, fit_power_law, loss,
                       mirror_attenuation, pilot_trotter_table, predict_error, readout_calibration,
                       run_setting, select, trotter_observables)
from .execute import Runner, apply_readout_error, counts_to_probs, run_counts, run_probabilities, sample
from .noise import NoiseSpec, coherent, depolarizing, thermal
from .runlog import RunRecorder, repo_root, results_dir
from .schedule import count_layers, floquet_schedule, trotter_schedule


def cache_dir() -> str:
    return os.path.join(results_dir(), "cache")


def load_config(mode: str) -> Dict[str, Any]:
    with open(os.path.join(repo_root(), "simulation", "configs", f"{mode}.json")) as f:
        return json.load(f)


def make_noise(d: Dict[str, Any]) -> NoiseSpec:
    d = dict(d)
    if "readout" in d:
        d["readout"] = tuple(d["readout"])
    return NoiseSpec(**d)


# ============================================================================= E1: product-formula orders
def exp_trotter_orders(p: Dict[str, Any]) -> Dict[str, Any]:
    """Noiseless accuracy and cost of 1st/2nd/4th-order formulas versus the number of steps."""
    J, h, t, init = p["J"], p["h"], p["t"], p["init"]
    out: Dict[str, Any] = {"rows": [], "fits": [], "cost": [], "physics": {}}
    for n in p["n_list"]:
        psi0 = sv.initial_state(n, init)
        t0 = time.perf_counter()
        ex = sv.exact_state(psi0, n, J, h, t)
        t_exact = time.perf_counter() - t0
        e_ex = sv.local_expectations(ex, n)
        en0 = sv.energy(psi0, n, J, h)
        for order in p["orders"]:
            steps = [r for r in p["steps"] if not (n >= 16 and order == 4 and r > 16)]
            errs = {"infid": [], "Z": [], "ZZ": [], "X": [], "Mz": []}
            for r in steps:
                t0 = time.perf_counter()
                psi = sv.apply_schedule(psi0, n, trotter_schedule(order, t, r), J, h)
                dt_sim = time.perf_counter() - t0
                e = sv.local_expectations(psi, n)
                row = {
                    "n": n, "order": order, "r": r, "dt": t / r,
                    "infidelity": max(1 - sv.fidelity(ex, psi), 0.0),
                    "rmse_Z": sv.rmse(e["Z"], e_ex["Z"]), "rmse_ZZ": sv.rmse(e["ZZ"], e_ex["ZZ"]),
                    "rmse_X": sv.rmse(e["X"], e_ex["X"]), "err_Mz": abs(e["Mz"] - e_ex["Mz"]),
                    "err_Mx": abs(e["Mx"] - e_ex["Mx"]),
                    "energy_error": abs(sv.energy(psi, n, J, h) - en0),
                    "cz": Candidate(order, r).cz_count(n), "zz_layers": Candidate(order, r).zz_layers,
                    "depth_2q": 4 * Candidate(order, r).zz_layers if n > 2 else 2 * Candidate(order, r).zz_layers,
                    "sim_seconds": dt_sim,
                }
                out["rows"].append(row)
                errs["infid"].append(row["infidelity"]); errs["Z"].append(row["rmse_Z"]); errs["X"].append(row["rmse_X"])
            for key, eff in (("infid", 2 * order), ("Z", order), ("X", order)):
                sel = [(r, e) for r, e in zip(steps, errs[key]) if r >= 4 and e > 1e-11]
                if len(sel) >= 2:
                    fit = fit_power_law([s[0] for s in sel], [s[1] for s in sel], t, order)
                    out["fits"].append({"n": n, "order": order, "quantity": key, "slope": fit["slope"],
                                        "expected_min_slope": eff, "A": fit["A"]})
        out["physics"][str(n)] = {"exact_seconds": t_exact, "Mz_exact": e_ex["Mz"], "Mx_exact": e_ex["Mx"],
                                  "entropy_bits": sv.half_chain_entropy(ex, n)}
    # compiled native cost (transpiled to {r, cz}) for a representative size
    n = p["cost_n"]
    for order in p["orders"]:
        for r in p["cost_steps"]:
            sched = trotter_schedule(order, t, r)
            cc = C.compile_native(C.trotter_circuit(n, J, h, t, r, order, init))
            cost = C.circuit_cost(cc)
            cost.update({"n": n, "order": order, "r": r, **count_layers(sched),
                         "cz_analytic": C.analytic_cz_count(n, order, r),
                         "cz_unmerged": 2 * (n - 1) * count_layers(trotter_schedule(order, t, r, merge=False))["zz_layers"]})
            out["cost"].append(cost)
    # correlation spreading (official beginner task): connected <Z_i Z_j>_c(t) from the chain centre
    n = p["corr_n"]
    times = np.linspace(0, p["corr_tmax"], p["corr_nt"])
    psi0 = sv.initial_state(n, init)
    corr, mz, ent = [], [], []
    for tt in times:
        psi = sv.exact_state(psi0, n, J, h, float(tt))
        Cc = sv.zz_correlation_matrix(np.abs(psi) ** 2, n, connected=True)
        corr.append(Cc[n // 2])
        mz.append(sv.local_expectations(psi, n)["Mz"])
        ent.append(sv.half_chain_entropy(psi, n))
    out["correlations"] = {"n": n, "times": times, "connected_from_centre": np.array(corr), "Mz": mz, "entropy_bits": ent}
    return out


# ============================================================================= E2: noise sweep
def _full_loss(runner: Runner, task, ref: Dict[str, np.ndarray], n: int) -> Dict[str, float]:
    ez = sv.probs_expectations(runner.probs(task), n)
    ex = M.x_expectations_from_probs(runner.probs(task, basis="X"), n)
    dz = np.concatenate([ez["Z"] - ref["Z"], ez["ZZ"] - ref["ZZ"]])
    dx = ex["X"] - ref["X"]
    return {"loss_z": float(np.sqrt(np.mean(dz**2))), "loss_x": float(np.sqrt(np.mean(dx**2))),
            "loss_all": float(np.sqrt(np.mean(np.concatenate([dz, dx]) ** 2))),
            "err_Mz": float(abs(ez["Mz"] - ref["Mz"])), "Mz": ez["Mz"], "Mx": ex["Mx"]}


def exp_noise_sweep(p: Dict[str, Any]) -> Dict[str, Any]:
    """Total error (Trotter + noise) on the (order, steps, noise strength) grid; infinite shots."""
    n, J, h, init = p["n"], p["J"], p["h"], p["init"]
    rows = []
    for t in p["t_list"]:
        prob = Problem(n=n, J=J, h=h, t=t, init=init)
        ref = sv.local_expectations(sv.exact_state(sv.initial_state(n, init), n, J, h, t), n)
        for p2 in p["p2_list"]:
            runner = Runner(depolarizing(p2), cache_dir=cache_dir())
            for order in p["orders"]:
                for r in p["steps"]:
                    c = Candidate(order, r)
                    if c.cz_count(n) > p["max_cz"]:
                        continue
                    res = _full_loss(runner, prob.task("trotter", order, r), ref, n)
                    res.update({"t": t, "p2": p2, "order": order, "r": r, "cz": c.cz_count(n), "zz_layers": c.zz_layers})
                    rows.append(res)
    # model fit E(r, p) = A_p t^{p+1} / r^p + B_p eps r and predicted optimum
    fits = []
    for t in p["t_list"]:
        for order in p["orders"]:
            sub0 = [x for x in rows if x["t"] == t and x["order"] == order and x["p2"] == 0.0]
            pts = [(x["r"], x["loss_all"]) for x in sub0 if x["r"] >= 4 and x["loss_all"] > 1e-10]
            A = fit_power_law([a for a, _ in pts], [b for _, b in pts], t, order) if len(pts) >= 2 else {"A": float("nan"), "slope": float("nan")}
            for p2 in p["p2_list"]:
                if p2 == 0.0:
                    continue
                sub = sorted([x for x in rows if x["t"] == t and x["order"] == order and x["p2"] == p2], key=lambda x: x["r"])
                base = {x["r"]: x["loss_all"] for x in sub0}
                # noise-only coefficient B from the linear-response regime (expected damping < ~40 %)
                Bs = [(np.sqrt(max(x["loss_all"] ** 2 - base[x["r"]] ** 2, 0.0))) / (p2 * x["r"]) for x in sub
                      if x["cz"] * p2 < 0.5 and x["loss_all"] > base[x["r"]]]
                B = float(np.median(Bs)) if Bs else float("nan")
                best = min(sub, key=lambda x: x["loss_all"])
                r_pred = (order * A["A"] * t ** (order + 1) / (B * p2)) ** (1.0 / (order + 1)) if np.isfinite(B) and B > 0 else float("nan")
                fits.append({"t": t, "order": order, "p2": p2, "A": A["A"], "trotter_slope": A["slope"], "B": B,
                             "r_opt_observed": best["r"], "loss_opt_observed": best["loss_all"], "r_opt_model": r_pred,
                             "loss_opt_model": (A["A"] * t ** (order + 1) / r_pred**order + B * p2 * r_pred) if np.isfinite(r_pred) else float("nan")})
    return {"rows": rows, "fits": fits, "n": n}


# ============================================================================= E3: adaptive benchmark
def _pool_init() -> None:
    from . import execute
    execute.AER_THREADS = 2


def _bench_worker(args) -> Dict[str, Any]:
    cond, common = args
    t0 = time.perf_counter()
    prob = Problem(n=cond["n"], J=common["J"], h=cond.get("h", common["h"]), t=cond["t"], init=cond["init"])
    runner = Runner(make_noise(cond["noise"]), cache_dir=cache_dir())
    cands = candidate_grid(tuple(common["orders"]), tuple(common["steps"]), n=prob.n, max_cz=cond.get("max_cz", common["max_cz"]))
    res = benchmark_condition(prob, runner, cands, budget=common["budget"], seeds=tuple(range(common["n_seeds"])),
                              n_pilot=cond.get("n_pilot", common["n_pilot"]), mirror_ks=tuple(common["mirror_ks"]),
                              mirror_shots=common["mirror_shots"], cal_shots=common["cal_shots"])
    res["condition"] = cond
    res["seconds"] = time.perf_counter() - t0
    res["n_simulated_circuits"] = runner.n_simulated
    return res


def exp_adaptive(p: Dict[str, Any]) -> Dict[str, Any]:
    """Fixed baselines vs NAT variants vs oracles on a suite of (size, time, noise, initial state) conditions."""
    conds = []
    for grp in p["groups"]:
        for n in grp["n_list"]:
            for t in grp["t_list"]:
                for noise in grp["noise_list"]:
                    for init in grp["init_list"]:
                        c = {"group": grp["name"], "n": n, "t": t, "noise": noise, "init": init}
                        for k in ("max_cz", "n_pilot"):
                            if k in grp:
                                c[k] = grp[k]
                        for hval in grp.get("h_list", [None]):
                            cc = dict(c)
                            if hval is not None:
                                cc["h"] = hval
                            conds.append(cc)
    common = {k: p[k] for k in ("J", "h", "orders", "steps", "max_cz", "budget", "n_seeds", "n_pilot", "mirror_ks", "mirror_shots", "cal_shots")}
    args = [(c, common) for c in conds]
    workers = p.get("workers", 1)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_pool_init) as ex:
            results = list(ex.map(_bench_worker, args))
    else:
        results = [_bench_worker(a) for a in args]
    return {"conditions": results, "common": common}


# ============================================================================= E4: Floquet (kicked Ising)
def exp_floquet(p: Dict[str, Any]) -> Dict[str, Any]:
    """Kicked-Ising dynamics: noisy + mitigated small chain, and large-N classical cross-checks."""
    J, h, init = p["J"], p["h"], p["init"]
    tau_z, tau_x = p["tau_z"], p["tau_x"]
    out: Dict[str, Any] = {}

    # ---- (i) noisy chain with error mitigation, period by period
    n, nper, shots = p["n_noisy"], p["n_periods"], p["shots"]
    noise = make_noise(p["noise"])
    runner = Runner(noise, cache_dir=cache_dir())
    psi = sv.initial_state(n, init)
    exact = [sv.local_expectations(psi, n)]
    for _ in range(nper):
        psi = sv.apply_schedule(psi, n, floquet_schedule(tau_z, tau_x, 1), J, h)
        exact.append(sv.local_expectations(psi, n))
    methods = ("raw", "readout", "zne_linear", "zne_exp", "rescale", "adaptive")
    est = {m: np.zeros((p["n_seeds"], nper + 1)) for m in methods}
    los = {m: np.zeros((p["n_seeds"], nper + 1)) for m in methods}
    picks: List[List[str]] = []
    z0 = (1 - 2 * sv.initial_bits(n, init)).astype(float)

    def ftask(kind, k):
        return (kind, n, J, h, 0.0, tau_z, tau_x, k, init)

    for s in range(p["n_seeds"]):
        rng = np.random.default_rng(s)
        rc = readout_calibration(runner, n, p["cal_shots"], rng)
        # floquet mirror pilots: U_F^k (U_F^k)^dagger has the gates of 2k periods
        pts = []
        for k in p["mirror_ks"]:
            pm = M.mitigate_readout(runner.measure(ftask("fmirror", k), p["mirror_shots"], rng), *rc)
            e = sv.probs_expectations(pm, n)
            pts.append({"L": 2 * k, "Z_rm": float(np.mean(e["Z"] * z0)), "ZZ_rm": float(np.mean(e["ZZ"] * z0[:-1] * z0[1:]))})
        model = fit_attenuation(pts, "rm", {"Z": n, "ZZ": n - 1}, p["mirror_shots"])
        erng = np.random.default_rng(10_000 + s)
        seed_picks = []
        for k in range(nper + 1):
            ref = exact[k]
            raw = runner.measure(ftask("floquet", k), shots, erng)
            vals: Dict[str, Dict[str, np.ndarray]] = {"raw": sv.probs_expectations(raw, n)}
            rm = sv.probs_expectations(M.mitigate_readout(raw, *rc), n)
            vals["readout"] = rm
            vals["rescale"] = {q: M.rescale(rm[q], model.f(q, k)) for q in OBS}
            folded = [sv.probs_expectations(M.mitigate_readout(runner.measure(ftask("floquet", k), shots // 2, erng, scale=c), *rc), n) for c in (1, 3)]
            for meth, tag in (("linear", "zne_linear"), ("exp", "zne_exp")):
                vals[tag] = {q: M.zne_extrapolate((1, 3), np.array([f[q] for f in folded]), meth) for q in OBS}
            # adaptive choice of the mitigation setting from the predicted error (no Trotter error here)
            pred = {}
            sref = {q: max(float(np.sqrt(np.mean(vals["rescale"][q] ** 2))), 0.05) for q in OBS}
            for mname, key in (("none", "readout"), ("rescale", "rescale"), ("zne_linear", "zne_linear"), ("zne_exp", "zne_exp")):
                tot = 0.0
                for q, w in (("Z", n), ("ZZ", n - 1)):
                    f1 = model.f(q, k)
                    if mname == "none":
                        b2, var = ((1 - f1) * sref[q]) ** 2, (1 - (f1 * sref[q]) ** 2) / shots
                    elif mname == "rescale":
                        b2, var = (model.rel_sigma(q, k) * sref[q]) ** 2, (1 - (f1 * sref[q]) ** 2) / (shots * f1**2)
                    else:
                        y = np.array([model.f(q, k, c) for c in (1, 3)]) * sref[q]
                        v = (1 - y**2) / (shots / 2)
                        w_l = M.zne_weights((1, 3), "linear")
                        if mname == "zne_linear":
                            e0, var = float(w_l @ y), float(np.sum(w_l**2 * v))
                        else:
                            e0 = float(np.exp(w_l @ np.log(np.clip(y, 1e-12, None))))
                            var = float(e0**2 * np.sum(w_l**2 * v / np.clip(y, 1e-12, None) ** 2))
                        b2 = (e0 - sref[q]) ** 2
                    tot += w * (b2 + min(var, 4.0))
                pred[key] = tot
            pick = min(pred, key=pred.get)
            vals["adaptive"] = vals[pick]
            seed_picks.append(pick)
            for m in methods:
                est[m][s, k] = float(np.mean(vals[m]["Z"]))
                los[m][s, k] = loss({q: np.asarray(vals[m][q]) for q in OBS}, ref)
        picks.append(seed_picks)
    out["noisy"] = {
        "n": n, "noise": noise.describe(), "periods": list(range(nper + 1)), "shots": shots,
        "Mz_exact": [e["Mz"] for e in exact], "Czz_exact": [e["Czz"] for e in exact],
        "Mz_mean": {m: est[m].mean(axis=0) for m in methods}, "Mz_std": {m: est[m].std(axis=0, ddof=1) for m in methods},
        "loss_mean": {m: los[m].mean(axis=0) for m in methods}, "loss_std": {m: los[m].std(axis=0, ddof=1) for m in methods},
        "adaptive_picks": picks,
        "cz_per_period": 2 * (n - 1),
    }

    # ---- (ii) theta_h sweep at fixed depth (Kim et al. style) with Clifford-point checks
    k, sweep = p["sweep_periods"], []
    for th in p["theta_h_list"]:
        tx = th / (2 * h)
        psi = sv.apply_schedule(sv.initial_state(n, init), n, floquet_schedule(tau_z, tx, k), J, h)
        ref = sv.local_expectations(psi, n)
        task = ("floquet", n, J, h, 0.0, tau_z, tx, k, init)
        rng = np.random.default_rng(123)
        rc = readout_calibration(runner, n, p["cal_shots"], rng)
        raw = sv.probs_expectations(runner.measure(task, shots, rng), n)
        f = [sv.probs_expectations(M.mitigate_readout(runner.measure(task, shots // 2, rng, scale=c), *rc), n) for c in (1, 3)]
        zne = {q: M.zne_extrapolate((1, 3), np.array([x[q] for x in f]), "exp") for q in OBS}
        sweep.append({"theta_h": th, "Mz_exact": ref["Mz"], "Mz_raw": raw["Mz"], "Mz_zne": float(np.mean(zne["Z"])),
                      "Mz_noiseless_circuit": sv.probs_expectations(Runner(NoiseSpec()).probs(task), n)["Mz"]})
    out["theta_sweep"] = {"periods": k, "rows": sweep}

    # ---- (iii) large-N noiseless references: state vector vs free fermions vs MPS
    big: Dict[str, Any] = {}
    nb = p["n_statevector"]
    psi = sv.initial_state(nb, init)
    mz, mx, czz, ent = [], [], [], []
    t0 = time.perf_counter()
    for k in range(p["n_periods_big"] + 1):
        if k:
            psi = sv.apply_schedule(psi, nb, floquet_schedule(tau_z, tau_x, 1), J, h)
        e = sv.local_expectations(psi, nb)
        mz.append(e["Mz"]); mx.append(e["Mx"]); czz.append(e["Czz"]); ent.append(sv.half_chain_entropy(psi, nb))
    tr = ff.floquet_trajectory(nb, J, h, tau_z, tau_x, p["n_periods_big"], init)
    big["statevector"] = {"n": nb, "Mz": mz, "Mx": mx, "Czz": czz, "entropy_bits": ent, "seconds": time.perf_counter() - t0,
                          "max_dev_Mx_vs_free_fermion": float(np.max(np.abs(np.array(mx) - tr["Mx"]))),
                          "max_dev_Czz_vs_free_fermion": float(np.max(np.abs(np.array(czz) - tr["Czz"])))}
    big["free_fermion"] = {}
    for nn in p["n_free_fermion"]:
        t0 = time.perf_counter()
        tr = ff.floquet_trajectory(nn, J, h, tau_z, tau_x, p["n_periods_big"], init)
        big["free_fermion"][str(nn)] = {"Mx": tr["Mx"], "Czz": tr["Czz"], "seconds": time.perf_counter() - t0}
    # MPS (Aer) for a chain beyond state-vector reach; convergence in bond dimension
    nm = p["n_mps"]
    mps_rows = []
    if nm:
        from qiskit_aer import AerSimulator
        ffm = ff.floquet_trajectory(nm, J, h, tau_z, tau_x, p["n_periods_mps"], init)
        for chi in p["mps_bond_dims"]:
            t0 = time.perf_counter()
            backend = AerSimulator(method="matrix_product_state", matrix_product_state_max_bond_dimension=chi,
                                   matrix_product_state_truncation_threshold=1e-12)
            mzs, mxs, czzs = [], [], []
            for k in p["mps_periods"]:
                qc = C.kicked_ising_circuit(nm, J, h, tau_z, tau_x, k, init)
                ops = {"Mz": C.magnetization_op(nm, "Z"), "Mx": C.magnetization_op(nm, "X")}
                from qiskit.quantum_info import SparsePauliOp
                ops["Czz"] = SparsePauliOp.sum([C.pauli_term(nm, {i: "Z", i + 1: "Z"}, 1.0 / (nm - 1)) for i in range(nm - 1)]).simplify()
                q = qc.copy()
                for key, op in ops.items():
                    q.save_expectation_value(op, list(range(nm)), label=key)
                data = backend.run(q, shots=1).result().data(0)
                mzs.append(float(data["Mz"])); mxs.append(float(data["Mx"])); czzs.append(float(data["Czz"]))
            ks = list(p["mps_periods"])
            mps_rows.append({"chi": chi, "periods": ks, "Mz": mzs, "Mx": mxs, "Czz": czzs,
                             "seconds": time.perf_counter() - t0,
                             "max_dev_Mx_vs_free_fermion": float(np.max(np.abs(np.array(mxs) - ffm["Mx"][ks]))),
                             "max_dev_Czz_vs_free_fermion": float(np.max(np.abs(np.array(czzs) - ffm["Czz"][ks])))})
        ref_mz = np.array(mps_rows[-1]["Mz"])
        for row in mps_rows:
            row["max_dev_Mz_vs_largest_chi"] = float(np.max(np.abs(np.array(row["Mz"]) - ref_mz)))
    big["mps"] = {"n": nm, "rows": mps_rows}
    out["large"] = big
    return out


# ============================================================================= E5: system-size scaling
def exp_scaling(p: Dict[str, Any]) -> Dict[str, Any]:
    J, h, t, init = p["J"], p["h"], p["t"], p["init"]
    out: Dict[str, Any] = {"trotter": [], "free_fermion": [], "noisy": [], "runtime": []}
    # (a) noiseless Trotter error of local observables vs N (state vector, exact reference)
    for n in p["n_statevector"]:
        psi0 = sv.initial_state(n, init)
        t0 = time.perf_counter()
        ex = sv.exact_state(psi0, n, J, h, t)
        t_ex = time.perf_counter() - t0
        e_ex = sv.local_expectations(ex, n)
        out["runtime"].append({"n": n, "method": "exact state vector", "seconds": t_ex})
        for order, r in p["settings"]:
            psi = sv.apply_schedule(psi0, n, trotter_schedule(order, t, r), J, h)
            e = sv.local_expectations(psi, n)
            out["trotter"].append({"n": n, "order": order, "r": r, "rmse_Z": sv.rmse(e["Z"], e_ex["Z"]),
                                   "rmse_X": sv.rmse(e["X"], e_ex["X"]), "rmse_ZZ": sv.rmse(e["ZZ"], e_ex["ZZ"]),
                                   "infidelity": max(1 - sv.fidelity(ex, psi), 0.0), "err_Mz": abs(e["Mz"] - e_ex["Mz"])})
    # (b) free-fermion: exact Trotter error of <X>, <ZZ> for chains far beyond state-vector reach
    for n in p["n_free_fermion"]:
        t0 = time.perf_counter()
        e_ex = ff.exact_expectations(n, J, h, t, init)
        for order, r in p["settings"]:
            e = ff.schedule_expectations(n, trotter_schedule(order, t, r), J, h, init)
            out["free_fermion"].append({"n": n, "order": order, "r": r, "rmse_X": sv.rmse(e["X"], e_ex["X"]),
                                        "rmse_ZZ": sv.rmse(e["ZZ"], e_ex["ZZ"]), "err_Mx": abs(e["Mx"] - e_ex["Mx"])})
        out["runtime"].append({"n": n, "method": "free fermion", "seconds": time.perf_counter() - t0})
    # (c) noisy: fixed setting vs NAT selection (pilot chain n_pilot) vs oracle, infinite shots
    for p2 in p["p2_list"]:
        for n in p["n_noisy"]:
            prob = Problem(n=n, J=J, h=h, t=t, init=init)
            runner = Runner(depolarizing(p2), cache_dir=cache_dir())
            ref = exact_observables(prob)
            cands = candidate_grid(tuple(p["orders"]), tuple(p["steps"]), n=n, max_cz=p["max_layers"] * 2 * (n - 1))
            t0 = time.perf_counter()
            true = {c: loss(run_setting(runner, prob, c, "none", None, None), ref) for c in cands}
            t_all = time.perf_counter() - t0
            pilot = pilot_trotter_table(prob, cands, p["n_pilot"])
            pts = [mirror_attenuation(runner, prob, 2, k, None, None) for k in p["mirror_ks"]]
            model = fit_attenuation(pts, "raw")
            sel = select(cands, model, pilot, n, 10**9)
            sel_cal = select(cands, attenuation_from_calibration(n, p2, p2 / 10), pilot, n, 10**9)
            fixed = Candidate(*p["fixed"])
            best = min(true, key=true.get)
            out["noisy"].append({"n": n, "p2": p2, "fixed": fixed.label(), "loss_fixed": true[fixed],
                                 "nat": sel.cand.label(), "loss_nat": true[sel.cand], "pred_nat": sel.predicted["total"],
                                 "nat_cal": sel_cal.cand.label(), "loss_nat_cal": true[sel_cal.cand],
                                 "oracle": best.label(), "loss_oracle": true[best],
                                 "seconds_all_candidates": t_all, "n_candidates": len(cands),
                                 "pilot_seconds": pilot.seconds, "pilot_n": pilot.n_pilot,
                                 "pilot_eps_selected": pilot.eps[sel.cand], "target_trotter_loss_selected": loss(trotter_observables(prob, sel.cand), ref)})
            # honest cold timing of ONE noisy circuit (the on-disk cache makes t_all meaningless on re-runs)
            cc_fixed = C.compile_native(C.trotter_circuit(n, J, h, t, fixed.r, fixed.order, init))
            t0 = time.perf_counter()
            run_probabilities(cc_fixed, depolarizing(p2))
            out["runtime"].append({"n": n, "method": f"density matrix (one circuit, {fixed.label()}, p2={p2:g})", "seconds": time.perf_counter() - t0})
    # (d) trajectory sampling beyond density-matrix reach (statistical error only)
    for n in p.get("n_trajectory", []):
        prob = Problem(n=n, J=J, h=h, t=t, init=init)
        ref = exact_observables(prob)
        c = Candidate(*p["fixed"])
        cc = C.compile_native(C.trotter_circuit(n, J, h, t, c.r, c.order, init))
        for p2 in p["p2_list"]:
            t0 = time.perf_counter()
            counts = run_counts(cc, depolarizing(p2), p["traj_shots"], seed=0, method="statevector")
            e = sv.probs_expectations(counts_to_probs(counts, n), n)
            out["noisy"].append({"n": n, "p2": p2, "fixed": c.label(), "loss_fixed": loss(e, ref), "trajectory": True,
                                 "shots": p["traj_shots"], "seconds": time.perf_counter() - t0})
            out["runtime"].append({"n": n, "method": f"trajectories ({p['traj_shots']} shots, p2={p2:g})", "seconds": time.perf_counter() - t0})
    return out


# ============================================================================= E6: attenuation-model validation
def exp_attenuation(p: Dict[str, Any]) -> Dict[str, Any]:
    """How well do mirror circuits predict the noise-induced bias of the target circuits?"""
    rows, curves = [], []
    for nd in p["noise_list"]:
        noise = make_noise(nd)
        for n in p["n_list"]:
            for t in p["t_list"]:
                prob = Problem(n=n, J=p["J"], h=p["h"], t=t, init=p["init"])
                runner = Runner(noise, cache_dir=cache_dir())
                pts = [mirror_attenuation(runner, prob, 2, k, None, None) for k in p["mirror_ks"]]
                model = fit_attenuation(pts, "raw")
                bound = attenuation_from_calibration(n, noise.p2, noise.p1_eff)
                curves.append({"noise": noise.describe(), "n": n, "t": t, "L": [q["L"] for q in pts],
                               "f_Z": [q["Z_raw"] for q in pts], "f_ZZ": [q["ZZ_raw"] for q in pts]})
                for order, r in p["candidates"]:
                    c = Candidate(order, r)
                    ideal = trotter_observables(prob, c)
                    noisy = sv.probs_expectations(runner.probs(prob.task("trotter", order, r)), n)
                    w = {"Z": n, "ZZ": n - 1}
                    true = np.sqrt(sum(w[k] * sv.rmse(noisy[k], ideal[k]) ** 2 for k in OBS) / (2 * n - 1))
                    pm = np.sqrt(sum(w[k] * (1 - model.f(k, c.zz_layers)) ** 2 * np.mean(ideal[k] ** 2) for k in OBS) / (2 * n - 1))
                    pb = np.sqrt(sum(w[k] * (1 - bound.f(k, c.zz_layers)) ** 2 * np.mean(ideal[k] ** 2) for k in OBS) / (2 * n - 1))
                    rows.append({"noise": noise.describe(), "n": n, "t": t, "order": order, "r": r, "L": c.zz_layers,
                                 "bias_true": float(true), "bias_mirror": float(pm), "bias_bound": float(pb)})
    return {"rows": rows, "curves": curves}


# ============================================================================= E7: symmetry verification
def exp_symmetry(p: Dict[str, Any]) -> Dict[str, Any]:
    """Parity (prod X) post-selection for |+..+> measured in the X basis; cost = rejected shots."""
    n, J, h = p["n"], p["J"], p["h"]
    rows = []
    for p2 in p["p2_list"]:
        runner = Runner(depolarizing(p2), cache_dir=cache_dir())
        for t in p["t_list"]:
            for order, r in p["settings"]:
                task = ("trotter", n, J, h, 0.0, t, order, r, "plus")
                psi = sv.apply_schedule(sv.initial_state(n, "plus"), n, trotter_schedule(order, t, r), J, h)
                ideal = sv.local_expectations(psi, n)
                probs = runner.probs(task, basis="X")
                post, acc = M.parity_postselect(probs, n, +1)
                e_raw, e_sv = M.x_expectations_from_probs(probs, n), M.x_expectations_from_probs(post, n)
                # finite-shot statistics at fixed total shots (post-selection keeps acc * shots)
                raw_s, sv_s = [], []
                for s in range(p["n_seeds"]):
                    rng = np.random.default_rng(s)
                    emp = sample(probs, p["shots"], rng)
                    pp, _ = M.parity_postselect(emp, n, +1)
                    raw_s.append(sv.rmse(M.x_expectations_from_probs(emp, n)["X"], ideal["X"]))
                    sv_s.append(sv.rmse(M.x_expectations_from_probs(pp, n)["X"], ideal["X"]))
                rows.append({"p2": p2, "t": t, "order": order, "r": r, "acceptance": acc,
                             "rmse_X_raw_inf": sv.rmse(e_raw["X"], ideal["X"]), "rmse_X_sv_inf": sv.rmse(e_sv["X"], ideal["X"]),
                             "rmse_X_raw": float(np.mean(raw_s)), "rmse_X_sv": float(np.mean(sv_s)),
                             "rmse_X_raw_std": float(np.std(raw_s, ddof=1)), "rmse_X_sv_std": float(np.std(sv_s, ddof=1)),
                             "cz": Candidate(order, r).cz_count(n)})
    # applicability check: |0..0> and Neel are NOT parity eigenstates -> acceptance is exactly 1/2 without noise
    acc_up = M.parity_postselect(Runner(NoiseSpec()).probs(("trotter", n, J, h, 0.0, 1.0, 2, 2, "up"), basis="X"), n, +1)[1]
    return {"rows": rows, "noiseless_acceptance_up_state": acc_up, "n": n, "shots": p["shots"]}


# ============================================================================= E8: calibration-based hardware model
def _hw_worker(args) -> Dict[str, Any]:
    kind, payload, cond, common = args
    from . import hardware as HW
    t0 = time.perf_counter()
    if kind == "uniform":
        noise = make_noise(payload)
    else:
        noise = HW.chain_noise(HW.fake_garnet_profile(), payload["chain"], label=payload["label"])
    prob = Problem(n=cond["n"], J=common["J"], h=common["h"], t=cond["t"], init=cond["init"])
    runner = Runner(noise, cache_dir=cache_dir())
    cands = candidate_grid(tuple(common["orders"]), tuple(common["steps"]), n=prob.n, max_cz=common["max_cz"])
    res = benchmark_condition(prob, runner, cands, budget=common["budget"], seeds=tuple(range(common["n_seeds"])),
                              n_pilot=common["n_pilot"], mirror_ks=tuple(common["mirror_ks"]),
                              mirror_shots=common["mirror_shots"], cal_shots=common["cal_shots"])
    res["condition"] = {**cond, "group": payload.get("label", "uniform"), "noise": {"p2": noise.p2}}
    res["seconds"] = time.perf_counter() - t0
    return res


def exp_hardware_model(p: Dict[str, Any]) -> Dict[str, Any]:
    """NAT under *calibration-based virtual* IQM Garnet noise (no hardware run).

    (a) uniform model from the device-wide median fidelities read from IQM Resonance on 2026-11-29;
    (b) per-qubit/per-coupler error profile of iqm-client's IQMFakeGarnet, with the qubit chain chosen
        by a calibration score (best / median / worst chain) -> value of noise-aware qubit mapping.
    """
    from . import hardware as HW
    common = {k: p[k] for k in ("J", "h", "orders", "steps", "max_cz", "budget", "n_seeds", "n_pilot", "mirror_ks", "mirror_shots", "cal_shots")}
    with open(os.path.join(repo_root(), "simulation", "references", p["calibration_file"])) as f:
        cal = json.load(f)
    dm = cal["derived_virtual_noise_model"]
    uniform = {"p2": dm["p2"], "p1": dm["p1"], "readout": dm["readout"], "label": "IQM Garnet median calibration 2026-11-29 (virtual)"}
    jobs = [("uniform", uniform, {"n": p["n"], "t": t, "init": init}, common) for t in p["t_list"] for init in p["init_list"]]
    try:
        prof = HW.fake_garnet_profile()
        ranked = HW.rank_chains(prof, p["n"])
        picks = {"best chain": ranked[0], "median chain": ranked[len(ranked) // 2], "worst chain": ranked[-1]}
    except ImportError:          # optional dependency iqm-client missing: skip the per-coupler part
        prof, ranked, picks = None, [], {}
    for name, (score, chain) in picks.items():
        for t in p["chain_t_list"]:
            jobs.append(("chain", {"chain": list(chain), "label": name}, {"n": p["n"], "t": t, "init": "up"}, common))
    workers = p.get("workers", 1)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_pool_init) as ex:
            results = list(ex.map(_hw_worker, jobs))
    else:
        results = [_hw_worker(j) for j in jobs]
    n_uni = len(p["t_list"]) * len(p["init_list"])
    return {"calibration": cal, "uniform": {"conditions": results[:n_uni], "common": common},
            "chains": {"conditions": results[n_uni:], "n_chains": len(ranked),
                       "picks": {k: {"score": v[0], "chain": list(v[1]),
                                     "mean_p2": float(np.mean(HW.chain_noise(prof, v[1]).p2_bonds))} for k, v in picks.items()},
                       "all_scores": [r[0] for r in ranked],
                       "skipped": None if prof is not None else "iqm-client not installed"}}


# ============================================================================= E9: recover a magnetisation curve
def exp_recover_curve(p: Dict[str, Any]) -> Dict[str, Any]:
    """M_z(t) under device-like noise: tutorial rule (raw) vs fixed + ZNE vs NAT + EM chosen per time point.

    No oracle and no exact reference enter the selection; the exact curve is used for plotting/scoring only.
    """
    n, J, h, init = p["n"], p["J"], p["h"], p["init"]
    noise = make_noise(p["noise"])
    runner = Runner(noise, cache_dir=cache_dir())
    cands = candidate_grid(tuple(p["orders"]), tuple(p["steps"]), n=n, max_cz=p["max_cz"])
    names = ("Fixed LT1 (dt=0.2), raw", "Fixed ST2 (dt=0.2) + ZNE", "NAT + EM")
    rows = []
    for t in p["times"]:
        prob = Problem(n=n, J=J, h=h, t=t, init=init)
        ref = exact_observables(prob)
        pilot = pilot_trotter_table(prob, cands, p["n_pilot"])
        r_fix = max(1, int(round(t / 0.2)))
        mz = {k: [] for k in names}
        ls = {k: [] for k in names}
        chosen = []
        for s in range(p["n_seeds"]):
            rng = np.random.default_rng(s)
            rc = readout_calibration(runner, n, p["cal_shots"], rng)
            pts = [mirror_attenuation(runner, prob, 2, k, p["mirror_shots"], rng, rc) for k in p["mirror_ks"]]
            model = fit_attenuation(pts, "rm", {"Z": n, "ZZ": n - 1}, p["mirror_shots"])
            budget_em = p["budget"] - len(p["mirror_ks"]) * p["mirror_shots"] - 2 * p["cal_shots"]
            sel = select(cands, model, pilot, n, budget_em, MITIGATIONS)
            erng = np.random.default_rng(10_000 + s)
            ests = {
                names[0]: run_setting(runner, prob, Candidate(1, r_fix), "none", p["budget"], erng),
                names[1]: run_setting(runner, prob, Candidate(2, r_fix), "zne_exp", p["budget"] - 2 * p["cal_shots"], erng, readout_cal=rc),
                names[2]: run_setting(runner, prob, sel.cand, sel.mitigation, budget_em, erng, model, rc),
            }
            chosen.append(f"{sel.cand.label()} {sel.mitigation}")
            for k, e in ests.items():
                mz[k].append(float(np.mean(e["Z"])))
                ls[k].append(loss(e, ref))
        rows.append({"t": t, "Mz_exact": ref["Mz"], "chosen": chosen, "chosen_mode": max(set(chosen), key=chosen.count),
                     "cz_fixed": Candidate(1, r_fix).cz_count(n),
                     "Mz_mean": {k: float(np.mean(v)) for k, v in mz.items()}, "Mz_std": {k: float(np.std(v, ddof=1)) for k, v in mz.items()},
                     "loss_mean": {k: float(np.mean(v)) for k, v in ls.items()}, "loss_std": {k: float(np.std(v, ddof=1)) for k, v in ls.items()}})
    return {"rows": rows, "n": n, "noise": noise.describe(), "budget": p["budget"], "methods": list(names)}


# ============================================================================= registry / runner
EXPERIMENTS = {
    "trotter_orders": exp_trotter_orders,
    "noise_sweep": exp_noise_sweep,
    "adaptive": exp_adaptive,
    "floquet": exp_floquet,
    "scaling": exp_scaling,
    "attenuation": exp_attenuation,
    "symmetry": exp_symmetry,
    "hardware_model": exp_hardware_model,
    "recover_curve": exp_recover_curve,
    "heldout": exp_adaptive,
}


def run(name: str, mode: str = "quick", overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Run one experiment with the parameters of simulation/configs/<mode>.json and record it."""
    cfg = load_config(mode)
    params = dict(cfg[name])
    params.update(overrides or {})
    with RunRecorder(name, params, seed=cfg.get("seed", 0), mode=mode) as rec:
        rec.data.update(EXPERIMENTS[name](params))
    return {"meta": rec.meta, "data": json.loads(json.dumps(rec.data, default=_np_default))}


def _np_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))
