"""Tests of the noisy execution layer, error mitigation and the adaptive selector."""

import numpy as np
import pytest
from qiskit.quantum_info import Operator

from adaptive_trotter import circuits as C
from adaptive_trotter import mitigation as M
from adaptive_trotter import statevector as sv
from adaptive_trotter.adaptive import (Candidate, Problem, attenuation_from_calibration, benchmark_condition,
                                       candidate_grid, exact_observables, fit_attenuation, loss,
                                       mirror_attenuation, pilot_trotter_table, predict_error, run_setting, select,
                                       trotter_observables)
from adaptive_trotter.execute import Runner, apply_readout_error, run_probabilities, sample
from adaptive_trotter.noise import NoiseSpec, coherent, depolarizing, thermal
from adaptive_trotter.schedule import trotter_schedule

N = 4


def test_noiseless_limit_matches_statevector():
    prob = Problem(n=N, t=1.2)
    runner = Runner(NoiseSpec())
    p = runner.probs(prob.task("trotter", 2, 3))
    psi = sv.apply_schedule(sv.initial_state(N), N, trotter_schedule(2, 1.2, 3), 1.0, 1.0)
    assert np.allclose(p, np.abs(psi) ** 2, atol=1e-10)
    # tiny noise -> tiny deviation (continuity of the noiseless limit)
    p_eps = Runner(depolarizing(1e-7)).probs(prob.task("trotter", 2, 3))
    assert np.max(np.abs(p_eps - p)) < 1e-5


def test_compiled_circuit_is_equivalent_and_native():
    qc = C.trotter_circuit(N, 1.0, 0.7, 0.9, 2, 4, "neel")
    cc = C.compile_native(qc)
    assert set(cc.count_ops()) <= {"r", "cz"}
    assert Operator(cc).equiv(Operator(qc))
    folded = C.fold_two_qubit_gates(cc, 3)
    assert C.two_qubit_gate_count(folded) == 3 * C.two_qubit_gate_count(cc)
    assert Operator(folded).equiv(Operator(qc))


def test_depolarizing_damps_signal_monotonically():
    prob = Problem(n=N, t=1.0)
    mz = [sv.probs_expectations(Runner(depolarizing(p)).probs(prob.task("mirror", 2, 2)), N)["Mz"] for p in (0, 1e-3, 1e-2)]
    assert np.isclose(mz[0], 1.0) and mz[0] > mz[1] > mz[2] > 0


def test_noise_models_build():
    for spec in (depolarizing(1e-3), thermal(1e-3), coherent(1e-3, 0.02)):
        p = run_probabilities(C.compile_native(C.trotter_circuit(3, 1, 1, 0.5, 2, 2)), spec)
        assert np.isclose(p.sum(), 1.0, atol=1e-6) and np.all(p > -1e-9)
    assert NoiseSpec().build() is None


def test_readout_error_and_mitigation_roundtrip():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(2**N))
    noisy = apply_readout_error(p, N, (0.02, 0.05))
    assert np.isclose(noisy.sum(), 1.0)
    cal0 = apply_readout_error(np.eye(2**N)[0], N, (0.02, 0.05))
    cal1 = apply_readout_error(np.eye(2**N)[-1], N, (0.02, 0.05))
    e0, e1 = M.estimate_readout(cal0, cal1, N)
    assert np.allclose(e0, 0.02) and np.allclose(e1, 0.05)
    assert np.allclose(M.mitigate_readout(noisy, e0, e1), p, atol=1e-12)


def test_sampling_is_reproducible_with_seed():
    p = np.array([0.1, 0.2, 0.3, 0.4])
    a = sample(p, 1000, np.random.default_rng(42))
    b = sample(p, 1000, np.random.default_rng(42))
    c = sample(p, 1000, np.random.default_rng(43))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert sample(p, None, None) is p


def test_zne_extrapolation():
    scales = [1, 3, 5]
    y = np.array([[0.8 * np.exp(-0.1 * c), -0.5 * np.exp(-0.2 * c)] for c in scales])
    assert np.allclose(M.zne_extrapolate(scales, y, "exp"), [0.8, -0.5], atol=1e-12)
    lin = np.array([[1.0 - 0.1 * c] for c in scales])
    assert np.allclose(M.zne_extrapolate(scales, lin, "linear"), [1.0])
    assert np.allclose(M.zne_extrapolate(scales, lin, "richardson"), [1.0])
    # sign change -> safe fallback to linear
    mixed = np.array([[0.1], [-0.1], [-0.3]])
    assert np.allclose(M.zne_extrapolate(scales, mixed, "exp"), M.zne_extrapolate(scales, mixed, "linear"))


def test_symmetry_verification_parity():
    n = 4
    # |+...+> evolved under the parity-conserving Trotter circuit, measured in the X basis
    qc = C.add_basis_rotation(C.trotter_circuit(n, 1.0, 1.0, 0.8, 2, 2, init="plus"), "X")
    cc = C.compile_native(qc)
    ideal = run_probabilities(cc, None)
    post, acc = M.parity_postselect(ideal, n, +1)
    assert np.isclose(acc, 1.0, atol=1e-10)                         # symmetry holds exactly
    noisy = run_probabilities(cc, depolarizing(2e-2))
    post, acc = M.parity_postselect(noisy, n, +1)
    assert 0.5 < acc < 1.0
    err_raw = abs(M.x_expectations_from_probs(noisy, n)["Mx"] - M.x_expectations_from_probs(ideal, n)["Mx"])
    err_sv = abs(M.x_expectations_from_probs(post, n)["Mx"] - M.x_expectations_from_probs(ideal, n)["Mx"])
    assert err_sv < err_raw
    # the same check is NOT applicable to |0..0>: it is not a parity eigenstate
    qc0 = C.compile_native(C.add_basis_rotation(C.trotter_circuit(n, 1.0, 1.0, 0.8, 2, 2, init="up"), "X"))
    _, acc0 = M.parity_postselect(run_probabilities(qc0, None), n, +1)
    assert np.isclose(acc0, 0.5, atol=1e-10)


def test_mirror_attenuation_and_model():
    prob = Problem(n=N, t=1.0)
    clean = mirror_attenuation(Runner(NoiseSpec()), prob, 2, 2, None, None)
    assert np.isclose(clean["Z_raw"], 1.0) and np.isclose(clean["ZZ_raw"], 1.0) and clean["L"] == 6
    runner = Runner(depolarizing(5e-3))
    pts = [mirror_attenuation(runner, prob, 2, k, None, None) for k in (1, 2, 4)]
    model = fit_attenuation(pts)
    assert model.f("Z", 0) == pytest.approx(1.0, abs=0.05)
    assert model.f("Z", 4) > model.f("Z", 10) > model.f("Z", 30) > 0
    assert model.f("Z", 10, scale=3) < model.f("Z", 10)
    bound = attenuation_from_calibration(N, 5e-3, 5e-4)
    assert bound.f("Z", 10) <= model.f("Z", 10) + 0.02      # the light-cone bound is pessimistic


def test_selector_prefers_shallower_circuits_at_higher_noise():
    prob = Problem(n=N, t=2.0)
    cands = candidate_grid(steps=(1, 2, 4, 8, 16, 32), n=N)
    pilot = pilot_trotter_table(prob, cands, n_pilot=N)
    layers = []
    for p2 in (1e-5, 1e-3, 3e-2):
        sel = select(cands, attenuation_from_calibration(N, p2, p2 / 10), pilot, N, 10**6)
        layers.append(sel.cand.zz_layers)
        assert {"trotter", "bias", "stat", "total"} <= set(sel.predicted)
    assert layers[0] > layers[1] > layers[2]
    assert predict_error(Candidate(2, 4), attenuation_from_calibration(N, 0.0), pilot, N, 10**9)["bias"] == 0.0


def test_conservative_pilot_is_never_below_the_naive_one_and_signed_predictor_reduces_to_quadrature():
    prob = Problem(n=8, t=4.0)
    cands = candidate_grid(steps=(2, 4, 6, 8, 16), n=8)
    naive = pilot_trotter_table(prob, cands, n_pilot=6, sizes=(6,), envelope=False)
    cons = pilot_trotter_table(prob, cands, n_pilot=6)
    for c in cands:
        for k in ("Z", "ZZ"):
            assert cons.eps[c][k] >= naive.eps[c][k] - 1e-15
            assert abs(cons.cross[c][k]) <= cons.eps[c][k] * cons.s[k] + 1e-12       # Cauchy-Schwarz
    model = attenuation_from_calibration(8, 5e-3, 5e-4)
    c = Candidate(2, 8)
    quad = predict_error(c, model, cons, 8, 10**9, signed=False)
    assert quad["total"] == pytest.approx(np.hypot(*[np.sqrt(sum(w * x**2 for w, x in zip((8, 7), v)) / 15) for v in (
        [model.f(k, c.zz_layers) * cons.eps[c][k] for k in ("Z", "ZZ")], [(1 - model.f(k, c.zz_layers)) * cons.s[k] for k in ("Z", "ZZ")])]), rel=1e-6)
    # the known failure of the naive pilot: coarse first-order step at t = 4 looks accurate on 6 qubits only
    bad = Candidate(1, 6)
    true = loss(trotter_observables(prob, bad), exact_observables(prob))
    assert max(naive.eps[bad].values()) < 0.3 * true < max(cons.eps[bad].values()) * 1.5


def test_benchmark_is_reproducible_and_oracle_is_a_lower_bound():
    prob = Problem(n=N, t=1.5)
    cands = candidate_grid(steps=(1, 2, 4, 8), n=N)
    kw = dict(budget=12000, seeds=(0, 1, 2), n_pilot=N, mirror_ks=(1, 2, 4), mirror_shots=500, cal_shots=500)
    a = benchmark_condition(prob, Runner(depolarizing(5e-3, readout=(0.01, 0.02))), cands, **kw)
    b = benchmark_condition(prob, Runner(depolarizing(5e-3, readout=(0.01, 0.02))), cands, **kw)
    assert a["summary"]["NAT + EM"]["values"] == b["summary"]["NAT + EM"]["values"]
    s = a["summary"]
    assert s["Oracle"]["mean"] <= min(s[k]["mean"] for k in s if k.startswith("Fixed") and "ZNE" not in k) + 3 * s["Oracle"]["sem"] + 1e-3
    assert s["NAT + EM"]["mean"] < s["Fixed ST2 (dt=0.2)"]["mean"]


def test_run_setting_infinite_shot_rescale_recovers_signal():
    prob = Problem(n=N, t=0.6)
    runner = Runner(depolarizing(5e-3))
    ref = exact_observables(prob)
    pts = [mirror_attenuation(runner, prob, 2, k, None, None) for k in (1, 2, 4, 8)]
    model = fit_attenuation(pts)
    c = Candidate(2, 8)
    raw = loss(run_setting(runner, prob, c, "none", None, None), ref)
    for mit in ("rescale", "zne_exp", "zne_linear"):
        assert loss(run_setting(runner, prob, c, mit, None, None, model), ref) < raw
