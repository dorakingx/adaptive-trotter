"""Noise-Adaptive Trotterization (NAT).

Goal: for a target time ``t`` pick the product-formula order ``p``, the number of steps ``r`` and
the error-mitigation setting that minimise the *total* error of local observables on a noisy
device -- without access to the exact answer at the target size.

Ingredients (all available to an experimentalist):

1. **Algorithmic-error surrogate** eps_T(p, r): Trotter error of the same observables on a small
   *pilot* chain (n_pilot qubits) that is trivially simulable classically.  Local observables have
   an (approximately) size-independent Trotter error, which is validated in the experiments.
2. **Noise-attenuation model** f(L) = exp(-(a L + b)): signal damping after L two-qubit layers.
   Either calibrated on the device with a handful of *mirror circuits* U U^dagger (whose ideal
   outcome is known: the initial state), or bounded from the reported gate error alone.
3. **Error predictor**: E^2 = eps_T^2 + bias_noise^2 + variance/shots, evaluated analytically for
   each mitigation setting (none / mirror rescaling / ZNE-linear / ZNE-exponential).
4. **Selection**: arg-min of the predicted error over the candidate grid.

The *oracle* (exhaustive search scored against the exact solution) is implemented only as an upper
bound on achievable performance; it is not a practical algorithm.

Reduction to the textbook model: with eps_T = A_p t^{p+1}/r^p and small noise,
(1 - f) s ~ a s L ~ B_p eps r, i.e. E(r, p) ~ A_p t^{p+1}/r^p + B_p eps r.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import mitigation as M
from . import statevector as sv
from .execute import Runner
from .schedule import count_layers, trotter_schedule

OBS = ("Z", "ZZ")
MITIGATIONS = ("none", "rescale", "zne_linear", "zne_exp")
DEFAULT_STEPS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)


# ----------------------------------------------------------------------------- problem definition
@dataclass(frozen=True)
class Problem:
    n: int
    J: float = 1.0
    h: float = 1.0
    t: float = 1.0
    init: str = "up"
    hz: float = 0.0

    def task(self, kind: str, order: int, r: int) -> tuple:
        return (kind, self.n, self.J, self.h, self.hz, self.t, order, r, self.init)

    def z_init(self) -> np.ndarray:
        return (1 - 2 * sv.initial_bits(self.n, self.init)).astype(float)


@dataclass(frozen=True, order=True)
class Candidate:
    order: int
    r: int

    @property
    def zz_layers(self) -> int:
        return {1: self.r, 2: self.r + 1, 4: 5 * self.r + 1}[self.order]

    def cz_count(self, n: int) -> int:
        return 2 * (n - 1) * self.zz_layers

    def label(self) -> str:
        return f"p={self.order}, r={self.r}"


def candidate_grid(orders: Sequence[int] = (1, 2, 4), steps: Sequence[int] = DEFAULT_STEPS,
                   n: Optional[int] = None, max_cz: Optional[int] = None) -> List[Candidate]:
    cands = [Candidate(p, r) for p in orders for r in steps]
    if max_cz is not None and n is not None:
        cands = [c for c in cands if c.cz_count(n) <= max_cz]
    return cands


# ----------------------------------------------------------------------------- classical references
def exact_observables(problem: Problem) -> Dict[str, np.ndarray]:
    psi = sv.exact_state(sv.initial_state(problem.n, problem.init), problem.n, problem.J, problem.h,
                         problem.t, problem.hz)
    return sv.local_expectations(psi, problem.n, with_x=False)


def trotter_observables(problem: Problem, cand: Candidate) -> Dict[str, np.ndarray]:
    psi = sv.apply_schedule(sv.initial_state(problem.n, problem.init), problem.n,
                            trotter_schedule(cand.order, problem.t, cand.r), problem.J, problem.h, problem.hz)
    return sv.local_expectations(psi, problem.n, with_x=False)


def loss(est: Dict[str, np.ndarray], ref: Dict[str, np.ndarray]) -> float:
    """RMSE over the local-observable vector [<Z_i>, <Z_i Z_{i+1}>]."""
    return sv.rmse(sv.obs_vector(est, OBS), sv.obs_vector(ref, OBS))


# ----------------------------------------------------------------------------- 1. pilot Trotter surrogate
@dataclass
class PilotTable:
    n_pilot: int
    eps: Dict[Candidate, Dict[str, float]]      # per observable class RMS Trotter error
    s: Dict[str, float]                          # RMS magnitude of the exact observables
    seconds: float = 0.0
    # signed correlation <delta_T * O_exact> between Trotter error and signal (0 if pilot sizes disagree on its sign)
    cross: Dict[Candidate, Dict[str, float]] = field(default_factory=dict)


def pilot_trotter_table(problem: Problem, candidates: Iterable[Candidate], n_pilot: int = 6,
                        sizes: Optional[Sequence[int]] = None, envelope: bool = True) -> PilotTable:
    """Conservative Trotter-error surrogate from small classical pilot chains (no quantum resources).

    For every candidate the surrogate is the *maximum* of the Trotter error over the pilot sizes
    ``sizes`` (default: n_pilot-2, n_pilot-1, n_pilot), followed by a monotone envelope in the number of
    steps (a coarser step is never trusted to be more accurate than a finer one of the same order).

    Rationale: a single pilot size can underestimate the error by an order of magnitude once the light
    cone exceeds the pilot (2 J t > N_pilot) and the step is coarse, through accidental finite-size
    cancellations.  ``sizes=(n_pilot,), envelope=False`` reproduces the naive single-size pilot.
    """
    t0 = time.perf_counter()
    cands = list(candidates)
    top = min(n_pilot, problem.n)
    if sizes is None:
        sizes = sorted({max(3, top - 2), max(3, top - 1), top})
    sizes = [min(m, problem.n) for m in sizes]
    eps = {c: {k: 0.0 for k in OBS} for c in cands}
    xs = {c: {k: [] for k in OBS} for c in cands}
    s = {}
    for m in sizes:
        pp = replace(problem, n=m)
        ex = exact_observables(pp)
        for c in cands:
            tr = trotter_observables(pp, c)
            for k in OBS:
                eps[c][k] = max(eps[c][k], sv.rmse(tr[k], ex[k]))
                xs[c][k].append(float(np.mean((tr[k] - ex[k]) * ex[k])))
        if m == max(sizes):
            s = {k: float(np.sqrt(np.mean(ex[k] ** 2))) for k in OBS}
    # cross term: credited only if all pilot sizes agree on its sign, and then with the smallest magnitude
    cross = {c: {k: (float(np.sign(v[0]) * min(abs(x) for x in v)) if all(np.sign(x) == np.sign(v[0]) for x in v) else 0.0)
                 for k, v in xs[c].items()} for c in cands}
    if envelope:
        raw = {c: dict(v) for c, v in eps.items()}
        for c in cands:
            for k in OBS:
                eps[c][k] = max(raw[c2][k] for c2 in cands if c2.order == c.order and c2.r >= c.r)
    return PilotTable(max(sizes), eps, s, time.perf_counter() - t0, cross)


def fit_power_law(steps: Sequence[int], errors: Sequence[float], t: float, order: int,
                  floor: float = 1e-11) -> Dict[str, float]:
    """Fit eps = A t^{p+1} / r^q on the given points; returns A (with q fixed to p) and the free slope q."""
    r = np.asarray(steps, dtype=float)
    e = np.asarray(errors, dtype=float)
    ok = e > floor
    if ok.sum() < 2:
        return {"A": float("nan"), "slope": float("nan"), "n_points": int(ok.sum())}
    slope, _ = np.polyfit(np.log(r[ok]), np.log(e[ok]), 1)
    A = float(np.exp(np.mean(np.log(e[ok]) + order * np.log(r[ok]))) / t ** (order + 1))
    return {"A": A, "slope": float(-slope), "n_points": int(ok.sum())}


# ----------------------------------------------------------------------------- 2. attenuation model
#: assumed relative systematic error of transferring a mirror-circuit attenuation to the target
#: circuit (validated in experiments/exp_attenuation.py: typically 5-25 %)
TRANSFER_KAPPA = 0.15


@dataclass
class AttenuationModel:
    """Signal attenuation f_k(L, c) = exp(-(c * D_k(L) + b_k)) for observable class k in {Z, ZZ}.

    ``D_k(L)`` is the depth-dependent damping after L two-qubit (ZZ) layers: a piecewise-linear
    interpolation of mirror-circuit data (``L_pts``, ``D_pts``) or a cumulative light-cone table
    (calibration bound).  ``c`` is the ZNE noise-scale factor and ``b_k`` the depth-independent
    (SPAM / readout) attenuation.
    """
    L_pts: Dict[str, np.ndarray]
    D_pts: Dict[str, np.ndarray]
    offset: Dict[str, float]
    sigma_stat: Dict[str, float]
    source: str = "mirror"
    kappa: float = TRANSFER_KAPPA
    info: dict = field(default_factory=dict)

    def damping(self, kind: str, L: float) -> float:
        Ls, Ds = self.L_pts[kind], self.D_pts[kind]
        if L <= Ls[-1]:
            return float(np.interp(L, Ls, Ds))
        k = min(3, len(Ls))
        slope = np.polyfit(Ls[-k:], Ds[-k:], 1)[0] if k >= 2 else Ds[-1] / max(Ls[-1], 1)
        return float(Ds[-1] + max(slope, 0.0) * (L - Ls[-1]))

    def f(self, kind: str, L: float, scale: float = 1.0) -> float:
        return float(np.exp(-(scale * self.damping(kind, L) + self.offset[kind])))

    def rel_sigma(self, kind: str, L: float) -> float:
        """Relative uncertainty of f: pilot shot noise + systematic mirror-to-target transfer error."""
        return float(np.hypot(self.sigma_stat[kind], self.kappa * self.damping(kind, L)))

    def rate(self, kind: str) -> float:
        """Average damping per layer over the calibrated range (for reporting)."""
        Ls, Ds = self.L_pts[kind], self.D_pts[kind]
        return float(Ds[-1] / Ls[-1]) if Ls[-1] > 0 else 0.0


def attenuation_from_calibration(n: int, p2: float, p1: float = 0.0, oneq_per_cz: float = 3.0,
                                 max_layers: int = 400) -> AttenuationModel:
    """Zero-pilot model from reported gate errors: every native gate inside the causal light cone
    of the observable damps it by (1 - p).  This is a pessimistic *bound*: it assumes the
    Heisenberg-evolved observable fills its light cone with non-identity Paulis."""
    per_cz = -np.log1p(-p2) - oneq_per_cz * np.log1p(-p1)
    L_pts, D_pts = {}, {}
    for kind, w0 in (("Z", 1), ("ZZ", 2)):
        cum = [0.0]
        for ell in range(1, max_layers + 1):
            width = min(n, w0 + 2 * (ell - 1))                 # sites covered before this layer
            bonds = min(n - 1, width + 1)                       # bonds touching the support
            cum.append(cum[-1] + 2 * bonds * per_cz)
        L_pts[kind] = np.arange(max_layers + 1, dtype=float)
        D_pts[kind] = np.array(cum)
    return AttenuationModel(L_pts, D_pts, offset={k: 0.0 for k in OBS}, sigma_stat={k: 0.0 for k in OBS},
                            source="calibration-bound", kappa=0.0)


def mirror_attenuation(runner: Runner, problem: Problem, order: int, k: int, shots: Optional[int],
                       rng: Optional[np.random.Generator],
                       readout_cal: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> Dict[str, float]:
    """Measured attenuation of <Z_i>, <Z_i Z_{i+1}> in a depth-matched *half-time mirror circuit*.

    The circuit is S_p(t/2k)^k followed by its inverse: it has the same layer structure and
    rotation angles as the Trotter circuit with r = 2k steps, but its ideal output is the
    initial state, so the measured signal directly gives the attenuation -- no reference needed.
    """
    p = runner.measure(problem.task("mirror", order, k), shots, rng)
    out = {}
    z0 = problem.z_init()
    for tag, pp in (("raw", p), ("rm", M.mitigate_readout(p, *readout_cal) if readout_cal is not None else None)):
        if pp is None:
            continue
        e = sv.probs_expectations(pp, problem.n)
        out[f"Z_{tag}"] = float(np.mean(e["Z"] * z0))
        out[f"ZZ_{tag}"] = float(np.mean(e["ZZ"] * z0[:-1] * z0[1:]))
    out["L"] = 2 * Candidate(order, k).zz_layers
    return out


def fit_attenuation(points: Sequence[Dict[str, float]], tag: str = "raw", n_obs: Optional[Dict[str, int]] = None,
                    shots: Optional[int] = None, kappa: float = TRANSFER_KAPPA) -> AttenuationModel:
    """Monotone piecewise-linear model of -log f versus the number of two-qubit layers."""
    pts = sorted(points, key=lambda p: p["L"])
    L = np.array([p["L"] for p in pts], dtype=float)
    L_pts, D_pts, offset, stat = {}, {}, {}, {}
    for k in OBS:
        f = np.clip(np.array([p[f"{k}_{tag}"] for p in pts]), 1e-3, 1.0)
        y = np.maximum.accumulate(-np.log(f))                 # enforce monotone damping
        if len(L) >= 2:
            b = y[0] - (y[1] - y[0]) / (L[1] - L[0]) * L[0]  # extrapolate to zero depth (SPAM)
            b = float(np.clip(b, 0.0, y[0]))
        else:
            b = 0.0
        L_pts[k] = np.concatenate([[0.0], L])
        D_pts[k] = np.concatenate([[0.0], y - b])
        offset[k] = b
        stat[k] = 0.0
        if shots:
            m = (n_obs or {}).get(k, 1)
            stat[k] = float(np.mean(np.sqrt(np.clip(1 - f**2, 0, None) / (shots * m)) / f))
    return AttenuationModel(L_pts, D_pts, offset, stat, source=f"mirror-{tag}", kappa=kappa,
                            info={"points": [dict(p) for p in pts]})


# ----------------------------------------------------------------------------- 3. error predictor
def predict_error(cand: Candidate, model: AttenuationModel, pilot: PilotTable, n: int, shots: int,
                  mitigation: str = "none", zne_scales: Sequence[int] = (1, 3), signed: bool = True) -> Dict[str, float]:
    """Predicted RMSE of the local-observable vector for one (candidate, mitigation) setting.

    Systematic part.  If the estimator returns g * O_trotter (g = f without mitigation, g = sum_c w_c f^c
    for linear ZNE, g = 1 for rescaling / exponential ZNE within the model), the error of observable i is
    g * delta_i - (1 - g) * O_i with delta = Trotter error, hence

        E_sys^2 = g^2 T^2 - 2 g (1 - g) X + (1 - g)^2 S^2,     T^2 = <delta^2>, S^2 = <O^2>, X = <delta O>.

    ``signed=True`` keeps the cross term X from the pilot (Trotter error and damping can partially
    cancel or add up); ``signed=False`` drops it (errors added in quadrature).
    """
    L = cand.zz_layers
    weights = {"Z": n, "ZZ": n - 1}
    tot = {"trotter": 0.0, "bias": 0.0, "stat": 0.0, "sys": 0.0}
    for k in OBS:
        s = pilot.s[k]
        eT = pilot.eps[cand][k]
        X = pilot.cross.get(cand, {}).get(k, 0.0) if signed else 0.0
        f1 = model.f(k, L)
        extra = 0.0                      # calibration-uncertainty bias of model-based mitigation
        if mitigation == "none":
            g = f1
            var = (1 - (f1 * s) ** 2) / shots
        elif mitigation == "rescale":
            g = 1.0
            extra = model.rel_sigma(k, L) * s
            var = (1 - (f1 * s) ** 2) / (shots * f1**2)
        elif mitigation in ("zne_linear", "zne_exp"):
            sc = np.asarray(zne_scales, dtype=float)
            y = np.array([model.f(k, L, c) for c in sc]) * s
            v = (1 - y**2) / (shots / len(sc))
            w = M.zne_weights(sc, "linear")
            if mitigation == "zne_linear":
                g = float(w @ y) / s if s > 0 else 1.0
                var = float(np.sum(w**2 * v))
            else:
                est = float(np.exp(w @ np.log(np.clip(y, 1e-12, None))))
                g = est / s if s > 0 else 1.0
                var = float(est**2 * np.sum(w**2 * v / np.clip(y, 1e-12, None) ** 2))
        else:
            raise ValueError(mitigation)
        sys2 = max(g * g * eT**2 - 2 * g * (1 - g) * X + (1 - g) ** 2 * s**2, 0.0) + extra**2
        tot["trotter"] += weights[k] * eT**2
        tot["bias"] += weights[k] * (((1 - g) * s) ** 2 + extra**2)
        tot["sys"] += weights[k] * sys2
        tot["stat"] += weights[k] * min(var, 4.0)
    wsum = sum(weights.values())
    out = {k: float(np.sqrt(tot[k] / wsum)) for k in ("trotter", "bias", "stat")}
    out["total"] = float(np.sqrt((tot["sys"] + tot["stat"]) / wsum))
    return out


@dataclass
class Selection:
    cand: Candidate
    mitigation: str
    predicted: Dict[str, float]
    table: Dict[Tuple[Candidate, str], Dict[str, float]]


def select(candidates: Sequence[Candidate], model: AttenuationModel, pilot: PilotTable, n: int, shots: int,
           mitigations: Sequence[str] = ("none",), zne_scales: Sequence[int] = (1, 3), signed: bool = True) -> Selection:
    """Arg-min of the predicted error over candidates x mitigation settings."""
    table = {(c, m): predict_error(c, model, pilot, n, shots, m, zne_scales, signed) for c in candidates for m in mitigations}
    # ties (e.g. noiseless) are broken towards the cheaper circuit
    (c, m) = min(table, key=lambda cm: (round(table[cm]["total"], 12), cm[0].zz_layers))
    return Selection(c, m, table[(c, m)], table)


# ----------------------------------------------------------------------------- execution of a setting
def run_setting(runner: Runner, problem: Problem, cand: Candidate, mitigation: str, shots: Optional[int],
                rng: Optional[np.random.Generator], model: Optional[AttenuationModel] = None,
                readout_cal: Optional[Tuple[np.ndarray, np.ndarray]] = None,
                zne_scales: Sequence[int] = (1, 3)) -> Dict[str, np.ndarray]:
    """Run one (candidate, mitigation) setting with a total of ``shots`` shots; return <Z_i>, <Z_i Z_{i+1}>."""
    task = problem.task("trotter", cand.order, cand.r)
    n = problem.n

    def measured(scale: int, nshots: Optional[int]) -> Dict[str, np.ndarray]:
        p = runner.measure(task, nshots, rng, scale=scale)
        if readout_cal is not None:
            p = M.mitigate_readout(p, *readout_cal)
        return sv.probs_expectations(p, n)

    if mitigation in ("none", "rescale"):
        e = measured(1, shots)
        if mitigation == "rescale":
            e = {k: M.rescale(e[k], model.f(k, cand.zz_layers)) for k in OBS}
        return {k: np.asarray(e[k]) for k in OBS}
    if mitigation in ("zne_linear", "zne_exp"):
        per = None if shots is None else shots // len(zne_scales)
        es = [measured(c, per) for c in zne_scales]
        method = "linear" if mitigation == "zne_linear" else "exp"
        return {k: M.zne_extrapolate(zne_scales, np.array([e[k] for e in es]), method) for k in OBS}
    raise ValueError(mitigation)


def readout_calibration(runner: Runner, n: int, shots: Optional[int], rng) -> Tuple[np.ndarray, np.ndarray]:
    p0 = runner.measure(("cal0", n), shots, rng)
    p1 = runner.measure(("cal1", n), shots, rng)
    return M.estimate_readout(p0, p1, n)


# ----------------------------------------------------------------------------- benchmark of all methods
def fixed_baselines(t: float) -> Dict[str, Candidate]:
    """Noise-unaware fixed step-size rules (the tutorial uses first order with dt = 0.2)."""
    return {
        "Fixed LT1 (dt=0.2)": Candidate(1, max(1, int(round(t / 0.2)))),
        "Fixed ST2 (dt=0.2)": Candidate(2, max(1, int(round(t / 0.2)))),
        "Fixed ST4 (dt=0.5)": Candidate(4, max(1, int(round(t / 0.5)))),
    }


def benchmark_condition(problem: Problem, runner: Runner, candidates: Sequence[Candidate], budget: int = 20000,
                        pilot_sizes: Optional[Sequence[int]] = None, pilot_envelope: bool = True,
                        seeds: Sequence[int] = tuple(range(10)), n_pilot: int = 6,
                        mirror_ks: Sequence[int] = (1, 2, 4, 8, 16), mirror_shots: int = 1000, cal_shots: int = 1000,
                        zne_scales: Sequence[int] = (1, 3), noise_oblivious_tol: float = 1e-2) -> Dict:
    """Evaluate fixed baselines, NAT variants and oracles for one (problem, noise) condition.

    Every method gets the same total shot budget; pilot/calibration shots are charged to it.
    Selection uses only (i) the classical pilot chain and (ii) mirror/calibration circuits.
    The exact solution of the target chain is used *only* for scoring and by the oracles.
    """
    n = problem.n
    ref = exact_observables(problem)
    noise = runner.noise
    pilot = pilot_trotter_table(problem, candidates, n_pilot, pilot_sizes, pilot_envelope)
    fixed = fixed_baselines(problem.t)
    # noise-oblivious: cheapest candidate whose *pilot* Trotter error is below tolerance
    conv = [c for c in candidates if max(pilot.eps[c].values()) < noise_oblivious_tol]
    fixed["Noise-oblivious (converged)"] = min(conv, key=lambda c: c.zz_layers) if conv else max(candidates, key=lambda c: c.zz_layers)

    pilot_naive = pilot_trotter_table(problem, candidates, n_pilot, sizes=(min(n_pilot, n),), envelope=False)
    cal_model = attenuation_from_calibration(n, noise.p2, noise.p1_eff)
    methods: Dict[str, List[float]] = {}
    chosen: Dict[str, List[str]] = {}
    extra = {"mirror_models": []}

    def record(name: str, val: float, what: str) -> None:
        methods.setdefault(name, []).append(val)
        chosen.setdefault(name, []).append(what)

    em_budget = budget - len(mirror_ks) * mirror_shots - 2 * cal_shots
    nat_budget = budget - len(mirror_ks) * mirror_shots

    for seed in seeds:
        rng = np.random.default_rng(seed)
        # ---- pilot data (selection side)
        rc = readout_calibration(runner, n, cal_shots, rng)
        pts = [mirror_attenuation(runner, problem, 2, r, mirror_shots, rng, rc) for r in mirror_ks]
        nobs = {"Z": n, "ZZ": n - 1}
        model_raw = fit_attenuation(pts, "raw", nobs, mirror_shots)
        model_rm = fit_attenuation(pts, "rm", nobs, mirror_shots)
        extra["mirror_models"].append({"raw": {"L": model_raw.L_pts["Z"], "D_Z": model_raw.D_pts["Z"], "D_ZZ": model_raw.D_pts["ZZ"], "offset": model_raw.offset},
                                       "rm": {"L": model_rm.L_pts["Z"], "D_Z": model_rm.D_pts["Z"], "D_ZZ": model_rm.D_pts["ZZ"], "offset": model_rm.offset}})

        # ---- evaluation side (independent random stream)
        erng = np.random.default_rng(10_000 + seed)
        for name, c in fixed.items():
            record(name, loss(run_setting(runner, problem, c, "none", budget, erng), ref), c.label())
        c0 = fixed["Fixed ST2 (dt=0.2)"]
        record("Fixed ST2 + ZNE", loss(run_setting(runner, problem, c0, "zne_exp", budget - 2 * cal_shots, erng,
                                                   readout_cal=rc, zne_scales=zne_scales), ref), c0.label() + " zne_exp")

        sel = select(candidates, cal_model, pilot, n, budget, ("none",))
        record("NAT-cal (0 pilot circuits)", loss(run_setting(runner, problem, sel.cand, "none", budget, erng), ref), sel.cand.label())

        sel = select(candidates, model_raw, pilot, n, nat_budget, ("none",))
        record("NAT (mirror pilot)", loss(run_setting(runner, problem, sel.cand, "none", nat_budget, erng), ref), sel.cand.label())
        extra.setdefault("nat_predicted", []).append(sel.predicted["total"])

        # ablations: quadrature predictor (no cross term); naive single-size pilot without envelope
        sel = select(candidates, model_raw, pilot, n, nat_budget, ("none",), signed=False)
        record("NAT, quadrature (ablation)", loss(run_setting(runner, problem, sel.cand, "none", nat_budget, erng), ref), sel.cand.label())
        sel = select(candidates, model_raw, pilot_naive, n, nat_budget, ("none",), signed=False)
        record("NAT, single pilot (ablation)", loss(run_setting(runner, problem, sel.cand, "none", nat_budget, erng), ref), sel.cand.label())

        sel = select(candidates, model_rm, pilot, n, em_budget, MITIGATIONS, zne_scales)
        est = run_setting(runner, problem, sel.cand, sel.mitigation, em_budget, erng, model_rm, rc, zne_scales)
        record("NAT + EM", loss(est, ref), f"{sel.cand.label()} {sel.mitigation}")
        extra.setdefault("nat_em_predicted", []).append(sel.predicted["total"])

    # ---- oracles: selection by the TRUE expected loss (exact reference; many dedicated draws),
    #      then scored on the same evaluation streams as every other method.
    orng = np.random.default_rng(777)
    rc_inf = readout_calibration(runner, n, None, None)
    pts_inf = [mirror_attenuation(runner, problem, 2, k, None, None, rc_inf) for k in mirror_ks]
    model_inf = fit_attenuation(pts_inf, "rm")
    n_draws = 16
    raw_mean = {c: float(np.mean([loss(run_setting(runner, problem, c, "none", budget, orng), ref) for _ in range(n_draws)]))
                for c in candidates}
    em_mean = {(c, m): float(np.mean([loss(run_setting(runner, problem, c, m, em_budget, orng, model_inf, rc_inf, zne_scales), ref)
                                      for _ in range(n_draws)]))
               for c in candidates for m in MITIGATIONS}
    c_or = min(raw_mean, key=raw_mean.get)
    cm_or = min(em_mean, key=em_mean.get)
    # sign-agnostic oracle: true Trotter error and true noise bias of the TARGET, combined in quadrature
    # (the best one can do without exploiting the relative sign of the two error sources)
    comp = {}
    for c in candidates:
        ideal = trotter_observables(problem, c)
        noisy = run_setting(runner, problem, c, "none", None, None)
        comp[c] = (loss(ideal, ref), loss(noisy, ideal))
    c_q = min(candidates, key=lambda c: comp[c][0] ** 2 + comp[c][1] ** 2)
    for seed in seeds:
        erng = np.random.default_rng(20_000 + seed)
        rc = readout_calibration(runner, n, cal_shots, erng)
        pts = [mirror_attenuation(runner, problem, 2, k, mirror_shots, erng, rc) for k in mirror_ks]
        model_rm = fit_attenuation(pts, "rm", {"Z": n, "ZZ": n - 1}, mirror_shots)
        record("Oracle", loss(run_setting(runner, problem, c_or, "none", budget, erng), ref), c_or.label())
        record("Oracle, sign-agnostic", loss(run_setting(runner, problem, c_q, "none", budget, erng), ref), c_q.label())
        record("Oracle + EM", loss(run_setting(runner, problem, cm_or[0], cm_or[1], em_budget, erng, model_rm, rc, zne_scales), ref),
               f"{cm_or[0].label()} {cm_or[1]}")

    summary = {}
    for name, vals in methods.items():
        v = np.array(vals)
        mode = max(set(chosen[name]), key=chosen[name].count)
        summary[name] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                         "sem": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0,
                         "values": v.tolist(), "chosen": chosen[name], "chosen_mode": mode}
    noiseless_trotter = {c.label(): loss(trotter_observables(problem, c), ref) for c in candidates}
    return {
        "problem": problem.__dict__, "noise": noise.describe(), "budget": budget,
        "summary": summary,
        "oracle_table_raw": {c.label(): raw_mean[c] for c in candidates},
        "oracle_table_em": {f"{c.label()} {m}": v for (c, m), v in em_mean.items()},
        "trotter_error_target": noiseless_trotter,
        "noise_bias_target": {c.label(): comp[c][1] for c in candidates},
        "pilot": {"n_pilot": pilot.n_pilot, "seconds": pilot.seconds,
                  "eps": {c.label(): pilot.eps[c] for c in candidates}, "s": pilot.s},
        "circuits": {"candidates": len(candidates), "mirror": len(mirror_ks), "readout_cal": 2},
        "cz": {c.label(): c.cz_count(n) for c in candidates},
        "extra": extra,
    }
