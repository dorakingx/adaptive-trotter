#!/usr/bin/env python
"""Builds simulation/notebooks/adaptive_trotter.ipynb (un-executed).  Execute it with

    ADAPTIVE_TROTTER_MODE=quick jupyter nbconvert --to notebook --execute --inplace simulation/notebooks/adaptive_trotter.ipynb
"""
import os

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# =============================================================================================== title / abstract
md(r"""
# Noise-Adaptive Trotterization for Quantum Many-Body Dynamics

**Qiskit Fall Fest 2026 Hackathon (QuantumGrad) · Beyond track · BasQ Trotterization challenge (Advanced level)**
**Team:** Adaptive Trotter (solo entry, Tomoya Hatanaka) · **Repository:** https://github.com/dorakingx/adaptive-trotter

## 1. Abstract

Digital quantum simulation on a noisy processor has two opposing error sources: the product-formula
(Trotter) error falls as the number of steps $r$ and the order $p$ grow, while the hardware-noise error rises
with every additional layer of two-qubit gates. The best $(p, r)$ therefore depends on the device, the
evolution time and the observable, and the textbook rule "use a small step" is wrong on today's hardware.

This notebook (i) solves the official BasQ Trotterization challenge up to its *Advanced* level for the
transverse-field Ising model (TFIM) and the kicked (Floquet) Ising model, and (ii) proposes and benchmarks
**Noise-Adaptive Trotterization (NAT)**: a selector that picks the formula order, the number of steps and the
error-mitigation setting *before* the production run, using only

1. a classical **pilot chain** of 6 qubits (Trotter error of the target observables), and
2. five **depth-matched mirror circuits** $UU^\dagger$ on the device (signal attenuation versus depth),

and never the exact answer at the target size. An exhaustive search scored against the exact solution is used
only as an **oracle** upper bound. Selection data and scoring data are strictly separated, and every method
receives the same shot budget (pilot shots are charged to NAT).

**Main findings** (all numbers are produced by the cells below; the committed outputs are the *full* mode):

* **Product formulas (noiseless, $N\le20$).** Fitted convergence exponents match theory (state infidelity
  $\propto r^{-2p}$: 1.98 / 4.03 / 8.11 for $p=1,2,4$ at $N=12$). For $Z$-basis product states and $Z$-diagonal
  observables the first-order formula is *exactly* as accurate as the second-order one (an identity we prove and
  unit-test), with one two-qubit layer fewer. Merging commuting layers cuts the CZ count of the 2nd/4th-order
  formulas by up to 49 %.
* **Noise moves the optimum.** With depolarizing strength $\varepsilon$ per CZ ($N=8$), the best order changes
  from 4th ($\varepsilon=10^{-4}$) to 2nd ($10^{-3}$) to 1st ($\ge5\times10^{-3}$), and the optimal step number falls with
  $\varepsilon$ roughly as $\varepsilon^{-1/(p+1)}$; the simple two-term model reproduces the trend, but only to
  within a factor of about 3 in $r^*$ for $\varepsilon\le5\times10^{-3}$; at $\varepsilon=10^{-2}$ no linear-response regime is left to fit.
* **NAT vs fixed rules (40 conditions, $N=8$, 20 000 shots per method, 10 seeds; geometric-mean RMSE of local
  observables).** Tutorial rule (1st order, $\delta=0.2$): 0.080. NAT without mitigation: **0.058** (−28 %), within
  8 % of the oracle (0.053), better than the tutorial rule in 93 % of the conditions. Ablations: single-size
  pilot 0.074, sign-agnostic predictor 0.068.
* **With error mitigation.** Fixed 2nd order + ZNE: 0.040. **NAT + EM: 0.024** (−41 %; better in 82 % of the
  conditions); oracle + EM: 0.017. So a gap of 1.35× to the oracle remains.
* **Held-out check** (16 conditions with other couplings, run once after the method was frozen): NAT 0.075 vs
  0.091 (tutorial rule), 1.14× oracle; NAT + EM 0.022 vs 0.030 (fixed ZNE recipe), 1.09× oracle.
* **Size transfer.** For $N=10$ with pilots of at most 6 qubits, NAT is within 1 % of the oracle (4 conditions).
* **Where it fails.** Under coherent CZ over-rotation the mirror pilot is blind and NAT + EM is up to 4.6× *worse*
  than the fixed ZNE recipe; under amplitude damping at late times it is on par or worse. A naive
  single-size pilot failed badly at $t=4$ during development (kept as an ablation).
* **Floquet (kicked Ising, $N=8$, $\varepsilon=5\times10^{-3}$).** After 30 periods (420 CZ) the raw magnetization is
  0.24 against an exact 0.68; depth-adaptive mitigation returns $0.64\pm0.02$. Over 30 periods the adaptive
  choice (RMSE 0.076) beats every single mitigation setting (best: 0.088).
* **Verification without diagonalization.** State vector and free-fermion solver agree to $3\times10^{-14}$ at
  $N=20$; an MPS at $N=50$ converges to the exact free-fermion values to $7\times10^{-7}$ at bond dimension 128.
* **IQM Garnet (virtual, from today's median calibration).** NAT + EM 0.032 vs 0.044 (fixed ZNE recipe) vs 0.101
  (tutorial rule, raw); choosing the best instead of the worst 8-qubit chain by calibration score lowers the
  NAT + EM error from 0.038 to 0.026 at $t=1$.

**Scope and honesty statement.** All results are *classical simulations* (Qiskit Aer density-matrix /
state-vector / MPS, plus an exact free-fermion solver). **No circuit was executed on real hardware**: the IQM
Resonance account available during the hackathon had 0 credits, and no paid job was submitted. Section 9
uses *calibration-based virtual noise models* of IQM Garnet and a dry run on `IQMFakeGarnet`; these are
clearly labelled and are not hardware validation.
""")

# =============================================================================================== setup
md(r"""
### How to run this notebook

| mode | what happens | time (Apple M2 Pro) |
|---|---|---|
| `quick` (default) | every experiment is recomputed on reduced grids | about 2 minutes |
| `full` | loads the recorded full-grid results from `simulation/results/` | seconds |
| `full` + `ADAPTIVE_TROTTER_RERUN=1` | recomputes the full grids from scratch | about 40 minutes |

Select the mode with the environment variable `ADAPTIVE_TROTTER_MODE` or by editing the next cell.
Installation: `pip install -e ".[notebook,test,iqm]"` from the repository root (Python ≥ 3.10).
""")

code(r"""
import os, sys, json, time, platform, warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Markdown, display

import qiskit, qiskit_aer
import adaptive_trotter
from adaptive_trotter import circuits as C, statevector as sv, freefermion as ff, mitigation as M, plotting as P
from adaptive_trotter import hardware as HW
from adaptive_trotter.adaptive import (Problem, Candidate, candidate_grid, pilot_trotter_table, mirror_attenuation,
                                       fit_attenuation, attenuation_from_calibration, select, predict_error, run_setting,
                                       readout_calibration, exact_observables, trotter_observables, loss, MITIGATIONS)
from adaptive_trotter.execute import Runner
from adaptive_trotter.noise import NoiseSpec, depolarizing
from adaptive_trotter.schedule import trotter_schedule, floquet_schedule, count_layers, SUZUKI_S, SUZUKI_MID
from adaptive_trotter.experiments import run, load_config
from adaptive_trotter.runlog import load_latest

MODE  = os.environ.get("ADAPTIVE_TROTTER_MODE", "quick")          # "quick" or "full"
RERUN = os.environ.get("ADAPTIVE_TROTTER_RERUN", "0") == "1"      # recompute full results instead of loading them
SAVE_FIGURES = MODE == "full"                                      # figures in simulation/figures/ come from full mode

_results = {}
def get(name):
    "Results of one experiment: recorded full run, or a fresh run in the selected mode."
    if name not in _results:
        if MODE == "full" and not RERUN:
            try:
                _results[name] = load_latest(name, "full")
            except FileNotFoundError:
                _results[name] = run(name, "full")
        else:
            _results[name] = run(name, MODE)
    return _results[name]

def table(rows, headers):
    "Render a list of rows as a markdown table."
    fmt = lambda v: (f"{v:.4g}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows]
    display(Markdown("\n".join(lines)))

def show(fig, name):
    if SAVE_FIGURES:
        P.save(fig, name)
    plt.show()

print(f"mode = {MODE} (rerun = {RERUN}) | python {platform.python_version()} | qiskit {qiskit.__version__} | "
      f"qiskit-aer {qiskit_aer.__version__} | numpy {np.__version__} | adaptive_trotter {adaptive_trotter.__version__}")
""")

# =============================================================================================== 2 problem statement
md(r"""
## 2. Problem Statement

**Official challenge** (BasQ tutorial *"Simulating Quantum Dynamics: The Transverse-Field Ising Model"*,
B. Tirado, distributed in `quantumgrad/Qiskit-Fall-Fest-2026/QFF26-hackathon-prompts`): simulate the real-time
dynamics of

$$H = -J\sum_{i=0}^{N-2} Z_i Z_{i+1} - h\sum_{i=0}^{N-1} X_i \qquad\text{(open chain)}$$

with Trotterized circuits and track the magnetization $M_z(t)=\frac1N\sum_i\langle Z_i\rangle$. The tutorial
defines three levels; the Beyond track requires the Advanced one.

| level | official task | where it is answered |
|---|---|---|
| Beginner | correlations $\langle Z_iZ_j\rangle$ and their spreading; step-size study and error scaling; accuracy vs depth; higher-order formulas | §4.1 |
| Intermediate | depth-limited regime under realistic noise; error mitigation (ZNE, readout mitigation, …) and circuit compression; recover a curve the raw device gets wrong | §4.2, §7 |
| Advanced | larger systems and/or kicked (Floquet) Ising; trustworthy mitigated expectation values on real hardware; argue correctness without exact diagonalization (classical checks, limiting cases, consistency across step sizes and mitigation settings) | §4.3, §8, §9 |

**Research question added by this project.** Given a device and a target time, *which* product formula, *how
many* steps and *which* mitigation should be run, and can this be decided cheaply and without knowing the answer?

**Hardware status.** The Advanced level asks for real-hardware expectation values. No hardware credits were
available on the participant's IQM Resonance account during the hackathon (balance 0.00, checked on
2026-11-29), so this requirement is **not met**; it is replaced by calibration-based virtual models and a
tested dry-run pipeline (§9). Everything else in the table is implemented and verified.
""")

# =============================================================================================== 3 theory
md(r"""
## 3. Theoretical Background

**Product formulas.** With $H=H_{ZZ}+H_X$ (both trivially exponentiable) and $\delta=t/r$:

$$U_1(t,r)=\big[e^{-iH_{ZZ}\delta}e^{-iH_X\delta}\big]^r,\qquad
U_2(t,r)=\big[e^{-iH_{ZZ}\delta/2}e^{-iH_X\delta}e^{-iH_{ZZ}\delta/2}\big]^r,$$
$$S_4(\delta)=S_2(s\delta)^2\,S_2\big((1-4s)\delta\big)\,S_2(s\delta)^2,\qquad s=\frac{1}{4-4^{1/3}}\approx 0.4145 ,$$

with operator-norm error $\|U_p(t,r)-e^{-iHt}\|=O(t^{p+1}/r^{p})$ [Trotter 1959; Suzuki 1990, 1991; Childs et al. 2021].
The middle coefficient $1-4s\approx-0.658$ is **negative**: the fourth-order formula evolves backwards in time
for part of each step, so its total rotation angle per step is $|s|\cdot4+|1-4s|\approx 2.32$ times that of a
second-order step.

**Circuit cost.** $e^{-iH_X\tau}$ is one layer of $R_X$; $e^{-iH_{ZZ}\tau}$ is one layer of $R_{ZZ}$ gates
(depth 2 on a chain), each compiled to **2 CZ** on IQM-style hardware (native gates: PRX and CZ). Adjacent
$ZZ$ half-layers of neighbouring steps commute and are merged exactly, giving
$L_1=r$, $L_2=r+1$, $L_4=5r+1$ two-qubit layers and $2(N-1)L_p$ CZ gates.

**Kicked (Floquet) Ising model.** The Floquet operator
$$U_F=e^{-iH_{ZZ}\tau_z}\,e^{-iH_X\tau_x},\qquad |\psi(n)\rangle=U_F^n|\psi(0)\rangle$$
*is the model*: there is no Trotter error to speak of, at any $\tau_z,\tau_x$. A first-order Trotter step of size
$\delta$ is the special case $\tau_z=\tau_x=\delta$; conversely, large-step Trotter dynamics is genuinely
different (Floquet) physics [Heyl, Hauke, Zoller 2019]. For the Floquet model only hardware noise limits accuracy.

**Noise versus algorithmic error.** A local Pauli expectation value passing through $G$ noisy gates in its
causal cone is attenuated roughly as $f\simeq e^{-\lambda G}$. To first order the total error is

$$E(r,p)\;\approx\;\underbrace{A_p\,\frac{t^{p+1}}{r^{p}}}_{\text{Trotter}}\;+\;\underbrace{B_p\,\varepsilon\,r}_{\text{noise}},
\qquad r^*=\Big(\frac{p\,A_p\,t^{p+1}}{B_p\,\varepsilon}\Big)^{\frac1{p+1}},\qquad E^*\propto \varepsilon^{\frac{p}{p+1}} .$$

This trade-off is established prior work [Knee & Munro 2015; Endo et al. 2019; Clinton et al. 2021;
Avtandilyan & Pogosov 2025; Xu et al. 2025]. We treat the formula as an approximation whose range of validity
is tested in §7.1; NAT itself does **not** assume it (it uses a measured attenuation curve and a pilot error table).

**Exactly solvable structure used for verification.** Without a longitudinal field both layers are quadratic
in Jordan–Wigner Majorana fermions, so $\langle X_i\rangle$ and $\langle Z_iZ_{i+1}\rangle$ after *any* Trotter
or Floquet circuit, and after the exact evolution, follow from a $2N\times2N$ orthogonal rotation
(`adaptive_trotter.freefermion`). This provides exact references at $N=50$–$256$ where state vectors are impossible.
""")

code(r"""
# Sanity checks of the building blocks (the full test-suite is in simulation/tests, 40+ tests)
n, J, h, t = 6, 1.0, 1.0, 1.3
from scipy.linalg import expm
from qiskit.quantum_info import Statevector
psi0 = sv.initial_state(n, "up")
exact = expm(-1j * C.tfim_hamiltonian(n, J, h).to_matrix() * t) @ psi0
print("exact engine vs scipy expm      :", np.abs(sv.exact_state(psi0, n, J, h, t) - exact).max())
rows = []
for p in (1, 2, 4):
    sched = trotter_schedule(p, t, 4)
    eng = sv.apply_schedule(psi0, n, sched, J, h)
    qis = Statevector(C.trotter_circuit(n, J, h, t, 4, p)).data
    lay = count_layers(sched)
    rows.append([p, np.abs(eng - qis).max(), 1 - sv.fidelity(exact, eng), lay["zz_layers"], lay["negative_layers"],
                 C.two_qubit_gate_count(C.compile_native(C.trotter_circuit(n, J, h, t, 4, p)))])
table(rows, ["order p", "max |engine − Qiskit circuit|", "infidelity (r = 4)", "ZZ layers", "negative-time layers", "CZ after compilation"])
e = sv.local_expectations(sv.exact_state(psi0, n, J, h, t), n); f = ff.exact_expectations(n, J, h, t)
print("free-fermion solver vs state vector: max dev <X> =", np.abs(e['X'] - f['X']).max(), ", <ZZ> =", np.abs(e['ZZ'] - f['ZZ']).max())
print(f"Suzuki coefficients: s = {SUZUKI_S:.5f}, 1 - 4s = {SUZUKI_MID:.5f} (negative)")
""")

# =============================================================================================== 4 official solutions
md(r"""
## 4. Official Challenge Solutions

### 4.1 Beginner level — understand the simulation

**Tutorial baseline.** We first reproduce the tutorial's experiment ($N=4$, $J=h=1$, first-order formula,
$\delta=0.2$) with Qiskit's own `PauliEvolutionGate` + `LieTrotter`/`SuzukiTrotter` synthesis and
`StatevectorEstimator`, next to this project's circuit builder and the exact solution. (API names such as
`tfim_hamiltonian` follow the tutorial; the implementations are written from scratch.)
""")

code(r"""
from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.synthesis import LieTrotter, SuzukiTrotter
from qiskit.primitives import StatevectorEstimator

n, J, h, dt, nsteps = 4, 1.0, 1.0, 0.2, 30
H, Mz_op, est = C.tfim_hamiltonian(n, J, h), C.magnetization_op(n, "Z"), StatevectorEstimator()
times = dt * np.arange(nsteps + 1)

def qiskit_curve(synth):
    out = []
    for k in range(nsteps + 1):
        qc = QuantumCircuit(n)
        for _ in range(k):
            qc.append(PauliEvolutionGate(H, time=dt, synthesis=synth), range(n))
        out.append(float(est.run([(qc, Mz_op)]).result()[0].data.evs))
    return np.array(out)

mz_exact = np.array([sv.local_expectations(sv.exact_state(sv.initial_state(n), n, J, h, tt), n)["Mz"] for tt in times])
curves = {"Qiskit LieTrotter": qiskit_curve(LieTrotter(reps=1)), "Qiskit SuzukiTrotter(order=2)": qiskit_curve(SuzukiTrotter(order=2, reps=1))}
for p in (1, 2, 4):
    curves[f"this work, order {p}"] = np.array([sv.local_expectations(sv.apply_schedule(sv.initial_state(n), n, trotter_schedule(p, k * dt, k), J, h), n)["Mz"]
                                               for k in range(nsteps + 1)])
P.set_style()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.2))
a1.plot(times, mz_exact, color=P.INK, lw=2, label="exact")
for (k, v), c, m in zip(curves.items(), [P.MUTED, P.MAGENTA, P.BLUE, P.ORANGE, P.AQUA], ["x", "+", "o", "s", "^"]):
    a1.plot(times, v, ls="none", marker=m, ms=3.5, color=c, label=k)
    a2.semilogy(times[1:], np.abs(v - mz_exact)[1:] + 1e-16, marker=m, ms=3, lw=0.9, color=c, label=k)
a1.set_xlabel("time t"); a1.set_ylabel(r"$M_z(t)$"); a1.legend(fontsize=6.5); a2.set_xlabel("time t"); a2.set_ylabel(r"$|M_z^{\rm Trotter}-M_z^{\rm exact}|$")
fig.suptitle(f"Tutorial setting: N = {n}, J = h = 1, δ = {dt}", fontsize=10); fig.tight_layout(); plt.show()
table([[k, float(np.max(np.abs(v - mz_exact)))] for k, v in curves.items()], ["formula", "max error of M_z over the trajectory"])
""")

md(r"""
**Observation (a useful exact identity).** For this initial state and observable the two first-order results
(Qiskit's `LieTrotter`, which applies the $ZZ$ terms first, and this work's ordering, which applies the $X$ layer
first) and the two second-order results all coincide (table: identical maximum error). Reason: writing
$A=H_{ZZ}\delta$, $B=H_X\delta$ and $W=e^{-iB}(e^{-iA}e^{-iB})^{r-1}$, one has
$U_2=e^{-iA/2}\,W\,e^{-iA/2}$, $(e^{-iA}e^{-iB})^r=e^{-iA}W$ and $(e^{-iB}e^{-iA})^r=W e^{-iA}$. A $ZZ$ layer acting
directly on a $Z$-basis product state is only a phase, and a $ZZ$ layer directly before the measurement commutes
with every $Z$-diagonal observable, so all three circuits give $\langle z|W^\dagger O\,W|z\rangle$. Hence
**Lie–Trotter is effectively second order for $Z$-basis states and $Z$-type observables** [cf. Layden 2022], with
one two-qubit layer fewer than the symmetric formula. The identity is unit-tested
(`test_lt1_equals_st2_for_z_basis_states_and_z_observables`) and matters below: a generic operator-norm bound would
mis-rank the formulas, whereas NAT's observable-specific pilot table gets it right. It does not hold for
$\langle X_i\rangle$ (Fig. 2c).

**Correlations and information spreading.**
""")

code(r"""
d_orders = get("trotter_orders")["data"]
show(P.fig_official_correlations(d_orders), "figS1_correlation_spreading")
cor = d_orders["correlations"]
print(f"N = {cor['n']}: connected correlations <Z_c Z_j>_c spread inside a light cone (dashed: v = 2J); "
      f"half-chain entanglement entropy reaches {max(cor['entropy_bits']):.2f} bits at t = {cor['times'][-1]:g}.")
""")

md(r"""
**Step size, error scaling and higher-order formulas (Figure 2).**
""")

code(r"""
show(P.fig2_trotter_error(d_orders), "fig2_trotter_steps_vs_error")
nmax = max(r["n"] for r in d_orders["rows"] if r["n"] <= 12)
rows = [[f["order"], {"infid": "state infidelity", "Z": "RMSE <Z_i>", "X": "RMSE <X_i>"}[f["quantity"]], f["slope"],
         {"infid": 2 * f["order"], "Z": f["order"] if f["order"] != 1 else "1 (2 by the identity above)", "X": f["order"]}[f["quantity"]]]
        for f in d_orders["fits"] if f["n"] == nmax]
print(f"Fitted convergence exponents (N = {nmax}, t = 2, steps r ≥ 4):")
table(rows, ["order p", "quantity", "fitted exponent (error ∝ r^-x)", "expected"])
""")

md(r"""
**Accuracy versus depth / gate count.** Cost of the compiled circuits (native gate set {PRX, CZ}, `optimization_level=1`).
Merging commuting $ZZ$ half-layers is an exact compression: it nearly halves the CZ count of the second- and
fourth-order formulas.
""")

code(r"""
rows = [[c["order"], c["r"], c["cz_unmerged"], c["n_2q"], c["depth_2q"], c["n_1q"], c["negative_layers"]] for c in d_orders["cost"]]
table(rows, ["order p", "steps r", "CZ (naive)", "CZ (merged, compiled)", "two-qubit depth", "1q gates", "negative-time layers"])
rows = []
for target in (1e-2, 1e-4, 1e-6, 1e-8):
    row = [f"{target:g}"]
    for p in (1, 2, 4):
        ok = sorted([r for r in d_orders["rows"] if r["n"] == nmax and r["order"] == p and r["infidelity"] < target], key=lambda r: r["cz"])
        row.append(f'{ok[0]["cz"]} CZ (r = {ok[0]["r"]})' if ok else "not reached (r ≤ 64)")
    rows.append(row)
print(f"Cheapest setting on the power-of-two grid reaching a target state infidelity (N = {nmax}, t = 2, noiseless):")
table(rows, ["target infidelity", "1st order", "2nd order", "4th order"])
""")

md(r"""
*Answer to the beginner question "does the higher-order formula reach a given accuracy with fewer gates?"* —
It depends on the target (table above and Fig. 7a). For loose and moderate targets (infidelity $10^{-2}$–$10^{-4}$)
the second-order formula is as cheap as or cheaper than the fourth-order one; the extra cost per step (5 two-qubit
layers) pays off only at tight targets ($\le10^{-6}$), which the lower orders do not reach on this grid. Under
noise such tight targets are out of reach anyway, which is why low orders win on today's hardware (§7).

### 4.2 Intermediate level — recover physics the noise is trying to hide

The depth-limited regime is studied with Qiskit Aer noise models attached to the *compiled* native gates.
We implement readout-error mitigation (tensored confusion-matrix inversion), zero-noise extrapolation with
local CZ folding (linear and exponential), mirror-circuit rescaling, and symmetry verification, and use them
below. Here: the magnetization curve of an 8-qubit chain under a noise model built from **today's IQM Garnet
median calibration** (virtual model, see §9), with 20 000 shots per time point. The tutorial rule
(first order, $\delta=0.2$, no mitigation) decays towards zero; NAT + error mitigation recovers the curve.
""")

code(r"""
d_curve = get("recover_curve")["data"]
show(P.fig_recover_curve(d_curve), "figS4_recovered_magnetization_curve")
rows = [[r["t"], r["Mz_exact"], *[f'{r["Mz_mean"][m]:.3f} ± {r["Mz_std"][m]:.3f}' for m in d_curve["methods"]], r["chosen_mode"], r["cz_fixed"]]
        for r in d_curve["rows"]]
table(rows, ["t", "M_z exact", *d_curve["methods"], "NAT + EM choice (mode over seeds)", "CZ of the fixed LT1 circuit"])
lm = {m: float(np.exp(np.mean([np.log(r["loss_mean"][m]) for r in d_curve["rows"]]))) for m in d_curve["methods"]}
print("geometric-mean RMSE over the curve:", {k: round(v, 4) for k, v in lm.items()})
""")

md(r"""
### 4.3 Advanced level — simulate where classical checking gets hard

The kicked-Ising study, the large-$N$ references and the "how do we know it is right?" argument are in §8;
the hardware part is in §9. The epistemic checklist used throughout:

| check | implemented as | result |
|---|---|---|
| exact reference for small $N$ | diagonalisation / matrix-free `expm_multiply` ($N\le 20$) | agreement to $10^{-10}$ (tests) |
| independent exact solver at any $N$ | free-fermion (Majorana) rotation for $\langle X\rangle,\langle ZZ\rangle$ | matches state vector to $10^{-14}$; used up to $N=256$ |
| limiting cases with known answers | $h=0$ ($M_z=1$), $J=0$ ($\cos 2ht$), Clifford points $\theta_h\in\{0,\pi/2\}$ | §8c, tests |
| conservation laws | parity $\prod X_i$, energy (exact evolution) | tests, §7.5 |
| tensor-network convergence | Aer MPS, bond dimension $\chi$ sweep at $N=50$ vs free fermions | §8d |
| mirror circuits | $UU^\dagger$ returns the initial state; measured decay = noise | §5, §7.4 |
| consistency across step sizes and mitigation settings | ZNE-linear vs ZNE-exp vs rescaling; predicted vs realised error | §7, §8 |
""")

# =============================================================================================== 5 method
md(r"""
## 5. Proposed Method: Noise-Adaptive Trotterization (NAT)
""")

code(r"""
show(P.fig1_method(), "fig1_method_overview")
""")

md(r"""
**Inputs.** Model, time $t$, initial product state, local observables $O=\{\langle Z_i\rangle,\langle Z_iZ_{i+1}\rangle\}$,
candidate grid $\mathcal C=\{(p,r)\}$ with $p\in\{1,2,4\}$, a total shot budget $B$.

**Step 1 — classical pilot (no quantum resources).** On small chains of $N_{\rm pilot}\in\{4,5,6\}$ qubits compute
exact and Trotterized observables. For each candidate and observable class tabulate
$T=\sqrt{\langle\delta^2\rangle}$ (RMS Trotter error $\delta=O_{\rm Trotter}-O_{\rm exact}$), the RMS signal
$S=\sqrt{\langle O^2\rangle}$ and the signed correlation $X=\langle\delta\,O\rangle$. The surrogate is deliberately
**conservative**: $T$ is the *maximum* over the three pilot sizes followed by a monotone envelope in $r$ (a coarser
step is never trusted to be more accurate than a finer one), and $X$ is credited only if all pilot sizes agree on
its sign (then with the smallest magnitude). Local observables have a nearly size-independent Trotter error
(Lieb–Robinson; verified in §7.3), but a *single* pilot size can underestimate it by an order of magnitude once
the light cone exceeds the pilot ($2Jt>N_{\rm pilot}$) — the failure that motivated the envelope (§7.6). No
fitting formula is assumed, so pre-asymptotic behaviour and identities such as "LT1 = ST2 for $Z$ observables"
are captured automatically.

**Step 2 — device pilot (5 circuits).** For $k\in\{1,2,4,8,16\}$ run the *depth-matched half-time mirror
circuit* $S_2(t/2k)^k\,[S_2(t/2k)^k]^\dagger$. It has the same layer structure and rotation angles as the
Trotter circuit with $r=2k$, but its ideal output is the initial state, so the measured
$\langle Z_i\rangle,\langle Z_iZ_{i+1}\rangle$ *are* the attenuation factors $f_Z(L), f_{ZZ}(L)$ at $L=2(k+1)$
two-qubit layers. A monotone piecewise-linear interpolation of $-\log f$ in $L$ gives the attenuation model; the
intercept at $L=0$ isolates SPAM. (Mirror circuits as noise probes follow Proctor et al. 2022 and the
noise-estimation circuits of Urbanek et al. 2021; the depth-matched half-time construction for Trotter
circuits is this project's variant.) A zero-circuit alternative bounds $f$ from the reported gate errors and
the causal light cone ("NAT-cal").

**Step 3 — error predictor.** If an estimator returns $g\,O_{\rm Trotter}$ on average, the error of observable $i$
is $g\,\delta_i-(1-g)\,O_i$, so for each candidate and each mitigation setting $m$

$$\hat E^2(p,r,m)=\underbrace{g^2T^2-2g(1-g)X+(1-g)^2S^2}_{\text{systematic}}+\,\text{bias}_{\rm cal}^2+\frac{\text{var}_m}{\text{shots}} .$$

| mitigation $m$ | gain $g$ | extra calibration bias | variance (per observable) |
|---|---|---|---|
| none | $f$ | — | $(1-f^2S^2)/n_s$ |
| mirror rescaling ($\div f$) | 1 | $\sigma_f S$, $\ \sigma_f^2=\sigma_{\rm stat}^2+(\kappa D)^2$, $\kappa=0.15$ | $(1-f^2S^2)/(f^2 n_s)$ |
| ZNE linear, scales $c\in\{1,3\}$ | $\sum_c w_c f^c$ | — | $\sum_c w_c^2(1-f^{2c}S^2)/(n_s/2)$ |
| ZNE exponential | 1 (within the model) | — | delta-method propagation of the log-linear fit |

where $D=-\log f$ is the calibrated damping. The **cross term** $X$ matters: damping shrinks the signal, and a
Trotter error that overshoots the signal partly compensates it while one that undershoots adds to it. Dropping
$X$ ("quadrature" ablation) and using a single pilot size ("single pilot" ablation) are both benchmarked in
§7.2. Mitigation trades bias for variance, so the optimum with mitigation sits at *larger* $r$ than without;
the predictor quantifies exactly this.

**Step 4 — select and run.** $(p^*,r^*,m^*)=\arg\min\hat E$; run with the remaining shots.

**Budget accounting.** NAT pays for its pilots: 5 mirror circuits × 1000 shots (+ 2 readout-calibration circuits ×
1000 shots when mitigation is used) are subtracted from $B$. Fixed baselines spend all of $B$ on one circuit.

**Baselines.** Exact evolution (reference); fixed step-size rules (LT1 and ST2 with $\delta=0.2$, ST4 with
$\delta=0.5$); a *noise-oblivious* rule (cheapest setting whose pilot Trotter error is below $10^{-2}$);
ST2 + ZNE with fixed settings; two **oracles** that pick the best setting in hindsight using the exact
answer (non-practical upper bounds); and a *sign-agnostic oracle* that knows the true Trotter error and the
true noise bias of the target but may only add them in quadrature.

A complete worked example (one condition, one seed):
""")

code(r"""
prob  = Problem(n=8, t=2.0, init="up")
noise = depolarizing(5e-3, readout=(0.01, 0.02))
runner = Runner(noise, cache_dir=None)
cands = candidate_grid(steps=(1, 2, 3, 4, 6, 8, 12, 16, 24, 32), n=prob.n, max_cz=700)
rng = np.random.default_rng(0)

t0 = time.perf_counter()
pilot = pilot_trotter_table(prob, cands, n_pilot=6)                                   # step 1 (classical, sizes 4-6)
rc    = readout_calibration(runner, prob.n, 1000, rng)                                # 2 calibration circuits
pts   = [mirror_attenuation(runner, prob, 2, k, 1000, rng, rc) for k in (1, 2, 4, 8, 16)]   # step 2 (5 mirror circuits)
model = fit_attenuation(pts, "rm", {"Z": prob.n, "ZZ": prob.n - 1}, 1000)
sel   = select(cands, model, pilot, prob.n, 20000 - 7000, MITIGATIONS)               # steps 3 + 4
t_sel = time.perf_counter() - t0

print("mirror data  L (2q layers):", [p["L"] for p in pts]); print("             f_Z          :", [round(p["Z_rm"], 3) for p in pts])
print(f"selected: {sel.cand.label()} with mitigation '{sel.mitigation}', predicted RMSE {sel.predicted['total']:.4f} "
      f"(Trotter {sel.predicted['trotter']:.4f}, bias {sel.predicted['bias']:.4f}, statistical {sel.predicted['stat']:.4f})")
ref = exact_observables(prob)                                                         # scoring only
erng = np.random.default_rng(1)
rows = []
for (c, m) in sorted(sel.table, key=lambda cm: sel.table[cm]["total"])[:6]:
    rows.append([c.label(), m, c.cz_count(prob.n), sel.table[(c, m)]["total"], loss(run_setting(runner, prob, c, m, 13000, erng, model, rc), ref)])
table(rows, ["candidate", "mitigation", "CZ gates", "predicted RMSE", "realised RMSE (exact reference, scoring only)"])
fixed = Candidate(1, 10)
print(f"tutorial rule {fixed.label()} without mitigation: realised RMSE {loss(run_setting(runner, prob, fixed, 'none', 20000, erng), ref):.4f}")
print(f"selection overhead: {t_sel:.2f} s classical (incl. simulating the 7 pilot circuits here), "
      f"7 pilot circuits / 7000 shots on the device, versus {len(cands) * len(MITIGATIONS)} settings for an exhaustive search.")
""")

# =============================================================================================== 6 setup
md(r"""
## 6. Experimental Setup

* **Models.** TFIM open chain, $J=h=1$; kicked Ising with $J\tau_z=\pi/4$ ($R_{ZZ}(-\pi/2)$, the entangling angle
  of Kim et al. 2023) and $h\tau_x=0.35$ unless swept. Initial states: all-up $|0\dots0\rangle$ and Néel.
* **Circuits.** Built with Qiskit, compiled to the IQM-style native set {`r` (PRX), `cz`} with
  `transpile(optimization_level=1)`; all gate counts refer to compiled circuits.
* **Noise models (virtual unless stated).** Two-qubit depolarizing channel of strength $\varepsilon$ after every CZ
  (Aer convention $\rho\to(1-\varepsilon)\rho+\varepsilon I/4$; average gate infidelity $3\varepsilon/4$), single-qubit depolarizing
  $\varepsilon/10$ after every PRX, classical readout error $(P(1|0),P(0|1))=(0.01,0.02)$; variants with amplitude/phase
  damping ($T_1=40\,\mu$s, $T_2=20\,\mu$s) and coherent CZ over-rotation; a model from IQM Garnet calibration data (§9).
* **Simulators.** Aer density matrix (exact noisy outcome distributions, $N\le10$) with multinomial shot sampling
  in NumPy; Aer state-vector trajectories ($N\le16$); Aer MPS ($N=50$); NumPy state vector and matrix-free
  `expm_multiply` references ($N\le20$); free fermions ($N\le256$).
* **Loss.** RMSE over the local-observable vector $[\langle Z_i\rangle_{i},\langle Z_iZ_{i+1}\rangle_i]$ against the
  exact evolution; $|\Delta M_z|$ reported where relevant.
* **Statistics.** 10 seeds per condition in full mode (5 in quick mode); mean ± standard error. Selection uses
  random streams and pilot data disjoint from the evaluation streams.
* **Provenance.** Every run writes `simulation/results/<run_id>/{meta.json,data.json}` with command, time, git
  commit, seed, package versions, hardware, parameters, runtime and errors.
""")

code(r"""
cfg = load_config(MODE)
rows = []
for name in ("trotter_orders", "noise_sweep", "adaptive", "heldout", "floquet", "scaling", "attenuation", "symmetry", "hardware_model", "recover_curve"):
    m = get(name)["meta"]
    rows.append([name, m["run_id"], m["git_commit"][:10], f'{m["runtime_seconds"]:.1f}', m["status"], len(m["errors"])])
table(rows, ["experiment", "run id", "git commit", "runtime (s)", "status", "logged errors"])
print("Note: runtimes of re-runs benefit from the on-disk cache of simulated outcome distributions (simulation/results/cache, not in git).\n"
      "Cold-cache full-mode runtimes on the M2 Pro: adaptive 737 s (6 worker processes), noise_sweep 543 s, floquet 433 s, scaling 180 s.")
m = get("adaptive")["meta"]
print("versions:", m["versions"]); print("hardware:", m["hardware"])
a = cfg["adaptive"]
print(f"adaptive benchmark: budget {a['budget']} shots/method, {a['n_seeds']} seeds, pilot chain N = {a['n_pilot']}, "
      f"mirror k = {a['mirror_ks']} x {a['mirror_shots']} shots, candidate steps {a['steps']} x orders {a['orders']}")
""")

# =============================================================================================== 7 results
md(r"""
## 7. Numerical Results

### 7.1 Optimal step number versus noise strength (Figure 3)

Infinite-shot total error (RMSE over $\langle Z_i\rangle$, $\langle Z_iZ_{i+1}\rangle$ **and** $\langle X_i\rangle$, so
that the three formulas really have different orders) on the full $(p, r, \varepsilon)$ grid.
""")

code(r"""
d_sweep = get("noise_sweep")["data"]
show(P.fig3_noise_optimum(d_sweep), "fig3_noise_vs_optimal_parameters")
ts = sorted({f["t"] for f in d_sweep["fits"]}); tmid = ts[len(ts) // 2]
rows = [[f["order"], f["p2"], f["r_opt_observed"], f["r_opt_model"], f["loss_opt_observed"], f["loss_opt_model"]]
        for f in d_sweep["fits"] if f["t"] == tmid]
print(f"t = {tmid:g}: observed optimum on the grid versus the model E = A t^(p+1)/r^p + B ε r (A from noiseless data, B from the weak-damping regime)")
table(rows, ["order p", "ε", "r* observed (grid)", "r* model", "E* observed", "E* model"])
# which order wins at each noise level?
rows = []
for t_ in ts:
    for p2 in sorted({f["p2"] for f in d_sweep["fits"]}):
        best = min([f for f in d_sweep["fits"] if f["t"] == t_ and f["p2"] == p2], key=lambda f: f["loss_opt_observed"])
        rows.append([t_, p2, best["order"], best["r_opt_observed"], best["loss_opt_observed"]])
table(rows, ["t", "ε", "best order", "best r", "best total error"])
""")

md(r"""
**Reading.** (a) Noise turns the monotone Trotter curve into a U-shape whose minimum moves to *fewer* steps as
$\varepsilon$ grows. (b) The two-term model reproduces the direction and rough size of this shift, but only to within
a factor of about three in $r^*$ on this power-of-two grid (table); it is unreliable when the optimal step is
large ($\delta\gtrsim0.5$, pre-asymptotic Trotter error) and it cannot be fitted at all once damping saturates
($\varepsilon G\gtrsim1$, no linear-response regime; "nan" rows), where the noise term becomes $1-e^{-\lambda G}$. (c) Higher order is more *noise sensitive per step*
(5 two-qubit layers per fourth-order step) but needs far fewer steps: which order wins depends on $\varepsilon$ and $t$
(table). This dependence is what a selector must capture.

### 7.2 Fixed rules versus NAT versus oracle (Figure 4)
""")

code(r"""
d_ad = get("adaptive")["data"]
groups = []
for c in d_ad["conditions"]:
    if c["condition"]["group"] not in groups:
        groups.append(c["condition"]["group"])
show(P.fig4_baselines(d_ad, groups[0]), "fig4_baseline_comparison")
for g in groups:
    s = P.adaptive_summary(d_ad, g)
    print(f"Group '{g}' ({s['Oracle']['n_conditions']} conditions): geometric means over conditions")
    table([[m, v["gmean_loss"], v["gmean_ratio_to_oracle"], v["gmean_ratio_to_tutorial_rule"], v["gmean_ratio_to_best_fixed"], f'{100 * v["win_rate_vs_best_fixed"]:.0f} %']
           for m, v in s.items()],
          ["method", "error (geo. mean)", "÷ matching oracle", "÷ tutorial rule (LT1, δ=0.2)", "÷ best fixed rule per condition", "beats best fixed rule in"])
    print(f"   NAT beats the tutorial rule in {100 * s['NAT (mirror pilot)']['win_rate_vs_tutorial_rule']:.0f} % of the conditions; "
          f"NAT + EM beats fixed ST2 + ZNE in {100 * s['NAT + EM']['win_rate_vs_zne_recipe']:.0f} %.")
""")

code(r"""
# per-condition detail for the main group (mean ± s.e.m. over seeds) and the settings that were chosen
g = groups[0]
sel_methods = ["Fixed LT1 (dt=0.2)", "Noise-oblivious (converged)", "NAT (mirror pilot)", "Oracle", "Fixed ST2 + ZNE", "NAT + EM", "Oracle + EM"]
rows = []
for c in d_ad["conditions"]:
    if c["condition"]["group"] != g:
        continue
    cd = c["condition"]
    rows.append([cd["init"], cd["t"], cd["noise"]["p2"]] + [f'{c["summary"][m]["mean"]:.3f}±{c["summary"][m]["sem"]:.3f}' for m in sel_methods]
                + [c["summary"]["NAT (mirror pilot)"]["chosen_mode"], c["summary"]["Oracle"]["chosen_mode"], c["summary"]["NAT + EM"]["chosen_mode"], c["summary"]["Oracle + EM"]["chosen_mode"]])
table(rows, ["init", "t", "ε"] + sel_methods + ["NAT choice", "Oracle choice", "NAT+EM choice", "Oracle+EM choice"])
""")

md(r"""
**Reading (see the tables for the numbers of the current mode; full-mode numbers are quoted in the abstract).**

* *Without mitigation*, no single fixed rule is good everywhere: the tutorial rule is too deep at strong noise,
  the fourth-order rule too deep at strong noise and best at weak noise. NAT tracks the oracle closely on
  (geometric) average and beats the best fixed rule *of each condition* in most conditions.
* *Ablations.* The naive single-size pilot and the quadrature predictor are clearly worse than the final method,
  and the final method even beats the sign-agnostic oracle: the relative sign of Trotter error and damping is
  real, predictable structure, not luck. The zero-pilot variant NAT-cal (reported gate errors only) is between
  the fixed rules and NAT.
* *With mitigation* the adaptive choice matters more: the best depth shifts, and the best mitigation setting
  changes with depth (rescaling for shallow circuits, exponential ZNE for deep ones). NAT + EM improves on the
  fixed "ST2 + ZNE" recipe on average but **does not reach the oracle**, which benefits from residual
  cancellations that the mitigated-error model does not capture.
* *Failure cases* are listed in §7.6; an independent held-out check is in §7.7.

### 7.3 Circuit cost versus accuracy (Figure 7) and system-size scaling (Figure 6)
""")

code(r"""
show(P.fig7_cost_accuracy(d_orders, d_sweep), "fig7_cost_accuracy_tradeoff")
d_sc = get("scaling")["data"]
show(P.fig6_scaling(d_sc), "fig6_system_size_scaling")
rows = [[x["n"], x["p2"], x["fixed"], x["loss_fixed"], x.get("nat", "—"), x.get("loss_nat", float("nan")), x.get("pred_nat", float("nan")),
         x.get("oracle", "—"), x.get("loss_oracle", float("nan")), "trajectories" if x.get("trajectory") else "density matrix"] for x in d_sc["noisy"]]
table(rows, ["N", "ε", "fixed setting", "error (fixed)", "NAT choice", "error (NAT)", "NAT predicted", "oracle choice", "error (oracle)", "simulator"])
print("Classical cost of the references (seconds):")
table([[x["n"], x["method"], x["seconds"]] for x in d_sc["runtime"] if x["n"] >= 10 or "free" in x["method"]], ["N", "method", "seconds"])
""")

md(r"""
**Reading.** Trotter errors of local observables are flat in $N$ from $N\approx8$ up to $N=256$ (free-fermion
check), which justifies the small pilot chain. Noise-induced errors of *local* observables are also only weakly
size dependent, so the optimal $(p,r)$ transfers across sizes, whereas the classical cost of exact references
grows as $2^N$ (state vector) or $4^N$ (density matrix). The selection made at pilot size remains near-optimal at
the target size (table; infinite shots, no mitigation).

### 7.4 Validation of the attenuation model (pilot → target transfer)
""")

code(r"""
d_att = get("attenuation")["data"]
show(P.figS_attenuation(d_att), "figS2_attenuation_model")
rows = []
for nz in sorted({r["noise"] for r in d_att["rows"]}):
    sub = [r for r in d_att["rows"] if r["noise"] == nz and r["bias_true"] > 5e-3]
    rm = np.array([r["bias_mirror"] / r["bias_true"] for r in sub]); rb = np.array([r["bias_bound"] / r["bias_true"] for r in sub])
    rows.append([nz, len(sub), float(np.exp(np.mean(np.log(rm)))), float(rm.min()), float(rm.max()), float(np.exp(np.mean(np.log(rb))))])
table(rows, ["noise model", "# circuits", "mirror: predicted/true bias (geo. mean)", "min", "max", "light-cone bound: predicted/true (geo. mean)"])
""")

md(r"""
For incoherent noise the five mirror circuits predict the noise-induced bias of *all* candidate circuits to
within a few tens of percent (worst cases within a factor of two), with no reference solution. The zero-circuit
light-cone bound is pessimistic by a factor of about two for pure depolarizing noise, and *optimistic* when the
device has error channels that the reported depolarizing strength does not include (damping, coherent errors). **Coherent over-rotation is a blind spot**: the inverse half of a mirror
circuit undoes systematic over-rotations of the forward half, so the mirror under-reports the damage (ratio well
below 1 in the table). Pauli twirling / randomized compiling of the pilot would convert such errors into
stochastic ones; this is not implemented.

### 7.5 Symmetry verification: when it is valid, what it costs
""")

code(r"""
d_sym = get("symmetry")["data"]
show(P.figS_symmetry(d_sym), "figS3_symmetry_verification")
rows = [[r["p2"], r["t"], f'p={r["order"]}, r={r["r"]}', r["cz"], r["acceptance"], f'{r["rmse_X_raw"]:.4f} ± {r["rmse_X_raw_std"]:.4f}',
         f'{r["rmse_X_sv"]:.4f} ± {r["rmse_X_sv_std"]:.4f}', r["rmse_X_raw"] / r["rmse_X_sv"]] for r in d_sym["rows"]]
table(rows, ["ε", "t", "setting", "CZ", "acceptance", "RMSE ⟨X⟩ raw", "RMSE ⟨X⟩ post-selected", "improvement ×"])
print(f"Noiseless acceptance for |0…0⟩ measured in X: {d_sym['noiseless_acceptance_up_state']:.3f}  (= 1/2: the check carries no information)")
""")

md(r"""
The parity $P=\prod_iX_i$ commutes with $H$, with every Trotter layer and with $U_F$. Post-selecting on $P=+1$ is
therefore legitimate **only** when the initial state is a parity eigenstate (e.g. $|{+}\dots{+}\rangle$) **and** all
qubits are read in the $X$ basis. It is *not* applicable to the $M_z$ experiments from $|0\dots0\rangle$ or Néel
states (acceptance exactly 1/2 without noise, verified above), which is why NAT does not use it there. Where
valid, it reduces the error by a factor between about 1.05 (deep circuits, strong noise) and 1.7 (weak
noise) at the price of discarding $1-$acceptance of the shots (table).

### 7.6 Where NAT does not help (negative results)
""")

code(r"""
rows = []
for c in d_ad["conditions"]:
    s, cd = c["summary"], c["condition"]
    fixed_best = min(s[m]["mean"] for m in s if (m.startswith("Fixed") and "ZNE" not in m) or m.startswith("Noise-obl"))
    if s["NAT (mirror pilot)"]["mean"] > 1.05 * fixed_best or s["NAT + EM"]["mean"] > 1.05 * s["Fixed ST2 + ZNE"]["mean"]:
        rows.append([cd["group"], cd["n"], cd["init"], cd["t"], json.dumps({k: v for k, v in cd["noise"].items() if k != "readout"}),
                     s["NAT (mirror pilot)"]["mean"], fixed_best, s["Oracle"]["mean"], s["NAT + EM"]["mean"], s["Fixed ST2 + ZNE"]["mean"], s["Oracle + EM"]["mean"]])
print(f"{len(rows)} of {len(d_ad['conditions'])} conditions where NAT is > 5 % worse than the best fixed rule, or NAT + EM is > 5 % worse than fixed ST2 + ZNE:")
table(rows, ["group", "N", "init", "t", "noise", "NAT", "best fixed", "Oracle", "NAT + EM", "ST2 + ZNE", "Oracle + EM"])
""")

md(r"""
Typical causes, all reproducible from the table: (i) weak noise and short times, where every reasonable setting
is within statistical error and NAT's 5 000 pilot shots are simply a tax; (ii) non-multiplicative noise
(amplitude damping pulls $\langle Z\rangle$ towards $+1$ rather than 0, so mirror rescaling, which assumes decay
towards zero, is mis-specified and its predicted error is too optimistic); (iii) coherent over-rotation, invisible
to mirror circuits (§7.4); (iv) late times where $M_z\approx0$ and "fortunate" cancellations make some fixed
setting look good; (v) **mitigation can hurt**: at $t=3$, $\varepsilon=10^{-3}$ the unmitigated NAT choice has a smaller
error than NAT + EM (and than the fixed ZNE recipe), because without mitigation the Trotter overshoot and the
damping nearly cancel, and removing the damping exposes the Trotter error. The predictor models this for the
unmitigated estimator but ranks the mitigated settings too optimistically there.

**A failure found during development (kept on record).** The first complete benchmark used a single 6-qubit pilot
and a quadrature predictor. At $t=4$ it selected first order with $r=6$: on 6 qubits that circuit looks accurate
(pilot RMS error ≈ 0.04) but on the 8-qubit target its Trotter error is ≈ 0.29, because the light cone has
left the pilot and finite-size effects cancel accidentally. The conservative multi-size envelope and the signed
cross term were introduced in response and the whole benchmark was re-run; the naive variant is kept as the
"single pilot" ablation:
""")

code(r"""
rows = []
for c in d_ad["conditions"]:
    cd, s = c["condition"], c["summary"]
    if cd["group"] == groups[0] and cd["t"] == max(x["condition"]["t"] for x in d_ad["conditions"] if x["condition"]["group"] == groups[0]) and cd["init"] == "up":
        rows.append([cd["t"], cd["noise"]["p2"], s["NAT, single pilot (ablation)"]["mean"], s["NAT, single pilot (ablation)"]["chosen_mode"],
                     s["NAT, quadrature (ablation)"]["mean"], s["NAT (mirror pilot)"]["mean"], s["NAT (mirror pilot)"]["chosen_mode"], s["Oracle"]["mean"]])
table(rows, ["t", "ε", "single pilot (ablation)", "its choice", "quadrature (ablation)", "NAT (final)", "its choice", "Oracle"])
""")

md(r"""
### 7.7 Held-out check

Because the predictor was revised after looking at the main benchmark, the main benchmark is no longer a clean
test of the final method. The following conditions (different couplings $h/J\in\{0.5,1.5\}$, times not used
before) were run **once, after the method was frozen**, and are reported as they came out.
""")

code(r"""
d_ho = get("heldout")["data"]
s = P.adaptive_summary(d_ho)
print(f"Held-out group: {s['Oracle']['n_conditions']} conditions")
table([[m, v["gmean_loss"], v["gmean_ratio_to_oracle"], v["gmean_ratio_to_tutorial_rule"], v["gmean_ratio_to_best_fixed"], f'{100 * v["win_rate_vs_best_fixed"]:.0f} %']
       for m, v in s.items()],
      ["method", "error (geo. mean)", "÷ matching oracle", "÷ tutorial rule (LT1, δ=0.2)", "÷ best fixed rule per condition", "beats best fixed rule in"])
rows = [[c["condition"].get("h"), c["condition"]["init"], c["condition"]["t"], c["condition"]["noise"]["p2"], c["summary"]["Fixed LT1 (dt=0.2)"]["mean"],
         c["summary"]["NAT (mirror pilot)"]["mean"], c["summary"]["NAT (mirror pilot)"]["chosen_mode"], c["summary"]["Oracle"]["mean"],
         c["summary"]["Fixed ST2 + ZNE"]["mean"], c["summary"]["NAT + EM"]["mean"], c["summary"]["NAT + EM"]["chosen_mode"], c["summary"]["Oracle + EM"]["mean"]]
        for c in d_ho["conditions"]]
table(rows, ["h", "init", "t", "ε", "tutorial rule", "NAT", "NAT choice", "Oracle", "ST2 + ZNE", "NAT + EM", "NAT + EM choice", "Oracle + EM"])
""")

# =============================================================================================== 8 floquet
md(r"""
## 8. Floquet Dynamics (kicked Ising)

$U_F=e^{-iH_{ZZ}\tau_z}e^{-iH_X\tau_x}$ with $J\tau_z=\pi/4$: each period is one layer of $R_{ZZ}(-\pi/2)$ and one layer of
$R_X(-\theta_h)$, $\theta_h=2h\tau_x$. There is **no Trotter error**; the adaptive question becomes *which mitigation
setting to trust at which depth*. The predictor of §5 (with $\epsilon_T=0$) chooses, period by period, between
readout mitigation only, mirror rescaling, linear ZNE and exponential ZNE, using Floquet mirror circuits
$U_F^k(U_F^k)^\dagger$.
""")

code(r"""
d_fl = get("floquet")["data"]
show(P.fig5_floquet(d_fl), "fig5_floquet_dynamics")
nz = d_fl["noisy"]; ks = [k for k in (1, 2, 5, 10, 15, 20, 25, 30) if k < len(nz["periods"])]
rows = [[k, k * nz["cz_per_period"], nz["Mz_exact"][k]] + [f'{nz["Mz_mean"][m][k]:.3f} ± {nz["Mz_std"][m][k]:.3f}' for m in ("raw", "zne_exp", "rescale", "adaptive")]
        + [max(set(col := [p[k] for p in nz["adaptive_picks"]]), key=col.count)] for k in ks]
table(rows, ["period n", "CZ gates", "M_z exact", "raw", "ZNE (exp)", "mirror rescaling", "adaptive", "adaptive pick"])
lm = {m: float(np.exp(np.mean(np.log(np.array(nz["loss_mean"][m])[1:])))) for m in nz["loss_mean"]}
print("geometric-mean RMSE over periods 1..n_max:", {k: round(v, 4) for k, v in lm.items()})
""")

code(r"""
big = d_fl["large"]; svd = big["statevector"]
print(f"(d) State vector N = {svd['n']} vs free fermions: max |ΔM_x| = {svd['max_dev_Mx_vs_free_fermion']:.1e}, "
      f"max |ΔC_zz| = {svd['max_dev_Czz_vs_free_fermion']:.1e}  ({svd['seconds']:.1f} s); half-chain entropy after "
      f"{len(svd['entropy_bits']) - 1} periods: {svd['entropy_bits'][-1]:.2f} bits (max {max(svd['entropy_bits']):.2f}).")
if big["mps"]["rows"]:
    print(f"MPS convergence at N = {big['mps']['n']} (periods {big['mps']['rows'][0]['periods']}):")
    table([[r["chi"], r["max_dev_Mx_vs_free_fermion"], r["max_dev_Czz_vs_free_fermion"], r["max_dev_Mz_vs_largest_chi"], r["seconds"]] for r in big["mps"]["rows"]],
          ["bond dimension χ", "max |M_x − exact (free fermions)|", "max |C_zz − exact|", "max |M_z − M_z(largest χ)|", "seconds"])
else:
    print("MPS convergence study is part of the full mode (N = 50).")
sw = d_fl["theta_sweep"]["rows"]
print("(c) Clifford points: θ_h = 0 →", f"exact M_z = {sw[0]['Mz_exact']:.3f}, noiseless circuit {sw[0]['Mz_noiseless_circuit']:.3f}, raw {sw[0]['Mz_raw']:.3f}, mitigated {sw[0]['Mz_zne']:.3f};",
      "θ_h = π/2 →", f"exact {sw[-1]['Mz_exact']:.3f}, raw {sw[-1]['Mz_raw']:.3f}, mitigated {sw[-1]['Mz_zne']:.3f}")
""")

md(r"""
**How do we know the large-$N$ numbers are right?** (i) At $N=20$ the state vector and the free-fermion solver
agree to machine precision for $\langle X\rangle,\langle ZZ\rangle$. (ii) At $N=50$ no state vector exists; the MPS
results are accepted only where they are converged in $\chi$ *and* agree with the exact free-fermion values of
the observables that the latter can provide; the table shows which $\chi$ is sufficient for the 12 periods studied. $M_z$
(a Jordan–Wigner string, not available from two-point Majorana correlators) inherits its credibility from the
same converged MPS. (iii) At the Clifford points $\theta_h=0$ and $\pi/2$ the answer is known analytically
($M_z=1$ and $0$), a check that works at any size on real hardware. (iv) On a device, mirror circuits and the
agreement between independent mitigation methods (rescaling vs ZNE) provide reference-free consistency tests.

**Limits.** This 1D kicked chain without longitudinal field is free-fermionic, i.e. classically easy for these
observables; that is exactly what makes it a good *verification* workload, not a quantum-advantage one. With a
longitudinal field (supported by the code via `hz`) or in 2D (Kim et al. 2023; Tindall et al. 2024) the free-fermion
check disappears and only (ii)–(iv) remain. The exponential-ZNE and rescaling estimators lose accuracy once the
attenuation drops below a few percent (deep circuits in Fig. 5b), where the variance explodes.
""")

# =============================================================================================== 9 hardware
md(r"""
## 9. Hardware Validation — status: **not performed on real hardware**

* IQM Resonance account: accessible; devices listed on 2026-11-29: IQM Garnet (20 qubits, available),
  IQM Emerald (54), IQM Sirius (16). **Credit balance 0.00, no credit transactions in November 2026**;
  the hackathon's complimentary credits were not present on the account. Pay-as-you-go pricing on Garnet is
  0.50 credits per QPU second. **No job was submitted and no credits were spent.** Figure 8 (hardware results)
  is therefore intentionally absent.
* What *was* done instead, and is clearly virtual:
  1. a uniform noise model from the **device-wide median calibration of IQM Garnet read from the Resonance
     dashboard on 2026-11-29** (CZ fidelity 99.57 %, PRX fidelity 99.96 %, assignment error 1.02 %; file
     `simulation/references/iqm_garnet_calibration_2026-11-29.json`);
  2. the per-qubit / per-coupler error profile shipped with `IQMFakeGarnet` (iqm-client), used to study
     **noise-aware qubit mapping**: all simple paths of $N$ qubits on the 20-qubit square lattice are ranked by a
     calibration score, and NAT is run on the best, median and worst chain;
  3. an end-to-end **dry run through the Qiskit backend interface** (`simulation/experiments/run_iqm.py --dry-run`):
     transpilation to Garnet's topology and native gates, job submission to `IQMFakeGarnet`, counts
     post-processing, mirror calibration, selection, mitigation. The same script with `--execute` and an
     `IQM_TOKEN` targets the live device; that path is untested.
""")

code(r"""
d_hw = get("hardware_model")["data"]
cal = d_hw["calibration"]
print("IQM Garnet calibration, measured", cal["measured"], "| source:", cal["source"])
table([[k, v["average"], v["median"]] for k, v in cal["metrics"].items()], ["metric", "average", "median"])
print("derived virtual model:", {k: v for k, v in cal["derived_virtual_noise_model"].items() if k != "note"})
s = P.adaptive_summary(d_hw["uniform"])
print(f"\n(1) Uniform Garnet-median model, {s['Oracle']['n_conditions']} conditions (N = {d_hw['uniform']['conditions'][0]['condition']['n']}):")
table([[m, v["gmean_loss"], v["gmean_ratio_to_oracle"], v["gmean_ratio_to_tutorial_rule"]] for m, v in s.items()],
      ["method", "error (geo. mean)", "÷ matching oracle", "÷ tutorial rule"])
ch = d_hw["chains"]
print(f"(2) Qubit mapping on the IQMFakeGarnet error profile: {ch['n_chains']} candidate chains" + (f"  [skipped: {ch['skipped']}]" if ch.get("skipped") else ""))
rows = []
for c in ch["conditions"]:
    pk = ch["picks"][c["condition"]["group"]]
    rows.append([c["condition"]["group"], "-".join(pk["chain"]), pk["mean_p2"], c["condition"]["t"], c["summary"]["Fixed LT1 (dt=0.2)"]["mean"],
                 c["summary"]["NAT (mirror pilot)"]["mean"], c["summary"]["NAT + EM"]["mean"], c["summary"]["NAT + EM"]["chosen_mode"], c["summary"]["Oracle + EM"]["mean"]])
table(rows, ["mapping", "physical qubits", "mean CZ depolarizing", "t", "tutorial rule (raw)", "NAT", "NAT + EM", "NAT + EM choice", "Oracle + EM"])
""")

code(r"""
# (3) Dry run through the backend interface (IQMFakeGarnet = local noisy simulation; NOT a hardware run)
try:
    from iqm.qiskit_iqm import IQMFakeGarnet
    backend = IQMFakeGarnet()
    prof = HW.fake_garnet_profile(); ranked = HW.rank_chains(prof, 6)
    prob = Problem(n=6, t=1.0); ref = exact_observables(prob)
    cands6 = candidate_grid(steps=(1, 2, 3, 4, 6, 8, 12, 16), n=6, max_cz=400); pilot6 = pilot_trotter_table(prob, cands6, n_pilot=4)
    rows = []
    for name, (score, chain) in (("best chain", ranked[0]), ("worst chain", ranked[-1])):
        br = HW.BackendRunner(backend, [int(q[2:]) - 1 for q in chain]); rng = np.random.default_rng(0)
        rc = readout_calibration(br, 6, 1000, rng)
        pts = [mirror_attenuation(br, prob, 2, k, 1000, rng, rc) for k in (1, 2, 4, 8)]
        model = fit_attenuation(pts, "rm", {"Z": 6, "ZZ": 5}, 1000)
        sel = select(cands6, model, pilot6, 6, 14000, MITIGATIONS)
        est = run_setting(br, prob, sel.cand, sel.mitigation, 14000, rng, model, rc)
        raw = run_setting(br, prob, Candidate(1, 5), "none", 20000, rng)
        job = [j for j in br.log if j["task"][0] == "trotter"][0]
        rows.append([name, "-".join(chain), f"{sel.cand.label()} {sel.mitigation}", job["n_2q"], job["depth"], sum(j["shots"] for j in br.log), len(br.log),
                     sel.predicted["total"], loss(est, ref), loss(raw, ref)])
    table(rows, ["mapping", "physical qubits", "NAT + EM choice", "CZ (transpiled)", "depth (transpiled)", "total shots", "jobs", "predicted RMSE", "RMSE NAT + EM", "RMSE tutorial rule (raw)"])
except ImportError:
    print("iqm-client is not installed (pip install -e '.[iqm]'); dry run skipped.")
""")

# =============================================================================================== 10-13
md(r"""
## 10. Discussion and Limitations

**What is new here, and what is not.** The existence of an optimal Trotter step number under noise, its scaling,
and the comparison of orders for the TFIM under gate noise are prior work (Knee & Munro 2015; Endo et al. 2019;
Clinton et al. 2021; Avtandilyan & Pogosov 2025; Xu et al. 2025). Mirror / noise-estimation circuits and ZNE are
also established (Proctor et al. 2022; Urbanek et al. 2021; Temme et al. 2017; Li & Benjamin 2017). The
contribution of this project is the *combination into a reference-free selector and its honest benchmark*:
(1) depth-matched half-time mirror circuits as a five-circuit calibration of the attenuation of every candidate;
(2) an observable-specific, conservative multi-size pilot surrogate (including the sign correlation between
Trotter error and signal) instead of a worst-case bound; (3) a joint choice of $(p, r)$ **and** mitigation
setting from an analytic bias–variance predictor; (4) an evaluation protocol with
equal shot budgets, charged pilot costs, disjoint selection/scoring data and an explicit oracle.
We did not find this exact combination in the literature we checked, but the search was limited to one day.

**Limitations.**

* *No hardware data.* All noise is modelled; real devices have crosstalk, leakage, drift, non-Markovian and
  coherent errors that the models here capture only crudely. The dry run tests the software path, not the physics.
* *Noise-model dependence of mitigation.* Mirror rescaling assumes multiplicative decay towards zero; it is
  biased under amplitude damping and blind to coherent over-rotation (§7.4, §7.6). Twirling would help.
* *Small noisy systems.* Noisy benchmarks are limited to $N\le10$ (density matrix) and $N\le16$ (trajectories,
  one fixed setting). Statements about larger noisy systems rely on the measured weak size dependence of local
  observables, not on direct simulation.
* *Integrable test bed.* The 1D TFIM / kicked Ising chain is free-fermionic; operator spreading and hence noise
  attenuation may differ in chaotic or 2D models.
* *Method development on the benchmark.* The pilot envelope and the signed predictor were introduced after a
  first full benchmark exposed a failure (§7.6). Only the held-out group (§7.7), the $N=10$ group and the
  calibration-based models were not used to motivate design changes.
* *Predictor calibration.* The transfer uncertainty $\kappa=0.15$ is a single global constant chosen from the
  validation in §7.4, not learned per device. The predicted error is a ranking tool, not a certified error bar.
* *Oracle gap.* With mitigation, NAT is often well above the oracle; part of that gap is unreachable in principle
  (accidental cancellations), part is real head-room for better noise models.
* *Grid.* Candidates are restricted to $p\in\{1,2,4\}$ and a fixed step grid; compilation (optimization level) and
  mapping are explored only in §9, not jointly optimised.

## 11. Conclusion

Choosing the Trotter order, the step number and the mitigation setting from two cheap pilots — a 6-qubit
classical chain and five mirror circuits — reproduces most of the benefit of an exhaustive, reference-based
search for local observables of the TFIM, and removes the main failure mode of fixed small-step rules on noisy
devices: circuits that are far too deep. For Floquet (kicked-Ising) dynamics, where the circuit is exact, the
same predictor selects the mitigation setting as a function of depth. Free-fermion solutions, Clifford points,
MPS convergence and mirror circuits together provide the reference-free evidence the Advanced challenge asks
for. The remaining step — running the prepared pipeline on IQM hardware — needs credits that were not
available during the hackathon.

**Next steps.** Run `run_iqm.py --execute` on IQM Garnet/Emerald; add Pauli twirling to the pilots; replace the
global $\kappa$ by a per-device learned model; extend to non-integrable (longitudinal-field, 2D) models with
tensor-network references; optimise layout, compilation and dynamical decoupling jointly with $(p, r)$.

## 12. References

Verified bibliographic data (DOI / arXiv) are listed in `simulation/references/README.md`.

1. H. F. Trotter, Proc. Amer. Math. Soc. **10**, 545 (1959). M. Suzuki, Phys. Lett. A **146**, 319 (1990); J. Math. Phys. **32**, 400 (1991).
2. S. Lloyd, Science **273**, 1073 (1996).
3. A. M. Childs, Y. Su, M. C. Tran, N. Wiebe, S. Zhu, Phys. Rev. X **11**, 011020 (2021).
4. D. Layden, Phys. Rev. Lett. **128**, 210501 (2022).
5. M. Heyl, P. Hauke, P. Zoller, Sci. Adv. **5**, eaau8342 (2019).
6. A. Smith, M. S. Kim, F. Pollmann, J. Knolle, npj Quantum Inf. **5**, 106 (2019).
7. Y. Kim *et al.*, Nature **618**, 500 (2023). J. Tindall, M. Fishman, E. M. Stoudenmire, D. Sels, PRX Quantum **5**, 010308 (2024).
8. G. C. Knee, W. J. Munro, Phys. Rev. A **91**, 052327 (2015). S. Endo, Q. Zhao, Y. Li, S. Benjamin, X. Yuan, Phys. Rev. A **99**, 012334 (2019).
9. L. Clinton, J. Bausch, T. Cubitt, Nat. Commun. **12**, 4989 (2021). A. Avtandilyan, W. V. Pogosov, Quantum Inf. Process. **24**, 8 (2025). J. Xu, C. Zhao, J. Fan, Q. Zhao, arXiv:2504.10247 (2025).
10. H. Zhao, M. Bukov, M. Heyl, R. Moessner, PRX Quantum **4**, 030319 (2023).
11. K. Temme, S. Bravyi, J. M. Gambetta, Phys. Rev. Lett. **119**, 180509 (2017). Y. Li, S. C. Benjamin, Phys. Rev. X **7**, 021050 (2017). T. Giurgica-Tiron *et al.*, IEEE QCE (2020).
12. M. Urbanek *et al.*, Phys. Rev. Lett. **127**, 270502 (2021). S. A Rahman *et al.*, Phys. Rev. D **106**, 074502 (2022). T. Proctor *et al.*, Nat. Phys. **18**, 75 (2022).
13. X. Bonet-Monroig *et al.*, Phys. Rev. A **98**, 062339 (2018). S. McArdle, X. Yuan, S. Benjamin, Phys. Rev. Lett. **122**, 180501 (2019). Z. Cai *et al.*, Rev. Mod. Phys. **95**, 045005 (2023).
14. B. Bertini, P. Kos, T. Prosen, Phys. Rev. Lett. **121**, 264101 (2018); **123**, 210601 (2019).
15. E. Lieb, T. Schultz, D. Mattis, Ann. Phys. **16**, 407 (1961). P. Pfeuty, Ann. Phys. **57**, 79 (1970). G. Vidal, Phys. Rev. Lett. **91**, 147902 (2003).
16. A. Javadi-Abhari *et al.*, arXiv:2405.08810 (2024) (Qiskit). IQM, arXiv:2408.12433 (2024) (IQM Garnet).
17. B. Tirado, *Simulating Quantum Dynamics: The Transverse-Field Ising Model*, tutorial notebook, BasQ Qiskit Fall Fest (2026) — the official challenge statement (text CC BY 4.0, code Apache-2.0).

## 13. AI Assistance Disclosure

This project was developed with substantial AI assistance, disclosed as required by the hackathon rules.

* **Tool:** Claude (Anthropic), used as an autonomous coding/research agent through Claude Code during the
  hackathon window (2026-11-29).
* **What the AI did:** proposed the detailed design of the NAT algorithm starting from the participant's research
  brief (theme, models, baselines, metrics, evaluation rules); wrote the Python package, tests, experiment scripts,
  figures, this notebook and the README; ran the simulations; searched and verified the references; read the
  official challenge material, the IQM Resonance dashboard (calibration values, credit balance) and the submission form.
* **What the participant did:** defined the research question, scope, hypotheses, required baselines, validation
  criteria and reporting rules in a written brief; owns the accounts and the submission; is responsible for
  reviewing the mathematics, code and results before relying on them.
* **Not done by anyone:** no real-hardware execution.

A reviewer's checklist for the participant (equations to re-derive, tests to read, numbers to spot-check) is in
`README.md` → *Review guide*.
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "adaptive_trotter.ipynb")
nbf.write(nb, out)
print("wrote", out)
