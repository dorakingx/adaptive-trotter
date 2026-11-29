# adaptive-trotter — Noise-Adaptive Trotterization for Quantum Many-Body Dynamics

Choosing the Trotter order, the number of steps and the error-mitigation setting of a digital quantum
simulation **from cheap pilots instead of from the answer**, benchmarked on the transverse-field Ising model
(TFIM) and the kicked (Floquet) Ising model with Qiskit and Qiskit Aer.

> **Status in one paragraph.** Everything here is classical simulation (density matrix, state vector,
> trajectories, MPS, free fermions). **No circuit was run on real hardware**: the IQM Resonance account
> available during the hackathon had 0 credits and no paid job was submitted. Hardware-related results use
> clearly labelled *virtual* noise models built from IQM Garnet calibration data.

**Runnable notebook (main deliverable):** [`simulation/notebooks/adaptive_trotter.ipynb`](simulation/notebooks/adaptive_trotter.ipynb)

## Hackathon information

| | |
|---|---|
| Event | QuantumGrad Qiskit Fall Fest 2026 Hackathon (27–29 November 2026) |
| Track | **Beyond** (advanced) |
| Challenge | BasQ challenge tutorial **Trotterization**, *Advanced* level |
| Team | Adaptive Trotter (solo entry: Tomoya Hatanaka) |
| Official material | <https://github.com/quantumgrad/Qiskit-Fall-Fest-2026/tree/main/QFF26-hackathon-prompts> |
| Hacking window | all code in this repository was written on 29 November 2026 |

## Official challenge addressed

The tutorial *"Simulating Quantum Dynamics: The Transverse-Field Ising Model"* (B. Tirado, BasQ) asks for the
real-time dynamics of `H = -J Σ Z_i Z_{i+1} - h Σ X_i` with Trotterized circuits, at three levels:

| Level | Task | Status | Where |
|---|---|---|---|
| Beginner | correlations and their spreading, step-size and error scaling, accuracy vs depth, higher-order formulas | done, verified | notebook §4.1, Figs. 2, 7, S1 |
| Intermediate | depth-limited regime under noise, error mitigation, circuit compression, recover a curve the raw device gets wrong | done in simulation | notebook §4.2, §7, Figs. 3, 4, S2–S4 |
| Advanced | larger systems and kicked (Floquet) Ising, argue correctness without exact diagonalization | done in simulation | notebook §8, Figs. 5, 6 |
| Advanced | trustworthy mitigated expectation values **on real hardware** | **not done** (no credits); replaced by calibration-based virtual models and a tested dry-run pipeline | notebook §9 |

## Scientific motivation

Trotter error falls with more steps `r` and higher order `p`; hardware noise grows with every two-qubit layer.
The total error is U-shaped in `r`, and its minimum depends on the device, the evolution time and the
observable. The trade-off itself is known (Knee & Munro 2015; Endo et al. 2019; Clinton et al. 2021;
Avtandilyan & Pogosov 2025; Xu et al. 2025). The practical question is how to find the optimum *on a device,
for a system whose exact answer is unknown*, and whether the mitigation setting should be chosen together with it.

## Proposed method: Noise-Adaptive Trotterization (NAT)

![method](simulation/figures/fig1_method_overview.png)

1. **Classical pilot.** Exact vs Trotterized observables on chains of 4, 5 and 6 qubits give a conservative
   surrogate of the Trotter error of every candidate `(p, r)`: maximum over pilot sizes, monotone envelope in
   `r`, plus the signed correlation between Trotter error and signal.
2. **Device pilot.** Five *depth-matched half-time mirror circuits* `U U†` (same layers and angles as the
   target circuits, ideal output = initial state) measure the signal attenuation `f(L)` versus two-qubit depth.
   A zero-circuit variant bounds `f` from reported gate errors and the light cone.
3. **Error predictor.** For every candidate and every mitigation setting (none, mirror rescaling, linear ZNE,
   exponential ZNE) an analytic bias–variance model predicts the RMSE:
   `E² = g²T² − 2g(1−g)X + (1−g)²S² + calibration bias² + variance/shots`.
4. **Select and run** the arg-min with the remaining shots.

Selection never uses the exact solution of the target; an exhaustive search scored against the exact solution
is implemented only as an **oracle** baseline. Pilot shots are charged to NAT's shot budget.

What is and is not new: mirror/noise-estimation circuits, ZNE, readout mitigation, symmetry verification and
the Trotter-vs-noise optimum are prior work (see References). This project's contribution is the combination
into a reference-free selector (depth-matched mirror calibration + conservative signed pilot surrogate + joint
choice of formula and mitigation) and an evaluation with equal budgets, separated selection/scoring data,
ablations, a held-out group and reported failures. The literature search was limited to one day.

## Installation

Python ≥ 3.10 (developed with 3.12, Qiskit 2.1.2, Qiskit Aer 0.17.2 as pinned by `iqm-client`).

```bash
git clone https://github.com/dorakingx/adaptive-trotter.git
cd adaptive-trotter
python -m venv .venv && source .venv/bin/activate
pip install -e ".[notebook,test,iqm]"      # drop ",iqm" to skip the IQM fake-backend parts (§9 of the notebook)
```

## Usage

```bash
pytest                                                      # 43 validity tests, ~10 s
python simulation/experiments/run_experiments.py --mode quick   # all experiments on reduced grids, ~1-2 min
python simulation/experiments/run_experiments.py --mode full    # full grids, ~40 min cold (Apple M2 Pro, 12 cores)
python simulation/experiments/make_figures.py --mode full       # regenerate simulation/figures/*.pdf|png
python simulation/experiments/run_iqm.py --dry-run              # backend-interface pipeline on IQMFakeGarnet (local)
```

Notebook:

```bash
# quick mode (default): recomputes everything on reduced grids
jupyter nbconvert --to notebook --execute simulation/notebooks/adaptive_trotter.ipynb --output executed.ipynb
# full mode: loads the recorded full-grid results (the committed notebook was executed this way)
ADAPTIVE_TROTTER_MODE=full jupyter nbconvert --to notebook --execute --inplace simulation/notebooks/adaptive_trotter.ipynb
# full mode from scratch
ADAPTIVE_TROTTER_MODE=full ADAPTIVE_TROTTER_RERUN=1 jupyter nbconvert --to notebook --execute --inplace simulation/notebooks/adaptive_trotter.ipynb
```

Minimal API example:

```python
import numpy as np
from adaptive_trotter.adaptive import *
from adaptive_trotter.execute import Runner
from adaptive_trotter.noise import depolarizing

prob   = Problem(n=8, t=2.0)                                   # TFIM, J = h = 1, |0...0>
runner = Runner(depolarizing(5e-3, readout=(0.01, 0.02)))      # Aer density matrix + classical readout error
cands  = candidate_grid(steps=(1, 2, 3, 4, 6, 8, 12, 16), n=prob.n)
rng    = np.random.default_rng(0)
pilot  = pilot_trotter_table(prob, cands, n_pilot=6)                                 # classical
rc     = readout_calibration(runner, prob.n, 1000, rng)                              # 2 circuits
pts    = [mirror_attenuation(runner, prob, 2, k, 1000, rng, rc) for k in (1, 2, 4, 8, 16)]   # 5 circuits
model  = fit_attenuation(pts, "rm", {"Z": 8, "ZZ": 7}, 1000)
sel    = select(cands, model, pilot, prob.n, 13000, MITIGATIONS)
print(sel.cand, sel.mitigation, sel.predicted)
estimate = run_setting(runner, prob, sel.cand, sel.mitigation, 13000, rng, model, rc)
```

## Repository layout

```
simulation/
  src/adaptive_trotter/   schedule.py (product formulas, Floquet), circuits.py (Qiskit), statevector.py (exact
                          references), freefermion.py (Majorana solver), noise.py, execute.py (Aer + sampling),
                          mitigation.py (readout, ZNE, rescaling, symmetry verification), adaptive.py (NAT,
                          baselines, oracles), hardware.py (calibration models, chain selection, backend runner),
                          experiments.py, plotting.py, runlog.py
  notebooks/              adaptive_trotter.ipynb (submission), build_notebook.py (its generator)
  experiments/            run_experiments.py, make_figures.py, run_iqm.py
  configs/                quick.json, full.json (all experiment parameters)
  results/                <run_id>/{meta.json,data.json} of the full runs + pointers latest-*.json
  figures/                PDF + PNG
  references/             verified reference list, IQM Garnet calibration snapshot
  tests/                  pytest suite
paper/                    LaTeX manuscript (not tracked in this repository; managed as a separate project)
```

## Reproducibility

* Every run stores run id, command, start/end time, git commit, seed, package versions, hardware, parameters,
  raw data, runtime and logged errors in `simulation/results/<run_id>/`.
* Stochastic experiments use 10 seeds (full mode); tables report mean ± standard error. Sampling is seeded and
  reproducible (tested).
* Selection and scoring use disjoint random streams; the exact solution of the target enters only the scoring
  and the oracle baselines.
* The `git_commit` fields in `meta.json` are the working-tree commits at run time (`-dirty` = uncommitted changes
  present). The history was rewritten once before publication to remove files containing local paths, so hashes
  other than the first commit no longer resolve; the recorded parameters and code state are otherwise unchanged.
* Simulated outcome distributions are cached in `simulation/results/cache/` (git-ignored); delete it for a cold run.
* The notebook was executed end to end in both modes; quick mode was additionally run from a fresh clone in a
  fresh virtual environment.

## Experimental results (full mode, recorded in `simulation/results/`)

Loss = RMSE over the local observables `⟨Z_i⟩, ⟨Z_i Z_{i+1}⟩` against the exact evolution; geometric mean over
conditions; 20 000 shots per method and condition; 10 seeds. `ε` = two-qubit depolarizing strength per CZ.

| Benchmark | Tutorial rule (LT1, δ=0.2, raw) | NAT | Oracle | Fixed ST2 + ZNE | NAT + EM | Oracle + EM |
|---|---|---|---|---|---|---|
| Main: N=8, t ∈ {0.5…4}, ε ∈ {1e-4…1e-2}, readout error, 2 initial states (40 conditions) | 0.080 | **0.058** | 0.053 | 0.040 | **0.024** | 0.017 |
| Held-out couplings h/J ∈ {0.5, 1.5} (16 conditions, run once after freezing the method) | 0.091 | **0.075** | 0.066 | 0.030 | **0.022** | 0.020 |
| Size transfer: N=10 with pilots of ≤ 6 qubits (4 conditions) | 0.080 | **0.067** | 0.066 | 0.034 | **0.026** | 0.019 |
| Other noise: amplitude/phase damping, coherent CZ over-rotation, no readout error (9 conditions) | 0.073 | **0.054** | 0.051 | 0.052 | 0.055 (worse) | 0.021 |
| IQM Garnet median calibration, **virtual model** (8 conditions) | 0.101 | 0.094 | 0.094 | 0.044 | **0.032** | 0.023 |

* Ablations on the main benchmark: single-size pilot 0.074, sign-agnostic (quadrature) predictor 0.068, final
  NAT 0.058, zero-pilot NAT-cal 0.069.
* NAT beats the tutorial rule in 93 % of the main conditions; NAT + EM beats the fixed ZNE recipe in 82 %.
* Noise-free product formulas (N ≤ 20): infidelity exponents 1.98 / 4.03 / 8.11 for orders 1 / 2 / 4 (theory
  2 / 4 / 8). For Z-basis states and Z-diagonal observables first order equals second order exactly.
* Optimal order vs noise (N=8): 4th order at ε = 1e-4, 2nd at 1e-3, 1st at ≥ 5e-3.
* Floquet, N=8, ε = 5e-3: after 30 periods (420 CZ) raw `M_z` = 0.24, exact 0.68, depth-adaptive mitigation
  0.64 ± 0.02; RMSE over 30 periods: raw 0.247, best single mitigation setting 0.088, adaptive 0.076.
* Verification: free fermions vs state vector at N=20 agree to 3e-14; MPS at N=50 converges to the exact
  free-fermion values (7e-7 at bond dimension 128); Clifford points reproduce `M_z` = 1 and 0.
* Qubit mapping on the IQMFakeGarnet error profile (virtual): best vs worst 8-qubit chain changes the NAT + EM
  error from 0.026 to 0.038 (t = 1).

**Negative results.** (i) Coherent CZ over-rotation is invisible to mirror circuits; NAT + EM is then up to
4.6× worse than the fixed ZNE recipe. (ii) Under amplitude damping the multiplicative attenuation model is
mis-specified and mirror rescaling loses accuracy at late times. (iii) A single 6-qubit pilot selected a circuit
with Trotter error 0.29 at t = 4 (it looked like 0.04 on the pilot); this motivated the conservative
multi-size pilot and is kept as an ablation. (iv) Mitigation can hurt: at t = 3, ε = 1e-3 the unmitigated NAT choice (0.020) beats NAT + EM (0.030) because Trotter overshoot and damping nearly cancel. (v) With mitigation NAT remains 1.1–1.4× above the oracle (2.6× in the "other noise" group).
(vi) The two-term model `E ≈ A t^{p+1}/r^p + B ε r` predicts the optimal `r` only within a factor of about 3.

## Figures

| | |
|---|---|
| Fig. 1 method overview | `simulation/figures/fig1_method_overview.{pdf,png}` |
| Fig. 2 Trotter steps vs error | `fig2_trotter_steps_vs_error` |
| Fig. 3 noise strength vs optimal parameters | `fig3_noise_vs_optimal_parameters` |
| Fig. 4 comparison with baselines | `fig4_baseline_comparison` |
| Fig. 5 Floquet dynamics | `fig5_floquet_dynamics` |
| Fig. 6 system-size scaling | `fig6_system_size_scaling` |
| Fig. 7 circuit cost vs accuracy | `fig7_cost_accuracy_tradeoff` |
| Fig. 8 hardware validation | **not produced** (no hardware run) |
| Supplementary | `figS1_correlation_spreading`, `figS2_attenuation_model`, `figS3_symmetry_verification`, `figS4_recovered_magnetization_curve` |

![baselines](simulation/figures/fig4_baseline_comparison.png)
![floquet](simulation/figures/fig5_floquet_dynamics.png)

## Limitations

* No real-hardware data; noise models are idealised (no crosstalk, leakage, drift, non-Markovian effects).
* Noisy benchmarks are limited to N ≤ 10 (density matrix) and N ≤ 16 (trajectories, one fixed setting).
* The 1D TFIM / kicked Ising chain without longitudinal field is free-fermionic, i.e. classically easy; it is a
  verification workload, not an advantage claim.
* The method was revised after a first full benchmark exposed a failure; only the held-out group, the N=10
  group and the calibration-based models were not used to motivate design changes.
* The transfer-uncertainty constant κ = 0.15 is global, not learned per device; predicted errors are for
  ranking, not certified error bars.
* The live-device branch of `run_iqm.py` (`--execute`) has never been run.

## Future work (what I would do next)

1. Run `run_iqm.py --execute` on IQM Garnet / Emerald once credits are available and add Figure 8.
2. Pauli-twirl the pilots and targets so that coherent errors become visible to the mirror calibration.
3. Learn the attenuation-transfer model per device instead of a global κ; use the pilot's sign information in
   the mitigated predictor as well.
4. Non-integrable (longitudinal field) and 2D kicked-Ising models with tensor-network references.
5. Optimise layout, compilation level and dynamical decoupling jointly with `(p, r)`.

## Review guide (for the participant and for judges)

Things worth checking by hand, in this order:

1. `schedule.py` — the three product formulas and the Floquet operator (≈ 60 lines); compare with §3 of the notebook.
2. `tests/test_core.py` — exactness vs `scipy.linalg.expm`, unitarity, convergence orders, limits (`h=0`, `J=0`),
   conservation laws, Qiskit qubit ordering, Floquet definition, LT1 = ST2 identity, free-fermion solver.
3. `adaptive.py::predict_error` — re-derive `E² = g²T² − 2g(1−g)X + (1−g)²S²` from `error_i = g δ_i − (1−g) O_i`.
4. `adaptive.py::benchmark_condition` — confirm that the exact reference `ref` is used only in `loss(...)` and in
   the oracle block, and that pilot shots are subtracted from the budgets.
5. Spot-check numbers: `simulation/results/adaptive-full-*/data.json` → `conditions[i].summary` against notebook §7.2.

## AI assistance disclosure

AI assistance was used extensively and is disclosed here as required by the hackathon rules.

* **Tool:** Claude (Anthropic) running as an autonomous coding and research agent in Claude Code, on 29 November 2026.
* **Done by the AI:** detailed algorithm design starting from the participant's written research brief;
  all Python code, tests, experiment scripts and figures; running the simulations; the notebook and this README;
  literature search and verification of bibliographic data; reading the official challenge material, the IQM
  Resonance dashboard (calibration values, credit balance) and the submission form.
* **Done by the participant (Tomoya Hatanaka):** the research question, theme and scope; the models, baselines,
  metrics and validation criteria to be used; the rules on data separation, fairness of comparisons and honest
  reporting; ownership of the accounts and of the submission; review of the results.
* **Not done:** real-hardware execution.

## Acknowledgements

* Benjamin Tirado and Basque Quantum (BasQ) for the challenge tutorial; QuantumGrad for organising the hackathon;
  IQM for the Resonance platform and the `iqm-client` fake backends.
* Open-source software: Qiskit, Qiskit Aer, NumPy, SciPy, Matplotlib, Jupyter, iqm-client (see their licenses).

## License and attribution

* Code in this repository: **Apache License 2.0** (see `LICENSE`).
* The problem statement and the names of some helper functions (`tfim_hamiltonian`, `magnetization_op`) follow
  B. Tirado, *Simulating Quantum Dynamics: The Transverse-Field Ising Model*, tutorial notebook, BasQ Qiskit
  Fall Fest, 2026 (text CC BY 4.0, code Apache-2.0). No code was copied; the implementations are original.
* `simulation/references/iqm_garnet_calibration_2026-11-29.json` contains device-wide calibration summary
  values read from the IQM Resonance dashboard; the IQMFakeGarnet error profile is part of `iqm-client`.
* References with DOIs / arXiv identifiers: `simulation/references/README.md`.
