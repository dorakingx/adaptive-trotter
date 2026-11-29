"""Circuit execution on Qiskit Aer: exact noisy outcome distributions, sampling, readout error.

Design: for N <= ~11 we obtain the *exact* outcome distribution of the noisy circuit from Aer's
density-matrix simulator (``save_probabilities``).  Finite-shot data are then drawn from that
distribution with NumPy (multinomial), after applying the classical readout-error channel.  This is
statistically identical to running the circuit `shots` times, but lets us draw many independent
seeds for free and separates bias from statistical error cleanly.

For larger N, :func:`run_counts` samples trajectories (Aer statevector or MPS with noise).
"""

from __future__ import annotations

import hashlib
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

from . import circuits as C
from .noise import NoiseSpec
from .schedule import floquet_schedule, trotter_schedule


#: number of OpenMP threads Aer may use (0 = all cores); lowered inside worker pools
AER_THREADS = int(os.environ.get("ADAPTIVE_TROTTER_AER_THREADS", "0"))

#: process-wide cache of compiled (transpiled) circuits, shared by all Runner instances
_COMPILED: Dict[str, QuantumCircuit] = {}


# ----------------------------------------------------------------------------- Aer wrappers
def run_probabilities(compiled: Sequence[QuantumCircuit], noise: Optional[NoiseSpec] = None,
                      method: Optional[str] = None) -> List[np.ndarray]:
    """Exact outcome probabilities (index = little-endian bitstring integer) of compiled circuits."""
    single = isinstance(compiled, QuantumCircuit)
    circs = [compiled] if single else list(compiled)
    nm = noise.build() if noise is not None else None
    if method is None:
        method = "statevector" if nm is None else "density_matrix"
    opts = {"max_parallel_threads": AER_THREADS}
    backend = AerSimulator(method=method, noise_model=nm, **opts) if nm is not None else AerSimulator(method=method, **opts)
    jobs = []
    for qc in circs:
        q = qc.copy()
        q.save_probabilities()
        jobs.append(q)
    result = backend.run(jobs, shots=1).result()
    out = [np.asarray(result.data(i)["probabilities"], dtype=float) for i in range(len(jobs))]
    return out[0] if single else out


def run_counts(compiled: QuantumCircuit, noise: Optional[NoiseSpec], shots: int, seed: int,
               method: str = "statevector", **backend_options) -> Dict[int, int]:
    """Sampled outcomes {bitstring integer: count} via Aer trajectories (for larger N)."""
    nm = noise.build() if noise is not None else None
    backend = AerSimulator(method=method, noise_model=nm, seed_simulator=seed, **backend_options)
    q = compiled.copy()
    q.measure_all()
    counts = backend.run(q, shots=shots).result().get_counts()
    return {int(k.replace(" ", ""), 2): v for k, v in counts.items()}


def counts_to_probs(counts: Dict[int, int], n: int) -> np.ndarray:
    p = np.zeros(2**n)
    for k, v in counts.items():
        p[k] = v
    return p / p.sum()


# ----------------------------------------------------------------------------- classical readout channel
def apply_per_qubit(vec: np.ndarray, mats: Sequence[np.ndarray]) -> np.ndarray:
    """Apply a 2x2 matrix to every qubit axis of a length-2^n vector (mats[q] acts on qubit q)."""
    n = len(mats)
    t = vec.reshape((2,) * n)
    for q, m in enumerate(mats):
        ax = n - 1 - q
        t = np.moveaxis(np.tensordot(m, t, axes=([1], [ax])), 0, ax)
    return t.reshape(-1)


def confusion_matrix(e0: float, e1: float) -> np.ndarray:
    """Column-stochastic A[measured, prepared] for e0 = P(1|0), e1 = P(0|1)."""
    return np.array([[1 - e0, e1], [e0, 1 - e1]])


def apply_readout_error(probs: np.ndarray, n: int, readout) -> np.ndarray:
    """Classical readout channel.  ``readout`` is (e0, e1) for all qubits or a per-qubit sequence of pairs."""
    if isinstance(readout[0], (tuple, list)):
        return apply_per_qubit(probs, [confusion_matrix(*r) for r in readout])
    if readout[0] == 0 and readout[1] == 0:
        return probs
    return apply_per_qubit(probs, [confusion_matrix(*readout)] * n)


def sample(probs: np.ndarray, shots: Optional[int], rng: Optional[np.random.Generator]) -> np.ndarray:
    """Empirical distribution from `shots` samples (``shots=None`` -> exact distribution)."""
    if shots is None:
        return probs
    p = np.clip(probs, 0, None)
    return rng.multinomial(shots, p / p.sum()) / shots


# ----------------------------------------------------------------------------- task runner with cache
class Runner:
    """Builds, compiles and runs named tasks under a noise spec, with an on-disk cache.

    A *task* is a tuple:
      ("trotter", n, J, h, hz, t, order, r, init)
      ("mirror",  n, J, h, hz, t, order, k, init)      S_p(t/2k)^k and its inverse (depth-matched, r = 2k)
      ("floquet", n, J, h, hz, tau_z, tau_x, n_periods, init)
      ("fmirror", n, J, h, hz, tau_z, tau_x, n_periods, init)
      ("cal0", n) / ("cal1", n)                        readout calibration states
    ``probs(task, scale, basis)`` returns the exact outcome distribution of the *gate-noisy*
    circuit (no readout error, no shot noise); ``measure`` adds readout error and sampling.
    """

    def __init__(self, noise: NoiseSpec, cache_dir: Optional[str] = None, optimization_level: int = 1,
                 method: Optional[str] = None):
        self.noise = noise
        self.cache_dir = cache_dir
        self.optimization_level = optimization_level
        self.method = method
        self._mem: Dict[str, np.ndarray] = {}
        self._cost: Dict[str, dict] = {}
        self.sim_seconds = 0.0
        self.n_simulated = 0
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    # -- circuit construction
    @staticmethod
    def schedule_of(task) -> list:
        kind = task[0]
        if kind == "trotter":
            _, n, J, h, hz, t, order, r, init = task
            return trotter_schedule(order, t, r)
        if kind == "mirror":       # half-time mirror: S_p(t/2k)^k followed by its inverse
            _, n, J, h, hz, t, order, k, init = task
            return trotter_schedule(order, t / 2.0, k)
        if kind in ("floquet", "fmirror"):
            _, n, J, h, hz, tau_z, tau_x, n_periods, init = task
            return floquet_schedule(tau_z, tau_x, n_periods)
        return []

    def logical_circuit(self, task) -> QuantumCircuit:
        kind = task[0]
        if kind in ("cal0", "cal1"):
            qc = QuantumCircuit(task[1])
            if kind == "cal1":
                qc.x(range(task[1]))
            return qc
        n, J, h, hz, init = task[1], task[2], task[3], task[4], task[-1]
        sched = self.schedule_of(task)
        if kind in ("mirror", "fmirror"):
            return C.mirror_circuit(n, sched, J, h, hz, init)
        return C.schedule_circuit(n, sched, J, h, hz, init)

    def compiled(self, task, scale: int = 1, basis: str = "Z") -> QuantumCircuit:
        key = repr((task, basis, self.optimization_level))
        if key not in _COMPILED:
            qc = C.add_basis_rotation(self.logical_circuit(task), basis)
            if len(_COMPILED) > 400:
                _COMPILED.clear()
            _COMPILED[key] = C.compile_native(qc, optimization_level=self.optimization_level)
        return C.fold_two_qubit_gates(_COMPILED[key], scale)

    def cost(self, task, scale: int = 1) -> dict:
        key = repr((task, scale, self.optimization_level))
        if key not in self._cost:
            self._cost[key] = C.circuit_cost(self.compiled(task, scale))
        return self._cost[key]

    # -- execution
    def _key(self, task, scale, basis) -> str:
        raw = repr((task, scale, basis, self.noise.key(), self.optimization_level, self.method))
        return hashlib.sha1(raw.encode()).hexdigest()

    def probs(self, task, scale: int = 1, basis: str = "Z") -> np.ndarray:
        key = self._key(task, scale, basis)
        if key in self._mem:
            return self._mem[key]
        path = os.path.join(self.cache_dir, key + ".npy") if self.cache_dir else None
        if path and os.path.exists(path):
            p = np.load(path)
        else:
            t0 = time.perf_counter()
            p = run_probabilities(self.compiled(task, scale, basis), self.noise, self.method)
            self.sim_seconds += time.perf_counter() - t0
            self.n_simulated += 1
            if path:
                np.save(path, p)
        self._mem[key] = p
        return p

    def measure(self, task, shots: Optional[int] = None, rng: Optional[np.random.Generator] = None,
                scale: int = 1, basis: str = "Z") -> np.ndarray:
        """Empirical outcome distribution including readout error and shot noise."""
        n = task[1]
        p = apply_readout_error(self.probs(task, scale, basis), n, self.noise.readout)
        return sample(p, shots, rng)
