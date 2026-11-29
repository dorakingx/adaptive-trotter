"""Hardware-aware pieces: calibration-based chain noise, qubit-chain selection, IQM job helpers.

Nothing in this module talks to a real device unless :func:`get_iqm_backend` is called with a token.
``ChainNoise`` built from the error profile shipped with ``IQMFakeGarnet`` (iqm-client) is a
*calibration snapshot based virtual model*, not a hardware run.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from qiskit_aer.noise import NoiseModel, depolarizing_error, thermal_relaxation_error


# ----------------------------------------------------------------------------- heterogeneous chain noise
@dataclass(frozen=True)
class ChainNoise:
    """Per-qubit / per-bond noise of a linear chain (logical qubit i <-> physical qubit ``physical[i]``)."""
    p2_bonds: Tuple[float, ...]                    # depolarizing parameter of CZ on bond (i, i+1)
    p1_qubits: Tuple[float, ...]
    readout_qubits: Tuple[Tuple[float, float], ...]
    t1: Optional[Tuple[float, ...]] = None         # ns
    t2: Optional[Tuple[float, ...]] = None
    t_1q: float = 20.0
    t_2q: float = 40.0
    physical: Tuple[str, ...] = ()
    label: str = ""

    # -- interface shared with NoiseSpec (used by Runner / adaptive)
    @property
    def p2(self) -> float:
        return float(np.mean(self.p2_bonds))

    @property
    def p1_eff(self) -> float:
        return float(np.mean(self.p1_qubits))

    @property
    def readout(self):
        return self.readout_qubits

    @property
    def has_readout(self) -> bool:
        return True

    def key(self) -> str:
        return repr((self.p2_bonds, self.p1_qubits, self.readout_qubits, self.t1, self.t2, self.t_1q, self.t_2q))

    def describe(self) -> str:
        return self.label or f"chain noise on {'-'.join(self.physical)} (mean p2={self.p2:.4f})"

    def build(self) -> NoiseModel:
        n = len(self.p1_qubits)
        nm = NoiseModel(basis_gates=["r", "cz"])
        therm1 = therm2 = [None] * n
        if self.t1 is not None:
            therm1 = [thermal_relaxation_error(a, min(b, 2 * a), self.t_1q) for a, b in zip(self.t1, self.t2)]
            therm2 = [thermal_relaxation_error(a, min(b, 2 * a), self.t_2q) for a, b in zip(self.t1, self.t2)]
        for q in range(n):
            err = depolarizing_error(self.p1_qubits[q], 1)
            if therm1[q] is not None:
                err = err.compose(therm1[q])
            nm.add_quantum_error(err, ["r"], [q])
        for q in range(n - 1):
            err = depolarizing_error(self.p2_bonds[q], 2)
            if therm2[q] is not None:
                err = err.compose(therm2[q].tensor(therm2[q + 1]))
            nm.add_quantum_error(err, ["cz"], [q, q + 1])
            nm.add_quantum_error(err, ["cz"], [q + 1, q])
        return nm


# ----------------------------------------------------------------------------- calibration snapshot
def fake_garnet_profile() -> Dict:
    """Error profile shipped with iqm-client's IQMFakeGarnet (requires the optional `iqm` extra)."""
    from iqm.qiskit_iqm import IQMFakeGarnet

    ep = IQMFakeGarnet().error_profile
    cz = {tuple(sorted(k, key=lambda s: int(s[2:]))): v for k, v in ep.two_qubit_gate_depolarizing_error_parameters["cz"].items()}
    return {
        "name": "IQMFakeGarnet error profile (iqm-client)",
        "qubits": sorted(ep.t1s, key=lambda s: int(s[2:])),
        "cz": cz,
        "prx": dict(ep.single_qubit_gate_depolarizing_error_parameters["prx"]),
        "readout": {q: (v["0"], v["1"]) for q, v in ep.readout_errors.items()},
        "t1": dict(ep.t1s), "t2": dict(ep.t2s),
        "t_1q": float(ep.single_qubit_gate_durations["prx"]), "t_2q": float(ep.two_qubit_gate_durations["cz"]),
    }


def chain_score(profile: Dict, chain: Sequence[str]) -> float:
    """log-fidelity proxy of one Trotter layer + readout on a chain (higher is better)."""
    s = 0.0
    for a, b in zip(chain[:-1], chain[1:]):
        key = tuple(sorted((a, b), key=lambda q: int(q[2:])))
        s += 2 * np.log1p(-profile["cz"][key])               # 2 CZ per RZZ
    for q in chain:
        s += 3 * np.log1p(-profile["prx"][q]) + np.log1p(-sum(profile["readout"][q]) / 2)
    return float(s)


def enumerate_chains(profile: Dict, n: int) -> List[Tuple[str, ...]]:
    """All simple paths with n qubits in the coupling graph (each undirected path once)."""
    adj: Dict[str, List[str]] = {q: [] for q in profile["qubits"]}
    for a, b in profile["cz"]:
        adj[a].append(b)
        adj[b].append(a)
    out = []

    def dfs(path):
        if len(path) == n:
            if int(path[0][2:]) < int(path[-1][2:]):
                out.append(tuple(path))
            return
        for nb in adj[path[-1]]:
            if nb not in path:
                dfs(path + [nb])

    for q in profile["qubits"]:
        dfs([q])
    return out


def rank_chains(profile: Dict, n: int) -> List[Tuple[float, Tuple[str, ...]]]:
    return sorted(((chain_score(profile, c), c) for c in enumerate_chains(profile, n)), reverse=True)


def chain_noise(profile: Dict, chain: Sequence[str], thermal: bool = True, label: str = "") -> ChainNoise:
    bonds = tuple(profile["cz"][tuple(sorted((a, b), key=lambda q: int(q[2:])))] for a, b in zip(chain[:-1], chain[1:]))
    return ChainNoise(
        p2_bonds=bonds, p1_qubits=tuple(profile["prx"][q] for q in chain),
        readout_qubits=tuple(tuple(profile["readout"][q]) for q in chain),
        t1=tuple(profile["t1"][q] for q in chain) if thermal else None,
        t2=tuple(profile["t2"][q] for q in chain) if thermal else None,
        t_1q=profile["t_1q"], t_2q=profile["t_2q"], physical=tuple(chain),
        label=label or f"{profile['name']}: chain {'-'.join(chain)}",
    )


# ----------------------------------------------------------------------------- real device access (optional)
def get_iqm_backend(quantum_computer: str = "garnet", url: str = "https://resonance.iqm.tech"):
    """Return a live IQM Resonance backend.  Needs the API token in the IQM_TOKEN environment variable.

    NOTE: this code path could not be exercised during the hackathon (no credits on the account);
    it follows the iqm-client 37 API (`IQMProvider(url, quantum_computer=...)`).
    """
    if not os.environ.get("IQM_TOKEN"):
        raise RuntimeError("IQM_TOKEN is not set; refusing to contact the device.")
    from iqm.qiskit_iqm import IQMProvider

    return IQMProvider(url, quantum_computer=quantum_computer).get_backend()


# ----------------------------------------------------------------------------- backend runner (device or fake device)
class BackendRunner:
    """Drop-in replacement of ``execute.Runner.measure`` that executes on a Qiskit backend with shots.

    Works with a live IQM backend or with ``IQMFakeGarnet()`` (noisy local simulation with the SDK's
    calibration snapshot).  Logical qubit i of the chain is placed on physical qubit ``layout[i]``.
    Every call is one job; job ids, gate counts and depths are appended to ``self.log``.
    """

    def __init__(self, backend, layout: Sequence[int], optimization_level: int = 1, seed: int = 0):
        self.backend = backend
        self.layout = list(layout)
        self.optimization_level = optimization_level
        self.seed = seed
        self.log: List[Dict] = []
        self.noise = None
        self._cache: Dict[str, object] = {}

    def compiled(self, task, scale: int = 1):
        from qiskit import transpile

        from . import circuits as C
        from .execute import Runner

        key = repr(task)
        if key not in self._cache:
            qc = Runner(None).logical_circuit(task)
            self._cache[key] = transpile(qc, backend=self.backend, initial_layout=self.layout,
                                         optimization_level=self.optimization_level, seed_transpiler=self.seed)
        return C.fold_two_qubit_gates(self._cache[key], scale)

    def measure(self, task, shots: Optional[int] = None, rng=None, scale: int = 1, basis: str = "Z") -> np.ndarray:
        from qiskit import ClassicalRegister

        from . import circuits as C

        if basis != "Z":
            raise NotImplementedError("BackendRunner measures in the Z basis only")
        n = task[1]
        tq = self.compiled(task, scale)
        cost = C.circuit_cost(tq)
        meas = tq.copy()
        creg = ClassicalRegister(n, "m")
        meas.add_register(creg)
        meas.barrier(self.layout)
        for i, q in enumerate(self.layout):
            meas.measure(q, creg[i])
        job = self.backend.run(meas, shots=int(shots))
        counts = job.result().get_counts()
        p = np.zeros(2**n)
        for k, v in counts.items():
            p[int(k.replace(" ", ""), 2)] += v
        self.log.append({"task": list(map(str, task)), "scale": scale, "shots": int(shots), **cost,
                         "job_id": str(getattr(job, "job_id", lambda: "local")())})
        return p / p.sum()
