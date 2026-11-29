"""Noise specifications -> Qiskit Aer noise models.

All noise models built here are *virtual* (assumed) models unless the parameters were taken
from a device calibration; the label says which.

Conventions
-----------
* ``p2``: depolarizing parameter of every native two-qubit gate (CZ), Aer convention
  E(rho) = (1 - p) rho + p I/4.  A Pauli expectation value supported on the gate is damped by
  (1 - p) per gate; the average gate infidelity is 3p/4.
* ``p1``: same for single-qubit native gates (default ``p2 / 10``); avg. infidelity p/2.
* ``readout``: (e0, e1) = (P(read 1 | prepared 0), P(read 0 | prepared 1)), applied classically
  by :func:`adaptive_trotter.execute.apply_readout_error`.
* ``t1``, ``t2`` (microseconds) with gate durations ``t_1q``, ``t_2q``: amplitude and phase damping
  (thermal relaxation at zero temperature) after every gate.
* ``overrot``: coherent CZ over-rotation; every CZ is followed by diag(1,1,1,exp(i*pi*overrot)).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import numpy as np
from qiskit_aer.noise import (
    NoiseModel,
    coherent_unitary_error,
    depolarizing_error,
    thermal_relaxation_error,
)


@dataclass(frozen=True)
class NoiseSpec:
    p2: float = 0.0
    p1: Optional[float] = None
    readout: Tuple[float, float] = (0.0, 0.0)
    t1: Optional[float] = None
    t2: Optional[float] = None
    t_1q: float = 0.04
    t_2q: float = 0.10
    overrot: float = 0.0
    label: str = ""

    @property
    def p1_eff(self) -> float:
        return self.p2 / 10.0 if self.p1 is None else self.p1

    @property
    def is_noiseless_gates(self) -> bool:
        return self.p2 == 0.0 and self.p1_eff == 0.0 and self.t1 is None and self.overrot == 0.0

    @property
    def has_readout(self) -> bool:
        return self.readout[0] > 0 or self.readout[1] > 0

    def key(self) -> str:
        d = asdict(self)
        d.pop("label")
        return repr(sorted(d.items()))

    def describe(self) -> str:
        if self.label:
            return self.label
        parts = [f"depol p2={self.p2:g}"]
        if self.t1 is not None:
            parts.append(f"T1={self.t1:g}us,T2={self.t2:g}us")
        if self.overrot:
            parts.append(f"CZ overrot={self.overrot:g}")
        if self.has_readout:
            parts.append(f"readout={self.readout}")
        return ", ".join(parts)

    def build(self, gates_1q=("r", "rx", "rz", "h", "x", "sx"), gates_2q=("cz",)) -> Optional[NoiseModel]:
        """Aer noise model for the gate noise (readout error is handled classically)."""
        if self.is_noiseless_gates:
            return None
        nm = NoiseModel(basis_gates=list(gates_1q) + list(gates_2q))
        e1 = None
        e2 = None
        if self.p1_eff > 0:
            e1 = depolarizing_error(self.p1_eff, 1)
        if self.p2 > 0:
            e2 = depolarizing_error(self.p2, 2)
        if self.t1 is not None:
            t2 = min(self.t2 if self.t2 is not None else self.t1, 2 * self.t1)
            th1 = thermal_relaxation_error(self.t1, t2, self.t_1q)
            th2q = thermal_relaxation_error(self.t1, t2, self.t_2q)
            th2 = th2q.tensor(th2q)
            e1 = th1 if e1 is None else e1.compose(th1)
            e2 = th2 if e2 is None else e2.compose(th2)
        if self.overrot != 0.0:
            u = np.diag([1, 1, 1, np.exp(1j * np.pi * self.overrot)])
            co = coherent_unitary_error(u)
            e2 = co if e2 is None else co.compose(e2)
        if e1 is not None:
            nm.add_all_qubit_quantum_error(e1, list(gates_1q))
        if e2 is not None:
            nm.add_all_qubit_quantum_error(e2, list(gates_2q))
        return nm


def depolarizing(p2: float, readout: Tuple[float, float] = (0.0, 0.0)) -> NoiseSpec:
    return NoiseSpec(p2=p2, readout=readout)


def thermal(p2: float, t1: float = 40.0, t2: float = 20.0, readout: Tuple[float, float] = (0.0, 0.0)) -> NoiseSpec:
    """Depolarizing + amplitude/phase damping with superconducting-like time scales (microseconds)."""
    return NoiseSpec(p2=p2, t1=t1, t2=t2, readout=readout)


def coherent(p2: float, overrot: float = 0.01) -> NoiseSpec:
    return NoiseSpec(p2=p2, overrot=overrot)
