"""Qiskit circuit builders for Trotterized TFIM and kicked-Ising dynamics."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import SparsePauliOp

from .schedule import Schedule, floquet_schedule, mirror_schedule, trotter_schedule
from .statevector import initial_bits

#: IQM-style native gate set: phased-RX ("r") and CZ.
NATIVE_BASIS = ("r", "cz")


# ----------------------------------------------------------------------------- operators
def pauli_term(n: int, paulis: Dict[int, str], coeff: complex = 1.0) -> SparsePauliOp:
    """Pauli string acting with ``paulis[q]`` on qubit ``q`` (Qiskit little-endian label)."""
    label = ["I"] * n
    for q, p in paulis.items():
        label[n - 1 - q] = p
    return SparsePauliOp.from_list([("".join(label), coeff)])


def tfim_hamiltonian(n: int, J: float = 1.0, h: float = 1.0, hz: float = 0.0) -> SparsePauliOp:
    """H = -J sum Z_i Z_{i+1} - h sum X_i - hz sum Z_i on an open chain."""
    terms = [pauli_term(n, {i: "Z", i + 1: "Z"}, -J) for i in range(n - 1)]
    terms += [pauli_term(n, {i: "X"}, -h) for i in range(n)]
    if hz != 0.0:
        terms += [pauli_term(n, {i: "Z"}, -hz) for i in range(n)]
    return SparsePauliOp.sum(terms).simplify()


def magnetization_op(n: int, axis: str = "Z") -> SparsePauliOp:
    """(1/N) sum_i P_i for P in {X, Y, Z}."""
    return SparsePauliOp.sum([pauli_term(n, {i: axis}, 1.0 / n) for i in range(n)]).simplify()


# ----------------------------------------------------------------------------- circuits
def prepare_initial_state(qc: QuantumCircuit, init: str = "up") -> None:
    n = qc.num_qubits
    if init == "plus":
        qc.h(range(n))
        return
    for q, b in enumerate(initial_bits(n, init)):
        if b:
            qc.x(q)


def append_schedule(qc: QuantumCircuit, schedule: Schedule, J: float, h: float, hz: float = 0.0,
                    barriers: bool = False) -> None:
    """Append the layers of ``schedule``.

    * ``("x", tau)``  -> RX(-2 h tau) on every qubit            [= exp(+i h tau X)]
    * ``("zz", tau)`` -> RZZ(-2 J tau) on even then odd bonds   [= exp(+i J tau ZZ)]
      (+ RZ(-2 hz tau) on every qubit when a longitudinal field is present)
    """
    n = qc.num_qubits
    for kind, tau in schedule:
        if kind == "x":
            for q in range(n):
                qc.rx(-2.0 * h * tau, q)
        elif kind == "zz":
            for start in (0, 1):
                for q in range(start, n - 1, 2):
                    qc.rzz(-2.0 * J * tau, q, q + 1)
            if hz != 0.0:
                for q in range(n):
                    qc.rz(-2.0 * hz * tau, q)
        else:
            raise ValueError(kind)
        if barriers:
            qc.barrier()


def schedule_circuit(n: int, schedule: Schedule, J: float, h: float, hz: float = 0.0,
                     init: str = "up", barriers: bool = False) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    prepare_initial_state(qc, init)
    append_schedule(qc, schedule, J, h, hz, barriers=barriers)
    return qc


def trotter_circuit(n: int, J: float, h: float, t: float, r: int, order: int = 1, init: str = "up",
                    hz: float = 0.0, merge: bool = True) -> QuantumCircuit:
    """State preparation followed by ``r`` product-formula steps approximating exp(-iHt)."""
    return schedule_circuit(n, trotter_schedule(order, t, r, merge=merge), J, h, hz, init)


def kicked_ising_circuit(n: int, J: float, h: float, tau_z: float, tau_x: float, n_periods: int,
                         init: str = "up", hz: float = 0.0) -> QuantumCircuit:
    """n periods of the Floquet operator U_F = e^{-i H_ZZ tau_z} e^{-i H_X tau_x}."""
    return schedule_circuit(n, floquet_schedule(tau_z, tau_x, n_periods), J, h, hz, init)


def mirror_circuit(n: int, schedule: Schedule, J: float, h: float, hz: float = 0.0,
                   init: str = "up") -> QuantumCircuit:
    """U U^dagger with the same layer structure as ``schedule`` (ideal output = initial state)."""
    return schedule_circuit(n, mirror_schedule(schedule), J, h, hz, init)


def add_basis_rotation(qc: QuantumCircuit, basis: str = "Z") -> QuantumCircuit:
    """Rotate so that a computational-basis measurement measures all qubits in ``basis``."""
    out = qc.copy()
    if basis == "X":
        out.h(range(out.num_qubits))
    elif basis == "Y":
        out.sdg(range(out.num_qubits))
        out.h(range(out.num_qubits))
    elif basis != "Z":
        raise ValueError(basis)
    return out


# ----------------------------------------------------------------------------- compilation
def compile_native(qc: QuantumCircuit, basis_gates: Sequence[str] = NATIVE_BASIS,
                   optimization_level: int = 1, seed: int = 0,
                   coupling_map=None, initial_layout=None) -> QuantumCircuit:
    """Transpile to the native gate set (default: IQM-like {r, cz})."""
    return transpile(
        qc,
        basis_gates=list(basis_gates),
        optimization_level=optimization_level,
        seed_transpiler=seed,
        coupling_map=coupling_map,
        initial_layout=initial_layout,
    )


def two_qubit_gate_count(qc: QuantumCircuit) -> int:
    return int(qc.num_nonlocal_gates())


def two_qubit_depth(qc: QuantumCircuit) -> int:
    return int(qc.depth(filter_function=lambda inst: inst.operation.num_qubits == 2))


def circuit_cost(qc: QuantumCircuit) -> Dict[str, int]:
    """Gate counts and depths of a (compiled) circuit."""
    ops = qc.count_ops()
    n2 = two_qubit_gate_count(qc)
    n1 = int(sum(v for k, v in ops.items() if k not in ("barrier", "measure", "delay"))) - n2
    return {
        "n_2q": n2,
        "n_1q": n1,
        "depth": int(qc.depth(filter_function=lambda inst: inst.operation.name not in ("barrier", "measure", "delay"))),
        "depth_2q": two_qubit_depth(qc),
    }


def fold_two_qubit_gates(qc: QuantumCircuit, scale: int) -> QuantumCircuit:
    """Local unitary folding for ZNE: every self-inverse 2-qubit gate G -> G (G G)^k, scale = 2k+1.

    Barriers keep later transpiler passes (and Aer's fusion) from cancelling the insertions.
    Must be applied AFTER compilation to native gates; do not re-optimise the result.
    """
    if scale < 1 or scale % 2 == 0:
        raise ValueError("scale must be an odd positive integer")
    if scale == 1:
        return qc.copy()
    out = qc.copy_empty_like()
    for inst in qc.data:
        op = inst.operation
        if op.num_qubits == 2 and op.name in ("cz", "cx", "swap"):
            for k in range(scale):
                out.append(op, inst.qubits, inst.clbits)
                if k < scale - 1:
                    out.barrier(*inst.qubits)
        else:
            out.append(op, inst.qubits, inst.clbits)
    return out


def analytic_cz_count(n: int, order: int, r: int) -> int:
    """CZ count of the merged order-p formula on an open chain (2 CZ per RZZ)."""
    layers = {1: r, 2: r + 1, 4: 5 * r + 1}[order] if r > 0 else 0
    return 2 * (n - 1) * layers
