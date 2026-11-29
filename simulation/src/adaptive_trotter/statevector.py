"""Fast NumPy state-vector engine and exact references for the (kicked) Ising chain.

Qubit ordering follows Qiskit (little endian): basis index ``b`` has qubit ``i`` in state
``(b >> i) & 1``; ``Z_i`` has eigenvalue ``+1`` for bit 0 ("spin up").

Model (open chain):  H = -J sum_i Z_i Z_{i+1} - h sum_i X_i - hz sum_i Z_i
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, Iterable, Sequence

import numpy as np
from scipy.sparse.linalg import LinearOperator, expm_multiply

from .schedule import Schedule


# ----------------------------------------------------------------------------- basics
@lru_cache(maxsize=8)
def z_signs(n: int) -> np.ndarray:
    """Array of shape (n, 2**n) with the eigenvalue of Z_i on each basis state."""
    idx = np.arange(2**n, dtype=np.int64)
    return np.stack([1 - 2 * ((idx >> i) & 1) for i in range(n)]).astype(np.int8)


@lru_cache(maxsize=8)
def zz_diag(n: int) -> np.ndarray:
    """sum_i z_i z_{i+1} for each basis state (open chain)."""
    z = z_signs(n).astype(np.float64)
    return np.sum(z[:-1] * z[1:], axis=0)


@lru_cache(maxsize=8)
def z_diag(n: int) -> np.ndarray:
    """sum_i z_i for each basis state."""
    return np.sum(z_signs(n).astype(np.float64), axis=0)


def initial_bits(n: int, init: str = "up") -> np.ndarray:
    """Bit (0/1) of every qubit for a named computational-basis product state."""
    if init == "up":
        return np.zeros(n, dtype=int)
    if init == "neel":
        return np.arange(n) % 2
    if set(init) <= {"0", "1"} and len(init) == n:
        # bitstring given site-ordered: character k is the state of qubit k
        return np.array([int(c) for c in init], dtype=int)
    raise ValueError(f"unknown computational-basis initial state '{init}'")


def initial_state(n: int, init: str = "up") -> np.ndarray:
    """State vector for 'up' (|0..0>), 'neel' (|0101..>, qubit 0 up), 'plus' (|+..+>) or a bitstring."""
    if init == "plus":
        return np.full(2**n, 2.0 ** (-n / 2), dtype=complex)
    bits = initial_bits(n, init)
    psi = np.zeros(2**n, dtype=complex)
    psi[int(np.sum(bits << np.arange(n)))] = 1.0
    return psi


# ----------------------------------------------------------------------------- layers
def apply_x_layer(psi: np.ndarray, n: int, h: float, tau: float) -> np.ndarray:
    """exp(-i tau H_X) with H_X = -h sum X_i, i.e. exp(+i h tau X) on every qubit."""
    c, s = np.cos(h * tau), np.sin(h * tau)
    psi = psi.reshape((2,) * n)
    for ax in range(n):
        psi = c * psi + 1j * s * np.flip(psi, axis=ax)
    return psi.reshape(-1)


def apply_diag_layer(psi: np.ndarray, n: int, J: float, tau: float, hz: float = 0.0) -> np.ndarray:
    """exp(-i tau H_D) with H_D = -J sum ZZ - hz sum Z (diagonal)."""
    phase = J * tau * zz_diag(n)
    if hz != 0.0:
        phase = phase + hz * tau * z_diag(n)
    return psi * np.exp(1j * phase)


def apply_schedule(psi: np.ndarray, n: int, schedule: Schedule, J: float, h: float, hz: float = 0.0) -> np.ndarray:
    for kind, tau in schedule:
        if kind == "x":
            psi = apply_x_layer(psi, n, h, tau)
        elif kind == "zz":
            psi = apply_diag_layer(psi, n, J, tau, hz)
        else:
            raise ValueError(kind)
    return psi


# ----------------------------------------------------------------------------- exact evolution
def apply_hamiltonian(psi: np.ndarray, n: int, J: float, h: float, hz: float = 0.0) -> np.ndarray:
    """Matrix-free H|psi>."""
    diag = -J * zz_diag(n)
    if hz != 0.0:
        diag = diag - hz * z_diag(n)
    out = diag * psi
    t = psi.reshape((2,) * n)
    acc = np.zeros_like(t)
    for ax in range(n):
        acc += np.flip(t, axis=ax)
    return out - h * acc.reshape(-1)


def hamiltonian_matrix(n: int, J: float, h: float, hz: float = 0.0) -> np.ndarray:
    """Dense real-symmetric Hamiltonian (small n only)."""
    dim = 2**n
    H = np.zeros((dim, dim))
    H[np.diag_indices(dim)] = -J * zz_diag(n) - hz * z_diag(n)
    idx = np.arange(dim)
    for i in range(n):
        H[idx, idx ^ (1 << i)] += -h
    return H


@lru_cache(maxsize=16)
def _eigh_cached(n: int, J: float, h: float, hz: float):
    return np.linalg.eigh(hamiltonian_matrix(n, J, h, hz))


DENSE_MAX_QUBITS = 11


def exact_state(psi0: np.ndarray, n: int, J: float, h: float, t: float, hz: float = 0.0) -> np.ndarray:
    """exp(-i H t)|psi0>.

    n <= 11: full diagonalisation (cached).  Larger n: matrix-free Krylov/Taylor
    (`scipy.sparse.linalg.expm_multiply`) -- numerically exact to ~1e-12 but with cost O(2^n).
    """
    if t == 0.0:
        return psi0.astype(complex).copy()
    if n <= DENSE_MAX_QUBITS:
        w, v = _eigh_cached(n, float(J), float(h), float(hz))
        return v @ (np.exp(-1j * w * t) * (v.T @ psi0))
    dim = 2**n
    op = LinearOperator(
        (dim, dim),
        matvec=lambda x: -1j * t * apply_hamiltonian(x.reshape(-1), n, J, h, hz),
        rmatvec=lambda x: 1j * t * apply_hamiltonian(x.reshape(-1), n, J, h, hz),
        dtype=complex,
    )
    # trace(H) = 0 for this model
    return expm_multiply(op, psi0.astype(complex), traceA=0.0)


def exact_unitary(n: int, J: float, h: float, t: float, hz: float = 0.0) -> np.ndarray:
    w, v = _eigh_cached(n, float(J), float(h), float(hz))
    return (v * np.exp(-1j * w * t)) @ v.T


def schedule_unitary(n: int, schedule: Schedule, J: float, h: float, hz: float = 0.0) -> np.ndarray:
    """Dense unitary of a schedule (small n; used in tests)."""
    dim = 2**n
    U = np.empty((dim, dim), dtype=complex)
    for b in range(dim):
        e = np.zeros(dim, dtype=complex)
        e[b] = 1.0
        U[:, b] = apply_schedule(e, n, schedule, J, h, hz)
    return U


# ----------------------------------------------------------------------------- observables
def local_expectations(psi: np.ndarray, n: int, with_x: bool = True) -> Dict[str, np.ndarray]:
    """Local observables of a pure state.

    Returns ``Z`` (n,), ``ZZ`` nearest neighbour (n-1,), optionally ``X`` (n,), plus the
    site averages ``Mz``, ``Mx`` and ``Czz``.
    """
    prob = np.abs(psi) ** 2
    out = probs_expectations(prob, n)
    if with_x:
        t = psi.reshape((2,) * n)
        x = np.array([np.real(np.vdot(t, np.flip(t, axis=ax))) for ax in range(n)])
        # reshape axis `ax` corresponds to qubit n-1-ax
        out["X"] = x[::-1].copy()
        out["Mx"] = float(np.mean(out["X"]))
    return out


def probs_expectations(prob: np.ndarray, n: int) -> Dict[str, np.ndarray]:
    """Z-type local observables from a probability vector over computational-basis outcomes."""
    z = z_signs(n)
    Z = z @ prob
    ZZ = (z[:-1] * z[1:]) @ prob
    return {"Z": Z, "ZZ": ZZ, "Mz": float(np.mean(Z)), "Czz": float(np.mean(ZZ))}


def zz_correlation_matrix(prob: np.ndarray, n: int, connected: bool = False) -> np.ndarray:
    """<Z_i Z_j> (or the connected part) for all pairs from a probability vector."""
    z = z_signs(n).astype(np.float64)
    C = (z * prob) @ z.T
    if connected:
        Z = z @ prob
        C = C - np.outer(Z, Z)
    return C


def obs_vector(exp: Dict[str, np.ndarray], keys: Sequence[str] = ("Z", "ZZ")) -> np.ndarray:
    """Concatenate local observables into one vector (the loss is the RMSE over this vector)."""
    return np.concatenate([np.atleast_1d(exp[k]) for k in keys])


def fidelity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(np.vdot(a, b)) ** 2)


def half_chain_entropy(psi: np.ndarray, n: int, cut: int | None = None) -> float:
    """Von Neumann entanglement entropy (in bits) across a bipartition (default: middle)."""
    cut = n // 2 if cut is None else cut
    # qubits 0..cut-1 are the least significant bits -> columns
    m = psi.reshape(2 ** (n - cut), 2**cut)
    s = np.linalg.svd(m, compute_uv=False)
    p = s**2
    p = p[p > 1e-15]
    return float(-np.sum(p * np.log2(p)))


def energy(psi: np.ndarray, n: int, J: float, h: float, hz: float = 0.0) -> float:
    return float(np.real(np.vdot(psi, apply_hamiltonian(psi, n, J, h, hz))))


def rmse(a: Iterable[float], b: Iterable[float]) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.sqrt(np.mean((a - b) ** 2)))
