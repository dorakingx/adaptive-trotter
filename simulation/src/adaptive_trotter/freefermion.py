"""Free-fermion (Majorana) solver for the Ising chain without longitudinal field.

For hz = 0 both H_ZZ and H_X are quadratic in the Jordan-Wigner Majoranas

    g_{2j}   = (prod_{k<j} X_k) Z_j ,      g_{2j+1} = (prod_{k<j} X_k) Y_j ,

with  X_j = i g_{2j} g_{2j+1}  and  Z_j Z_{j+1} = i g_{2j+1} g_{2j+2}.
Every layer of a Trotter / kicked-Ising schedule is then an orthogonal rotation of the 2N
Majoranas, so the *exact* values of <X_j> and <Z_j Z_{j+1}> after an arbitrary schedule (and
after exact continuous-time evolution) cost O(N^3) for ANY chain length N.

This is a lightweight classical check that remains available when the 2^N state vector is not.
It covers parity-even two-Majorana observables only; <Z_j> (a Jordan-Wigner string) is not
provided here.  Any Z-basis product state is supported as initial state.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.linalg import expm

from .schedule import Schedule
from .statevector import initial_bits


def initial_covariance(n: int, init: str = "up") -> np.ndarray:
    """Gamma with <g_a g_b> = delta_ab + i Gamma_ab for a Z-basis product state."""
    z = 1 - 2 * initial_bits(n, init)
    G = np.zeros((2 * n, 2 * n))
    for j in range(n - 1):
        G[2 * j + 1, 2 * j + 2] = -z[j] * z[j + 1]
        G[2 * j + 2, 2 * j + 1] = +z[j] * z[j + 1]
    return G


def _pair_rotation(n: int, pairs, phi: float) -> np.ndarray:
    """Heisenberg rotation for V = prod exp(phi g_a g_b): g_a -> cos(2phi) g_a + sin(2phi) g_b."""
    R = np.eye(2 * n)
    c, s = np.cos(2 * phi), np.sin(2 * phi)
    for a, b in pairs:
        R[a, a] = c
        R[a, b] = s
        R[b, b] = c
        R[b, a] = -s
    return R


def layer_rotation(n: int, kind: str, tau: float, J: float, h: float) -> np.ndarray:
    if kind == "x":      # exp(+i h tau sum X) = prod exp(-h tau g_{2j} g_{2j+1})
        return _pair_rotation(n, [(2 * j, 2 * j + 1) for j in range(n)], -h * tau)
    if kind == "zz":     # exp(+i J tau sum ZZ) = prod exp(-J tau g_{2j+1} g_{2j+2})
        return _pair_rotation(n, [(2 * j + 1, 2 * j + 2) for j in range(n - 1)], -J * tau)
    raise ValueError(kind)


def schedule_rotation(n: int, schedule: Schedule, J: float, h: float) -> np.ndarray:
    """R with g_a(after schedule, Heisenberg picture) = sum_b R_ab g_b."""
    R = np.eye(2 * n)
    # state evolves as U = L_m ... L_1 (L_1 first); Heisenberg: R = R_{L_m} ... R_{L_1}
    for kind, tau in schedule:
        R = layer_rotation(n, kind, tau, J, h) @ R
    return R


def exact_rotation(n: int, J: float, h: float, t: float) -> np.ndarray:
    """Rotation for the exact continuous-time evolution exp(-iHt)."""
    K = np.zeros((2 * n, 2 * n))
    for j in range(n):
        K[2 * j, 2 * j + 1] += -2 * h
        K[2 * j + 1, 2 * j] -= -2 * h
    for j in range(n - 1):
        K[2 * j + 1, 2 * j + 2] += -2 * J
        K[2 * j + 2, 2 * j + 1] -= -2 * J
    return expm(t * K)


def expectations(R: np.ndarray, gamma0: np.ndarray) -> Dict[str, np.ndarray]:
    """<X_j> and <Z_j Z_{j+1}> given the Heisenberg rotation and the initial covariance."""
    n = R.shape[0] // 2
    M = -(R @ gamma0 @ R.T)   # <i g_a g_b> for a != b
    X = np.array([M[2 * j, 2 * j + 1] for j in range(n)])
    ZZ = np.array([M[2 * j + 1, 2 * j + 2] for j in range(n - 1)])
    return {"X": X, "ZZ": ZZ, "Mx": float(np.mean(X)), "Czz": float(np.mean(ZZ))}


def schedule_expectations(n: int, schedule: Schedule, J: float, h: float, init: str = "up") -> Dict[str, np.ndarray]:
    return expectations(schedule_rotation(n, schedule, J, h), initial_covariance(n, init))


def exact_expectations(n: int, J: float, h: float, t: float, init: str = "up") -> Dict[str, np.ndarray]:
    return expectations(exact_rotation(n, J, h, t), initial_covariance(n, init))


def floquet_trajectory(n: int, J: float, h: float, tau_z: float, tau_x: float, n_periods: int,
                       init: str = "up") -> Dict[str, np.ndarray]:
    """<X_j>, <Z_j Z_{j+1}> after 0..n_periods kicks (arrays with leading period axis)."""
    g0 = initial_covariance(n, init)
    RF = layer_rotation(n, "zz", tau_z, J, h) @ layer_rotation(n, "x", tau_x, J, h)
    R = np.eye(2 * n)
    X, ZZ = [], []
    for _ in range(n_periods + 1):
        e = expectations(R, g0)
        X.append(e["X"])
        ZZ.append(e["ZZ"])
        R = R @ RF
    X, ZZ = np.array(X), np.array(ZZ)
    return {"X": X, "ZZ": ZZ, "Mx": X.mean(axis=1), "Czz": ZZ.mean(axis=1)}
