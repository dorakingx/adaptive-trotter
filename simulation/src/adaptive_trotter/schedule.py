"""Layer schedules for product formulas and Floquet drives.

A *schedule* is the single source of truth shared by the Qiskit circuit builder
(:mod:`adaptive_trotter.circuits`), the fast NumPy state-vector engine
(:mod:`adaptive_trotter.statevector`) and the free-fermion solver
(:mod:`adaptive_trotter.freefermion`).  It is a list of ``(kind, tau)`` tuples in
*application order* (first element acts first on the state):

* ``("x",  tau)`` : exp(-i * tau * H_X),   H_X  = -h  * sum_i X_i
* ``("zz", tau)`` : exp(-i * tau * H_D),   H_D  = -J  * sum_i Z_i Z_{i+1} - hz * sum_i Z_i

``tau`` may be negative (fourth-order Suzuki formula, mirror circuits).

Conventions (operator products, right-most factor acts first):

* order 1 (Lie-Trotter):   U1(t, r) = [ e^{-i H_ZZ t/r} e^{-i H_X t/r} ]^r
* order 2 (Strang/Suzuki): U2(t, r) = [ e^{-i H_ZZ t/2r} e^{-i H_X t/r} e^{-i H_ZZ t/2r} ]^r
* order 4 (Suzuki):        S4(dt)   = S2(s dt)^2 S2((1-4s) dt) S2(s dt)^2,  s = 1/(4 - 4^{1/3})
* kicked Ising (Floquet):  U_F      = e^{-i H_ZZ tau_z} e^{-i H_X tau_x}   (exact definition, no Trotter error)
"""

from __future__ import annotations

from typing import List, Tuple

Layer = Tuple[str, float]
Schedule = List[Layer]

#: Suzuki's fourth-order coefficient s = 1 / (4 - 4^(1/3)) ~ 0.41449
SUZUKI_S = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))
#: The (negative) middle coefficient 1 - 4 s ~ -0.65796
SUZUKI_MID = 1.0 - 4.0 * SUZUKI_S

SUPPORTED_ORDERS = (1, 2, 4)


def merge_schedule(schedule: Schedule, tol: float = 1e-15) -> Schedule:
    """Merge adjacent layers of the same kind (they commute) and drop zero layers.

    This is an exact identity, not an approximation: e^{-i a H_D} e^{-i b H_D} = e^{-i (a+b) H_D}.
    It is the "circuit compression" that makes second order cost r+1 (not 2r) ZZ layers.
    """
    out: Schedule = []
    for kind, tau in schedule:
        if out and out[-1][0] == kind:
            out[-1] = (kind, out[-1][1] + tau)
        else:
            out.append((kind, tau))
    return [(k, t) for k, t in out if abs(t) > tol]


def _s2(dt: float) -> Schedule:
    return [("zz", dt / 2.0), ("x", dt), ("zz", dt / 2.0)]


def step_schedule(order: int, dt: float) -> Schedule:
    """Un-merged schedule of ONE product-formula step of duration ``dt``."""
    if order == 1:
        return [("x", dt), ("zz", dt)]
    if order == 2:
        return _s2(dt)
    if order == 4:
        s, m = SUZUKI_S, SUZUKI_MID
        return _s2(s * dt) + _s2(s * dt) + _s2(m * dt) + _s2(s * dt) + _s2(s * dt)
    raise ValueError(f"order must be one of {SUPPORTED_ORDERS}, got {order}")


def trotter_schedule(order: int, t: float, r: int, merge: bool = True) -> Schedule:
    """Schedule approximating exp(-i H t) with ``r`` steps of the given order."""
    if r < 0:
        raise ValueError("r must be non-negative")
    if r == 0 or t == 0.0:
        return []
    sched = step_schedule(order, t / r) * r
    return merge_schedule(sched) if merge else sched


def floquet_schedule(tau_z: float, tau_x: float, n_periods: int) -> Schedule:
    """Kicked-Ising schedule: n periods of U_F = e^{-i H_ZZ tau_z} e^{-i H_X tau_x}."""
    return [("x", tau_x), ("zz", tau_z)] * int(n_periods)


def inverse_schedule(schedule: Schedule) -> Schedule:
    """Schedule of the inverse unitary."""
    return [(k, -t) for k, t in reversed(schedule)]


def mirror_schedule(schedule: Schedule) -> Schedule:
    """U followed by U^dagger (identity in the absence of noise).

    The two central layers are deliberately NOT merged so that the mirror circuit keeps
    exactly twice the gates of ``schedule``.
    """
    return list(schedule) + inverse_schedule(schedule)


def count_layers(schedule: Schedule) -> dict:
    """Number of ZZ and X layers and number of negative-time layers."""
    return {
        "zz_layers": sum(1 for k, _ in schedule if k == "zz"),
        "x_layers": sum(1 for k, _ in schedule if k == "x"),
        "negative_layers": sum(1 for _, t in schedule if t < 0),
        "total_abs_time_zz": sum(abs(t) for k, t in schedule if k == "zz"),
        "total_abs_time_x": sum(abs(t) for k, t in schedule if k == "x"),
    }
