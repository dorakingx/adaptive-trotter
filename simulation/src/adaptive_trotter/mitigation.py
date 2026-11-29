"""Error mitigation: readout mitigation, zero-noise extrapolation, mirror rescaling, symmetry verification."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

from .execute import apply_per_qubit, confusion_matrix
from .statevector import z_signs


# ----------------------------------------------------------------------------- readout mitigation
def estimate_readout(p_cal0: np.ndarray, p_cal1: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Per-qubit (e0, e1) from the measured distributions of |0..0> and |1..1> preparations."""
    z = z_signs(n).astype(float)
    e0 = (1 - z @ p_cal0) / 2      # P(read 1 | prepared 0)
    e1 = (1 + z @ p_cal1) / 2      # P(read 0 | prepared 1)
    return e0, e1


def mitigate_readout(probs: np.ndarray, e0: np.ndarray, e1: np.ndarray) -> np.ndarray:
    """Tensored inversion of the per-qubit confusion matrices (returns a quasi-distribution).

    Exact for uncorrelated readout errors in the infinite-shot limit; it also absorbs
    state-preparation errors of the calibration circuits (SPAM), which is a known limitation.
    """
    inv = [np.linalg.inv(confusion_matrix(a, b)) for a, b in zip(e0, e1)]
    return apply_per_qubit(probs, inv)


# ----------------------------------------------------------------------------- ZNE
def zne_weights(scales: Sequence[float], method: str = "linear") -> np.ndarray:
    """Weights w with estimate = sum_j w_j y_j for linear-in-data extrapolations."""
    s = np.asarray(scales, dtype=float)
    if method == "linear":
        deg = 1
    elif method == "richardson":
        deg = len(s) - 1
    else:
        raise ValueError(method)
    V = np.vander(s, deg + 1, increasing=True)        # columns 1, s, s^2, ...
    return np.linalg.pinv(V)[0]                        # intercept row


def zne_extrapolate(scales: Sequence[float], values: np.ndarray, method: str = "exp",
                    min_signal: float = 0.02) -> np.ndarray:
    """Zero-noise estimate for each observable.

    ``values`` has shape (len(scales), n_observables).
    * "linear" / "richardson": polynomial extrapolation.
    * "exp": y(c) = A exp(-b c) fitted in log space; observables whose values change sign or are
      below ``min_signal`` in magnitude fall back to linear extrapolation.  The estimate is clipped
      to the physical range [-1, 1].
    """
    values = np.atleast_2d(np.asarray(values, dtype=float))
    s = np.asarray(scales, dtype=float)
    lin = zne_weights(s, "linear") @ values
    if method in ("linear", "richardson"):
        return zne_weights(s, method) @ values
    if method != "exp":
        raise ValueError(method)
    out = lin.copy()
    sign = np.sign(values[0])
    ok = np.all(np.sign(values) == sign, axis=0) & np.all(np.abs(values) > min_signal, axis=0)
    if np.any(ok):
        w = zne_weights(s, "linear")
        out[ok] = sign[ok] * np.exp(w @ np.log(np.abs(values[:, ok])))
    return np.clip(out, -1.0, 1.0)


# ----------------------------------------------------------------------------- mirror rescaling
def rescale(values: np.ndarray, attenuation: np.ndarray, floor: float = 0.05) -> np.ndarray:
    """Divide by the attenuation factor estimated from mirror (noise-estimation) circuits."""
    return np.clip(np.asarray(values) / np.maximum(attenuation, floor), -1.0, 1.0)


# ----------------------------------------------------------------------------- symmetry verification
def parity_postselect(probs_x: np.ndarray, n: int, parity: int = +1) -> Tuple[np.ndarray, float]:
    """Post-select X-basis outcomes on the global parity prod_i X_i = ``parity``.

    Valid ONLY if (i) the evolution commutes with P = prod X_i (TFIM / kicked Ising with hz = 0),
    (ii) the initial state is a P eigenstate (e.g. |+...+>, P = +1; NOT |0...0> or Neel), and
    (iii) all qubits are measured in the X basis so that P is read from the same shots.
    Returns the post-selected distribution and the acceptance probability.
    """
    par = np.prod(z_signs(n).astype(np.int64), axis=0)
    keep = par == parity
    acc = float(np.sum(probs_x[keep]))
    post = np.where(keep, probs_x, 0.0)
    return (post / acc if acc > 0 else post), acc


def x_expectations_from_probs(probs_x: np.ndarray, n: int) -> Dict[str, np.ndarray]:
    """<X_i> and <X_i X_{i+1}> from an X-basis outcome distribution."""
    z = z_signs(n).astype(float)
    X = z @ probs_x
    XX = (z[:-1] * z[1:]) @ probs_x
    return {"X": X, "XX": XX, "Mx": float(np.mean(X))}
