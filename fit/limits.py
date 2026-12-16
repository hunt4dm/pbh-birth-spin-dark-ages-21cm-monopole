"""Recompute the fixed-foreground limits from the original spectra."""

import csv

import numpy as np
from numpy.polynomial.chebyshev import chebder, chebinterpolate, chebroots
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from .forecast import CUT, Measurement


def threshold(x, channels):
    """Return f95/f_joint at the upper boundary of the last subthreshold interval."""
    knots = np.r_[0.0, x]
    signal = CubicSpline(knots, np.vstack((np.zeros(channels.shape[1]), channels)))

    def gap(u):
        return np.sum(signal(u) ** 2, axis=-1) - CUT

    if gap(1.0) < 0.0:
        return np.nan
    # On each interval the squared norm is a polynomial of degree at most six.
    # Reconstruct it at Chebyshev nodes. Split at stationary points before
    # bracketing the final upward crossing directly on the channel spline.
    for lo, hi in reversed(list(zip(knots[:-1], knots[1:], strict=False))):

        def from_unit(t, lo=lo, hi=hi):
            return (lo + hi) / 2.0 + (hi - lo) * t / 2.0

        coeff = chebinterpolate(lambda t: gap(from_unit(t)), 6)
        r = chebroots(chebder(coeff))
        inside = (abs(r.imag) < 1e-8) & (abs(r.real) < 1.0)
        u = np.r_[lo, np.sort(from_unit(r.real[inside])), hi]
        sub = np.flatnonzero(gap(u) < 0.0)
        if len(sub):
            i = sub[-1]
            ratio = brentq(gap, u[i], u[i + 1], xtol=1e-14)
            if abs(gap(ratio)) > 1e-8:
                raise ArithmeticError("Unresolved threshold crossing")
            return float(ratio)
    raise ArithmeticError("No subthreshold interval at zero abundance")


def limits(d, ref):
    rows = []
    for i, spectra in enumerate(d["delta_K"]):
        transmitted = (ref.evaluate(spectra) * ref.trans0) @ ref.w
        y = transmitted @ ref.W.T
        ratio = threshold(d["fraction"], y)
        fmax = d["joint"][i]
        q_end = y[-1] @ y[-1]
        rows.append(
            [
                d["logM"][i],
                d["spin"][i],
                fmax,
                q_end,
                ratio if np.isfinite(ratio) else "",
                ratio * fmax if np.isfinite(ratio) else "",
            ]
        )
    return rows


def save_limits(d, out, order):
    if not (
        np.all(np.diff(d["fraction"]) > 0.0) and d["fraction"][0] > 0.0 and d["fraction"][-1] == 1.0
    ):
        raise ValueError("Abundance knots must increase from a positive value to 1")
    np.testing.assert_allclose(d["f"], d["joint"][:, None] * d["fraction"], rtol=1e-13)
    rows = limits(d, Measurement(d, order, 10.0, 45.0, 1000.0))
    with (out / "limits.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["log10_Mi_g", "ai", "f_joint", "fixed_q_at_joint", "f95_over_joint", "f95"]
        )
        writer.writerows(rows)
    print("Fixed-foreground limits computed across the supplied mass range.", flush=True)
