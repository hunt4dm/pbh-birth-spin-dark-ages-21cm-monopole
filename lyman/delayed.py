"""Redshift escaped photons to the first H I Lyman resonance.

Use this term in place of fb in the spin-coupling source.
"""

from functools import lru_cache

import numpy as np
from darkhistory import config
from darkhistory import physics as phys
from darkhistory.spec import spectools

BAND = slice(149, 154)
# Pritchard & Furlanetto, MNRAS 367, 1057 (2006), Table 1 and eq. (13).
# Optically thick H I, n=2 through 30, indexed by n-2.
RECYCLE = np.array(
    [
        1.0,
        0.0,
        0.2609,
        0.3078,
        0.3259,
        0.3353,
        0.3410,
        0.3448,
        0.3476,
        0.3496,
        0.3512,
        0.3524,
        0.3535,
        0.3543,
        0.3550,
        0.3556,
        0.3561,
        0.3565,
        0.3569,
        0.3572,
        0.3575,
        0.3578,
        0.3580,
        0.3582,
        0.3584,
        0.3586,
        0.3587,
        0.3589,
        0.3590,
    ]
)


@lru_cache(maxsize=8)
def weights(step, tail=0.36):
    """Map one incident photon to arrival-bin weights at nonnegative lags.

    Source counts are uniform within each dlnE and dln(1+z) bin. A photon
    with ln(E/E_n)/step=k+u reaches bin k with weight 1-u or bin k+1 with
    weight u. Integrate the two weights analytically over each overlap.
    """
    if step <= 0.0 or not 0.0 <= tail <= 1.0:
        raise ValueError("Check time step and high-n recycling fraction")
    edges = spectools.get_bin_bound(config.load_data("binning")["phot"])
    ids = np.flatnonzero((edges[1:] > phys.lya_eng) & (edges[:-1] < phys.rydberg))
    np.testing.assert_array_equal(ids, np.arange(BAND.start, BAND.stop))
    edges = np.log(edges[BAND.start : BAND.stop + 1])
    lo, hi = edges[:-1], edges[1:]
    width = hi - lo
    n = np.arange(2.0, 2.0 + len(RECYCLE) + 1)
    line = np.log(phys.rydberg * (1.0 - n**-2))
    horizon = int(np.ceil((line[1] - line[0]) / step))
    kernel = np.zeros((horizon + 1, len(width)))
    for a, b, probability in zip(line[:-1], line[1:], RECYCLE, strict=False):
        if probability == 0.0:
            continue
        for k in range(int(np.ceil((b - a) / step))):
            lower = np.maximum(lo, a + k * step)
            upper = np.minimum(hi, min(b, a + (k + 1) * step))
            portion = probability * np.maximum(0.0, upper - lower) / width
            u = np.clip(((upper + lower) * 0.5 - a) / step - k, 0.0, 1.0)
            kernel[k] += portion * (1.0 - u)
            kernel[k + 1] += portion * u
    # n >= 31: unresolved by the time grid, maximum delay
    # ln(E_32/E_31) < 6.5e-5, asymptotic recycling fraction 0.36.
    kernel[0] += (
        tail
        * np.maximum(0.0, np.minimum(hi, np.log(phys.rydberg)) - np.maximum(lo, line[-1]))
        / width
    )
    kernel.setflags(write=False)
    return kernel


def delayed(rs, dt, Phot, *, tail=0.36):
    """Return Ly-alpha photons per baryon per second, shape (step, model).

    rs is a decreasing geometric sequence of 1+z. dt is the corresponding
    duration in seconds. Phot[j,m,:] contains the five full N bins 149:154
    of lowengphot at step j for model m, per baryon per step. No incoming
    photons are assumed before rs[0]. Photons still traveling at rs[-1]
    contribute only at later times and are not included.
    """
    rs, dt, p = map(np.asarray, (rs, dt, Phot))
    if (
        rs.ndim != 1
        or len(rs) < 2
        or dt.shape != rs.shape
        or np.any(dt <= 0.0)
        or p.ndim != 3
        or p.shape[0] != len(rs)
        or p.shape[-1] != 5
    ):
        raise ValueError("Expected rs[T], dt[T]>0, Phot[T,N,5]")
    d = -np.diff(np.log(rs))
    step = float(d.mean())
    if not np.allclose(d, step, rtol=1e-9, atol=1e-14):
        raise ValueError("This Lyman kernel requires constant d ln(1+z)")
    out = np.zeros(p.shape[:2], dtype=float)
    for k, w in enumerate(weights(step, tail)[: len(rs)]):
        out[k:] += np.einsum("ijk,k->ij", p[: len(rs) - k], w)
    return out / dt[:, None]
