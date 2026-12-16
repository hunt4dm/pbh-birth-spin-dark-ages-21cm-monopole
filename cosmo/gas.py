"""Gas evolution and finite-depth 21 cm brightness. Use 1+z, K and eV/H/s."""

import math

import numpy as np
from darkhistory import physics as phys
from scipy.interpolate import CubicSpline

from cosmo import line

COMPTON = 16.0 * phys.thomson_xsec * phys.stefboltz / (1.5 * phys.me)
NEAR_ZERO = 1.0e-12


def _advance(r, y, x, he, q, h, y0, x0):
    """Freeze coefficients at r. Integrate T/Tgamma analytically over d ln a."""
    H = phys.hubble(r)
    g = phys.TCMB(r)
    xe = x + he + 2.0 * NEAR_ZERO
    denom = 1.0 + phys.chi + xe
    ratio = (COMPTON * g**4 / H) * xe / denom
    heat = q[..., 3] / (1.5 * g * H * denom)
    equilibrium = (ratio + heat) / (1.0 + ratio)
    y1 = y0 + (equilibrium - y0) * (-np.expm1(-(1.0 + ratio) * h))
    C = phys.peebles_C(x, r)
    recomb = phys.alpha_recomb(g * y, "HI") * (phys.nH * r**3) * x * xe
    photo = 4.0 * phys.beta_ion(g, "HI") * math.exp(-phys.lya_eng / g) * (1.0 - x)
    dx = C * (photo - recomb) + q[..., 0] / phys.rydberg + (1.0 - C) * q[..., 2] / phys.lya_eng
    if r < 100.0:
        dx = np.where(1.0 - x < 1.0e-6, 0.0, dx)
    return y1, x0 + (h / H) * dx


def step(rs, next_rs, T_K, xHII, xHeII, Q):
    """One TLA interval for N independent models, Q shape (N,5).

    Hold Q per H and the supplied helium fraction constant during the step.
    """
    if not 0.0 < next_rs < rs <= 1500.0:
        raise ValueError("Expected decreasing positive 1+z, starting below 1500")
    q = np.asarray(Q, dtype=float)
    if q.shape[-1] != 5:
        raise ValueError("Q must use the five DarkHistory deposition channels")
    interval = math.log(rs / next_rs)
    n = max(1, math.ceil(interval / 0.0015 - 1.0e-10))
    h = interval / n
    y = np.asarray(T_K, dtype=float) * phys.kB / phys.TCMB(rs)
    x = np.asarray(xHII, dtype=float)
    he = np.where(np.asarray(xHeII) == 0.0, NEAR_ZERO, xHeII)
    for i in range(n):
        r = rs * math.exp(-i * h)
        rm = rs * math.exp(-(i + 0.5) * h)
        ym, xm = _advance(r, y, x, he, q, 0.5 * h, y, x)
        y, x = _advance(rm, ym, xm, he, q, h, y, x)
    return y * phys.TCMB(next_rs) / phys.kB, x


_COEFF = tuple(
    CubicSpline(k.x, k.y, bc_type="natural", extrapolate=False) for k in (line.HH, line.EH, line.PH)
)


def spin(tr, t, coupling, tau_ts):
    """Return Ts, tau and 1-exp(-tau) for T_color=Tgas.

    The CMB weight depends on Ts through tau (Venumadhav et al. 2018, Eqs. 13–15).
    """
    xg = 1.0
    for _ in range(30):
        ts = (xg + coupling) / (xg / tr + coupling / t)
        tau = tau_ts / ts
        absorbed = -np.expm1(-tau)
        updated = np.divide(absorbed, tau, out=np.ones_like(tau), where=tau != 0.0)
        if np.all(np.abs(updated - xg) <= 1.0e-14):
            return ts, tau, absorbed
        xg = updated
    raise ValueError(
        "21 cm spin-temperature iteration failed. Check inputs and collision-table range"
    )


def signal(rs, T_K, xHII, xHeII, Qalpha):
    """T21 in K. Broadcast rs[nz] and helium[nz] over [nz,N] as needed.

    Qalpha is the yield-weighted power in Ly-alpha, eV per H per second.
    """
    r = np.asarray(rs, dtype=float)
    t = np.asarray(T_K, dtype=float)
    x = np.asarray(xHII, dtype=float)
    he = np.asarray(xHeII, dtype=float)
    q = np.asarray(Qalpha, dtype=float)
    nd = max(t.ndim, x.ndim, q.ndim, he.ndim)
    H = np.array([line.hubble(v - 1.0) for v in r.ravel()]).reshape(r.shape)
    if r.ndim == 1 and nd > 1:
        if he.shape == r.shape:
            he = he.reshape((len(r),) + (1,) * (nd - 1))
        r = r.reshape((len(r),) + (1,) * (nd - 1))
        H = H.reshape(r.shape)
    xe = x + he
    tr = line.T0 * r
    nh = line.NH0_M3 * r**3
    logt = np.log(t)
    hh, eh, ph = [np.exp(c(logt)) for c in _COEFF]
    c10 = nh * 1.0e-6 * ((1.0 - x) * hh + xe * eh + x * ph)
    xc = line.TSTAR * c10 / (line.A10 * tr)
    freq = 10.2 * 1.602176634e-19 / 6.62607015e-34
    j = line.C * 100.0 * (nh * 1.0e-6 * q / 10.2) / (4.0 * np.pi * H * freq)
    xa = (
        np.exp(-0.37 * np.sqrt(r) * t ** (-2.0 / 3.0)) / (1.0 + 0.4 / t) * j / (1.12e-10 * r / 20.0)
    )
    coupling = xc + xa
    tau_ts = (
        3.0
        * line.C**3
        * line.A10
        * line.TSTAR
        * nh
        * (1.0 - x)
        / (32.0 * np.pi * line.NU_HZ**3 * H)
    )
    ts, _, absorbed = spin(tr, t, coupling, tau_ts)
    out = (ts - tr) * absorbed / r
    if not np.all(np.isfinite(out)):
        raise ValueError("Check input thermal history and collision-table range")
    return out
