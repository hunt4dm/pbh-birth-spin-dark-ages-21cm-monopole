"""Compute the intrinsic 21 cm spectra for the full mass, spin and abundance grid."""

import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cosmo.gas import line, phys, signal
from lyman.recomb import recomb

OUT = ROOT / "output"


def frequencies():
    path = OUT / "response.npz"
    if not path.exists():
        path = ROOT / "cosmo/response.npz"
    print("Frequency grid:", path.relative_to(ROOT))
    with np.load(path) as response:
        return response["nu_MHz"]


def spectra(z, nu):
    np.testing.assert_allclose(np.diff(np.log(z["rs"])), -0.003, atol=4.0e-15, rtol=0)
    use = z["rs"] < 230.0
    rs = z["rs"][use]
    t, x, he, fe, fh, ly = [z[k][use] for k in ("T", "X", "xhe", "fe", "fh", "ly")]
    f = z["F"]
    native = line.NU_HZ * 1.0e-6 / rs
    if not (native[0] < nu.min() and native[-1] > nu.max()):
        raise ValueError("Redshift range does not cover the radio band")
    line_power = fe + fh + ly * (10.2 / phys.lya_eng) + recomb(rs, t, x, he)
    v = signal(rs, t, x, he, line_power)
    raw = CubicSpline(native, v)(nu).T
    delta = (raw[1:] - raw[0]).reshape(*f.shape, -1)
    heat = z["Q"][use, 1:, 3].T.reshape(*f.shape, -1)
    return raw[0], delta, rs, heat


def combine():
    from transfer.run import inputs

    with np.load(inputs("limits.npz")) as limits:
        data = dict(limits)
    f = data["J"][:, None] * data["ratio"]
    seen = np.zeros(len(f))
    nu = frequencies()
    for block in range(4):
        with np.load(OUT / "transfer" / f"{block}.npz") as z:
            idx = z["sel"]
            for key in ("items", "ratio", "J"):
                np.testing.assert_array_equal(z[key], data[key])
            np.testing.assert_array_equal(f[idx], z["F"])
            null, d, rs, h = spectra(z, nu)
        if block == 0:
            data.update(nu_MHz=nu, null_K=null, F=f, sel=np.arange(len(f)), modes=["lines"])
            delta = np.empty((1, *f.shape, len(nu)))
            heat = np.empty((*f.shape, len(rs)))
            r = rs
        np.testing.assert_allclose(null, data["null_K"], atol=1.0e-12, rtol=0)
        np.testing.assert_array_equal(rs, r)
        seen[idx] += 1
        delta[0, idx], heat[idx] = d, h
    if not (np.all(seen == 1) and np.all(np.isfinite(delta))):
        raise ValueError("Incomplete radio grid")
    dest = OUT / "radio"
    dest.mkdir(parents=True, exist_ok=True)
    np.savez(dest / "spectra.npz", **data, delta=delta)
    np.savez(dest / "heating.npz", rs=r, heat=heat)


if __name__ == "__main__":
    combine()
