"""Power and torque of light Kerr holes.
Use the BlackHawk Kerr coordinates x=2GME, with hbar=c=1, M,E in GeV.
Power integral F=M^2(-dM/dt) = int x S(x) dx/(8 pi G^2).
Torque integral U=a G_Page = (M/G)(-dJ/dt) = int S_m(x) dx/(4 pi G^2).
Here S and S_m respectively sum occupations and m times occupations.
Interpolating U preserves the linear spin interpolation of each flux. U(0) = 0.
"""

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.interpolate import CubicSpline

from cosmo.line import hubble

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "output/emission"
# BlackHawk 3.0 constants (src/include.h).
MGEV = 5.60958884e23
STOGEV = 1.519267407e24
G = 6.67408e-11 * (5.06773058e13 * 100) ** 3 / (MGEV * 1000) / STOGEV**2
UNIT = STOGEV / MGEV**3
BAD = 0.966402
# Photon, graviton, neutrinos, both charges of electrons and muons.
COMMON = [
    ("1", 2, 0.0),
    ("2", 2, 0.0),
    ("0.5", 6, 0.0),
    ("0.5", 4, 0.5109989461e-3),
    ("0.5", 4, 0.1056583745),
]
PION = [("0", 1, 0.1349766), ("0", 2, 0.13957018)]


def read(spin, angular):
    stem = ("g_" if angular else "") + "spin_" + spin
    from .blackhawk import installation

    p = installation() / "src/tables" / "gamma_tables" / stem
    with (p.parent / (stem + ".txt")).open() as fp:
        x = np.array(fp.readline().split()[1:], float)
        tab = np.loadtxt(fp)
    fits = np.loadtxt(p.parent / (stem + "_fits.txt"), skiprows=1)
    N = np.searchsorted(tab[:, 0], 0.99) + 1
    np.testing.assert_array_equal(tab[:, 0], fits[:, 0])
    return x, tab[:N, 0], tab[:N, 1:], fits[:N, 1:]


def build(
    filename=OUTPUT / "kernels.npz", step=0.001, sub=12, xmax=24.0, wavepath=HERE / "wave.csv"
):
    logmass = np.linspace(14.2, 18.01, int(round((18.01 - 14.2) / step)) + 1)
    mass = MGEV * 10**logmass
    wave = np.loadtxt(wavepath, delimiter=",", skiprows=1)
    funcs = {}
    for angular in (False, True):
        for spin in ("0", "0.5", "1", "2"):
            x, a, s, f = read(spin, angular)
            ii = np.flatnonzero(a == BAD).item()
            # Split at both joins of the asymptotic fits.
            mesh = np.r_[
                np.geomspace(1.0e-8, 0.01, 16 * sub + 1),
                np.linspace(x[:-1], x[1:], sub, endpoint=False).T.ravel(),
                5.0,
                np.linspace(5.0, xmax, int((xmax - 5) * sub * 16) + 1),
            ]
            thresholds = sorted(set(m for kind, _, m in COMMON + PION if kind == spin))
            for m in thresholds:
                funcs[angular, spin, m] = np.empty((len(a), len(mass)))
            for j in range(len(a)):
                q = np.interp(mesh, x, s[j])
                alpha, beta, c, d, e, h, k = f[j]
                lo = np.arange(16 * sub + 1)
                q[lo] = 10.0 ** (alpha * np.log10(mesh[lo]) + beta)
                hi = np.arange((16 + len(x) - 1) * sub + 2, len(mesh))
                z = mesh[hi]
                if spin == "0" and j == ii:
                    # Resolve both scalar tails for the a=0.966402 row.
                    q[hi] = np.exp(
                        np.interp(z, wave[:, 0], np.log(wave[:, 1 + int(angular)]), right=-np.inf)
                    )
                else:
                    q[hi] = 10.0 ** (c * z + d + e * np.cos(k * z) + h * np.sin(k * z))
                if angular and j == 0:
                    q.fill(0.0)
                if not angular:
                    q *= mesh
                if not (np.isfinite(q).all() and np.all(q >= 0)):
                    raise ValueError((spin, j))
                norm = UNIT / ((4 if angular else 8) * np.pi * G * G)
                cumulative = -cumulative_trapezoid(q[::-1], mesh[::-1], initial=0.0)[::-1] * norm
                for m in thresholds:
                    funcs[angular, spin, m][j] = np.interp(
                        2 * G * mass * m, mesh, cumulative, right=0.0
                    )
    fu = np.stack(
        [sum(n * funcs[ang, s, m] for s, n, m in COMMON + PION) for ang in (False, True)], axis=-1
    )
    assert np.all(fu[:, :, 0] > 0) and np.all(fu[1:, :, 1] > 0) and np.all(fu[0, :, 1] == 0)
    np.savez_compressed(filename, a=a, logmass=logmass, pion=fu)


@lru_cache(maxsize=1)
def _age_fn():
    # dt/d ln(1+z) = -1/H, t(1+z=1e9) is negligible at z<=1500.
    u = np.linspace(0.0, np.log(2001.0), 6001)
    sol = solve_ivp(
        lambda x, y: [-1 / hubble(np.expm1(x))],
        (np.log(1.0e9), 0.0),
        [0.0],
        t_eval=u[::-1],
        method="DOP853",
        rtol=1.0e-12,
        atol=1.0e-6,
        max_step=0.04,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return CubicSpline(u, sol.y[0, ::-1], extrapolate=False)


def age(rs):
    rs = np.asarray(rs, float)
    if np.any(rs < 1.0) or np.any(rs > 2000.0) or not np.all(np.isfinite(rs)):
        raise ValueError(rs)
    return _age_fn()(np.log(rs))


@lru_cache(maxsize=10)
def load(model, fname=HERE / "kernels.npz"):
    with np.load(fname, allow_pickle=False) as arr:
        return arr["a"], arr["logmass"], arr[model]


def lookup(model="pion", fname=HERE / "kernels.npz"):
    a, x, Y = load(model, fname)
    x0, x1 = x[0], x[-1]
    invstep = (len(x) - 1) / (x1 - x0)

    # F and U have units g^3/s after conversion from the natural-unit table.
    def query(mass, spin):
        if not (0 <= spin <= a[-1]):
            raise ValueError(f"unsupported spin {spin}")
        j = max(0, int(a.searchsorted(spin)) - 1)
        v = (spin - a[j]) / (a[j + 1] - a[j])
        lm = math.log10(mass)
        if not x0 <= lm <= x1:
            raise ValueError(f"unsupported mass {mass}")
        idx = (lm - x0) * invstep
        i = min(int(idx), len(x) - 2)
        u = idx - i
        z = (1.0 - v) * ((1.0 - u) * Y[j, i] + u * Y[j, i + 1]) + v * (
            (1.0 - u) * Y[j + 1, i] + u * Y[j + 1, i + 1]
        )
        return z[0], z[1]

    return query


@lru_cache(maxsize=2048)
def _track(logm, spin, model, fname=HERE / "kernels.npz", tol=3.0e-10):
    m0 = 10.0**logm
    rate = lookup(model, fname)
    t0 = float(age(1.0))
    norm = t0 / m0**3

    def rhs(x, y):
        r, a = y
        F, U = rate(r * m0, max(a, 0.0))
        return -F * norm / r**2, (2 * a * F - U) * norm / r**3 if a > 0.0 else 0.0

    sol = solve_ivp(
        rhs,
        (0.0, 1.0),
        [1.0, spin],
        method="DOP853",
        rtol=tol,
        atol=tol / 100,
        dense_output=True,
        max_step=0.05,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.sol


def trajectory(log10M_g, spin, rs, model="pion", fname=HERE / "kernels.npz"):
    """Return (n,2) pairs (mass in g, spin) at each 1+z in input order."""
    logm = float(log10M_g)
    t = np.atleast_1d(age(rs)) / float(age(1.0))
    ans = _track(logm, float(spin), model, fname)(t).T
    ans[:, 0] *= 10.0**logm
    if (ans < 0.0).any() or not np.all(np.isfinite(ans)):
        raise ValueError("Invalid trajectory")
    return ans


def grid():
    masses = np.r_[np.arange(15.0, 17.5, 0.125), 17.5, 17.75, 18.0]
    return np.array(
        [
            (m, a)
            for group in ((0.0, 0.9, 0.95, 0.98, 0.99), (0.1, 0.25, 0.5, 0.7, 0.75))
            for m in masses
            for a in group
        ]
    )


def main():
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Evolve the mass and spin on the survey grid.")
    parser.add_argument("--rebuild", action="store_true", help="Reintegrate the BlackHawk rates.")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.rebuild:
        build()
        with np.load(HERE / "kernels.npz") as base, np.load(OUTPUT / "kernels.npz") as result:
            for key in base.files:
                np.testing.assert_allclose(result[key], base[key], rtol=1e-9, atol=1e-80)
    rs = np.unique(
        np.r_[[1.0, 6.0, 32.0, 142.0, 301.0, 1001.0, 1460.0], np.geomspace(1.0, 1460.0, 360)]
    )
    items = grid()
    kernel = (OUTPUT if args.rebuild else HERE) / "kernels.npz"
    paths = np.stack([trajectory(m, a, rs, fname=kernel) for m, a in items])
    np.savez_compressed(
        OUTPUT / "trajectories.npz", logm_spin=items, rs=rs, age_s=age(rs), pion=paths
    )
    print("Present mass ratio and spin for Fig. 3(a):", paths[4, 0] / [1.0e15, 1.0])


if __name__ == "__main__":
    main()
