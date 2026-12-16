"""Reproduce the abundance test and the fixed Schwarzschild fit from stored spectra."""

import csv
import json

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares

from .line import assess

# T_G / 10^5 K, T_eg / 10^4 K, alpha, F, beta
THETA = np.array([2.45, 5.5, 0.515, 5.0, 0.8])
LOW = np.array([1.95, 5.0, 0.4, 4.0, 0.5])
HIGH = np.array([2.95, 6.0, 0.6, 6.0, 1.0])
WIDTH_MHZ = 0.25
T0 = 2.7255
CUT = 2.71


class Measurement:
    """Channel quadrature, dense covariance and bounded foreground fits."""

    def __init__(self, d, order, lo, hi, hours):
        node, weight = leggauss(order)
        center = np.arange(lo, hi, WIDTH_MHZ) + WIDTH_MHZ / 2
        self.center = center
        self.nu = center[:, None] + WIDTH_MHZ * node / 2
        self.w = weight / 2
        self.log_ratio = np.log(self.nu / 10.0)
        self.opacity = self.nu ** (-2.1)
        self.input_nu = d["nu_MHz"]
        if self.input_nu[0] > self.nu.min() or self.input_nu[-1] < self.nu.max():
            raise ValueError("Spectra do not cover the band")
        self.null = T0 + self.evaluate(d["null_K"])
        self.g0, self.e0, self.trans0 = self.foreground(THETA)
        self.tau_factor = np.expm1(THETA[3] * self.opacity)
        var = ((self.g0 + self.e0 + 600.0) ** 2 @ self.w) / (WIDTH_MHZ * 1.0e6 * hours * 3600.0)
        self.sig = np.sqrt(var)
        response = (self.evaluate(d["J_K"].T) * self.trans0) @ self.w
        v = np.diag(var) + response.T @ d["cov"] @ response
        self.W = solve_triangular(np.linalg.cholesky(v), np.eye(len(center)), lower=True)

    def evaluate(self, x):
        return CubicSpline(self.input_nu, x, axis=-1, extrapolate=False)(self.nu)

    def foreground(self, p):
        tg, te, a, f, b = p
        tau = f * self.opacity
        trans = np.exp(-tau)
        gal = tg * 1.0e5 * np.exp((-2.0 - a) * self.log_ratio) * (-np.expm1(-tau) / tau)
        eg = te * 1.0e4 * np.exp((-2.0 - b) * self.log_ratio) * trans
        return gal, eg, trans

    def compare(self, trial, data, details=False):
        """Return fixed and fitted q(trial,data) for the excesses above the no-PBH model."""
        delta0 = self.trans0 * (trial - data)
        trial_total = self.null + trial
        fixed = self.W @ (delta0 @ self.w)

        def residual(shift):
            # Evaluate changes in the sky directly. Subtracting two absolute
            # temperatures of order 10^5 K loses precision at small abundance.
            tg, te, da, df, db = shift
            u, v, z = tg / THETA[0], te / THETA[1], df / THETA[3]
            att = np.expm1(-df * self.opacity)
            amplitude = u + (1.0 + u) * np.expm1(-da * self.log_ratio)
            gal = self.g0 * (amplitude - z - (1.0 + amplitude) * att / self.tau_factor) / (1.0 + z)
            eg = self.e0 * (v + (1.0 + v) * np.expm1(-db * self.log_ratio - df * self.opacity))
            r = gal + eg + self.trans0 * att * trial_total + delta0
            return self.W @ (r @ self.w)

        def jac(shift):
            p = THETA + shift
            g, e, trans = self.foreground(p)
            tau = p[3] * self.opacity
            slope = self.opacity * (g * (1 / np.expm1(tau) - 1 / tau) - e - trial_total * trans)
            columns = [g / p[0], e / p[1], -g * self.log_ratio, slope, -e * self.log_ratio]
            return self.W @ np.column_stack([x @ self.w for x in columns])

        result = least_squares(
            residual,
            np.zeros(5),
            jac=jac,
            bounds=(LOW - THETA, HIGH - THETA),
            x_scale="jac",
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-11,
            max_nfev=150,
        )
        if not result.success or np.any(result.active_mask):
            raise ArithmeticError("Check fit convergence and physical bounds")
        q_fixed, q_fit = float(fixed @ fixed), float(result.fun @ result.fun)
        if not np.isfinite(q_fit) or q_fit > q_fixed + 1e-9:
            raise ArithmeticError("Invalid fitted distance")
        if details:
            # Undo Cholesky whitening for signed per-channel residuals.
            return solve_triangular(self.W, result.fun, lower=True) / self.sig
        return q_fixed, q_fit


def validate(d):
    if not all(np.isfinite(a).all() for a in d.values() if a.dtype.kind == "f"):
        raise ValueError("Non-finite archive input")
    np.testing.assert_array_equal(d["cosmology"], ["ombh2", "omch2", "H0", "YHe"])
    assert np.all((d["joint"] > 0) & (d["joint"] <= 1.0))
    assert np.all(d["eg_halo"] > 0.0)
    np.testing.assert_allclose(d["f"], d["joint"][:, None] * d["fraction"], rtol=1.0e-13)
    assert d["delta_K"].shape == (*d["f"].shape, len(d["nu_MHz"]))


def run(d, line, pair, order, out):
    output = out / "distances.csv"
    summary = out / "summary.json"
    validate(d)
    info, eligible, ratio511 = assess(d, line, pair)
    same = tuple(pair["example_index"])
    ref = Measurement(d, order, 10.0, 45.0, 1000.0)
    long = Measurement(d, order, 7.0, 50.0, 1e5)
    common = long.evaluate(pair["delta_K"])
    ratio = d["fraction"]

    def point(ij):
        i, j = ij
        return dict(
            log10_birth_mass_g=float(d["logM"][i]),
            birth_spin=float(d["spin"][i]),
            f_over_joint=float(ratio[j]),
            f=float(d["f"][ij]),
            f_joint=float(d["joint"][i]),
            f_EG_halo=float(d["eg_halo"][i]),
        )

    print("Reference observation, 10–45 MHz and 1000 live hours", flush=True)
    qf = np.empty_like(d["f"], dtype=float)
    qf_fixed = np.empty_like(qf)
    for i, spectra in enumerate(d["delta_K"]):
        for j, trial in enumerate(ref.evaluate(spectra)):
            qf_fixed[i, j], qf[i, j] = ref.compare(trial, 0.0)
    peak = np.unravel_index(qf.argmax(), qf.shape)
    if qf[peak] >= CUT:
        raise ArithmeticError("The fitted abundance test reaches the threshold")
    max_ratio = float(np.max(qf / qf_fixed))
    print(f"Max ratio of fitted to fixed q_f = {max_ratio:.8f}")
    xmax = point(peak)
    xmax.update(q_f=float(qf[peak]), fixed_q_f=float(qf_fixed[peak]))
    print(
        f"Max q_f = {qf[peak]:.8f} at log10(M_i/g) = {xmax['log10_birth_mass_g']:g}, "
        f"a_i = {xmax['birth_spin']:g}, f/f_joint = {xmax['f_over_joint']:g}",
        flush=True,
    )

    print("Long exposure, 7–50 MHz and 100000 live hours", flush=True)
    q0s = long.compare(0.0, common)[1]
    q0 = np.full_like(qf, np.nan)
    qs = np.full_like(qf, np.nan)
    qs_fixed = np.full_like(qf, np.nan)
    for i in np.flatnonzero((d["spin"] >= 0.90) & (d["spin"] <= 0.99)):
        for j, target in enumerate(long.evaluate(d["delta_K"][i])):
            q0[i, j] = long.compare(0.0, target)[1]
            if q0[i, j] >= CUT:
                qs_fixed[i, j], qs[i, j] = long.compare(common, target)
    selected = q0 >= CUT
    passed = selected & eligible
    indices = np.argwhere(passed)
    # Highest spin, then lowest abundance with detectable heating.
    chosen = tuple(min(indices, key=lambda ij: (-d["spin"][ij[0]], d["f"][tuple(ij)])))
    assert chosen == same and qs[same] < 1.0 and qs[passed].max() > 1.0
    assert d["logM"][chosen[0]] == pair["logM"]
    K = long.evaluate(d["delta_K"][same])
    nu = long.center
    txK = (K * long.trans0) @ long.w
    txS = (common * long.trans0) @ long.w
    r0 = long.compare(0.0, K, True)
    rS = long.compare(common, K, True)
    for res, value in [(r0, q0[same]), (rS, qs[same])]:
        whitened = long.W @ (res * long.sig)
        np.testing.assert_allclose(whitened @ whitened, value, rtol=1e-9)
    hwin = (pair["rs"] >= 1420.40575 / 50) & (pair["rs"] <= 1420.40575 / 7)
    assert np.all(pair["heatK"][hwin] > pair["heatS"][hwin])
    report = dict(
        reference_max=xmax,
        galactic=info,
        q_0_S=q0s,
        q_0_K=q0[same],
        q_S_K=qs[same],
        fixed_q_S_K=qs_fixed[same],
        nS_over_nK=info["S"]["f"] / info["K"]["f"],
        peak_MHz=[nu[tx.argmax()] for tx in (txK, txS)],
        peak_mK=[1.0e3 * tx.max() for tx in (txK, txS)],
        max_abs_R_over_sigma=[np.abs(r).max() for r in (r0, rS)],
        selected_q_range=[qs[selected].min(), qs[selected].max()],
        galactic_comparison_q_range=[qs[passed].min(), qs[passed].max()],
    )
    print(f"q(0,K) = {q0[same]:.6f}, q(S,K) = {qs[same]:.6f} (fixed: {qs_fixed[same]:.6f})")
    summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    match = np.zeros_like(qs, dtype=bool)
    match[same] = True
    np.savez_compressed(
        output.with_name("spin_test.npz"),
        nu=nu,
        txK=txK,
        txS=txS,
        r0=r0,
        rS=rS,
        sig=long.sig,
        k0=q0[selected],
        kS=qs[selected],
        gal=passed[selected],
        match=match[selected],
        z=pair["rs"] - 1.0,
        hK=pair["heatK"] * 1.0e18,
        hS=pair["heatS"] * 1.0e18,
    )
    with output.open("w", newline="") as stream:
        wr = csv.writer(stream)
        wr.writerow(
            [
                "log10_Mi_g",
                "ai",
                "f_over_joint",
                "f",
                "f_joint",
                "f_EG_halo",
                "ref_fixed_qf",
                "ref_fitted_qf",
                "long_q0K",
                "long_fixed_qSK",
                "long_qSK",
                "max_source_ratio",
                "passes_Galactic_checks",
            ]
        )
        for ij in np.ndindex(qf.shape):
            extra = [v[ij] if np.isfinite(v[ij]) else "" for v in (q0, qs_fixed, qs)]
            flags = [ratio511[ij], int(passed[ij])] if selected[ij] else ["", ""]
            wr.writerow([*point(ij).values(), qf_fixed[ij], qf[ij], *extra, *flags])
    return report
