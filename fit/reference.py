"""Channel-integrated radio likelihood. Frequencies in MHz, temperatures in K.

The physical foreground follows Yoshiura et al., arXiv:2602.01263v2,
Eqs. (2)--(4). The signal is fixed by the trial PBH population. We profile
the foreground on noiseless data and hold the noise covariance fixed.
"""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

# Dimensionless coordinates: T_G / 1e5 K, T_eg / 1e4 K, alpha, F, beta.
FID = np.array([2.45, 5.5, 0.515, 5.0, 0.8])
LO = np.array([1.95, 5.0, 0.4, 4.0, 0.5])
HI = np.array([2.95, 6.0, 0.6, 6.0, 1.0])


def transmission(nu, F=5.0):
    return np.exp(-F * np.asarray(nu, float) ** -2.1)


def components(nu, p=FID):
    a, b, alpha, F, beta = p
    nu = np.asarray(nu, float)
    tau = F * nu**-2.1
    g = a * 1.0e5 * (nu / 10.0) ** (-alpha - 2.0) * (-np.expm1(-tau)) / tau
    x = b * 1.0e4 * (nu / 10.0) ** (-beta - 2.0) * np.exp(-tau)
    return g, x


def channel_grid(spec, nq):
    lo, hi, dw = spec
    n = round((hi - lo) / dw)
    if n < 6 or not np.isclose(lo + n * dw, hi, rtol=0.0, atol=1.0e-10):
        raise ValueError("Use at least six whole channels")
    nodes, weights = leggauss(nq)
    mid = lo + (np.arange(n) + 0.5) * dw
    return mid, mid[:, None] + 0.5 * dw * nodes, weights / 2.0


class Band:
    """Physical foreground with symmetric covariance weighting for the reference band."""

    def __init__(self, nu_MHz, null_K, J, cov, nq):
        lo, hi, dw, hours, receiver, T0 = 10.0, 45.0, 0.25, 1000.0, 600.0, 2.7255
        self.spec = lo, hi, dw
        self.center, self.nu, self.w = channel_grid(self.spec, nq)
        nu, w = self.nu, self.w
        self.nu_MHz = None if nu_MHz is None else np.asarray(nu_MHz, float)
        self.trans = transmission(nu)
        self.g, self.x = components(nu)
        self.sky = self.g + self.x
        self.sig = np.sqrt((self.sky + receiver) ** 2 @ w / (dw * 1.0e6 * hours * 3600.0))
        self._opacity = nu**-2.1
        self._tau = FID[3] * self._opacity
        self._em1 = np.expm1(self._tau)
        self._log = np.log(nu / 10.0)
        self._bg = (T0 + self._sample(null_K)) * self.trans
        self.U = self.channels(np.asarray(J, float).T).T
        c = np.asarray(cov, float)
        k = self.U.shape[1]
        if c.shape != (k, k) or not np.allclose(c, c.T, rtol=1.0e-9, atol=1.0e-30):
            raise ValueError("Invalid cosmological prior covariance")
        try:
            L = np.linalg.cholesky(c)
        except np.linalg.LinAlgError as exc:
            e, v = np.linalg.eigh(c)
            if e.min() < -1.0e-13 * np.max(np.abs(e)):
                raise ValueError("Prior covariance must be positive semidefinite") from exc
            L = v * np.sqrt(np.maximum(e, 0.0))
        # (I + U cov U^T)^(-1/2) via its small nontrivial eigenspace.
        self._left, self._s, _ = np.linalg.svd(self.U @ L, full_matrices=False)
        dF = self._opacity * (self.g * (1.0 / self._em1 - 1.0 / self._tau) - self.x - self._bg)
        self.physical_design = np.column_stack(
            [
                v @ w / self.sig
                for v in (
                    self.g / FID[0],
                    self.x / FID[1],
                    -self.g * self._log,
                    dF,
                    -self.x * self._log,
                )
            ]
        )
        self._right = (1.0 / np.hypot(1.0, self._s) - 1.0)[:, None] * self._left.T
        self._pdesign = self.whiten(self.physical_design.T).T
        self._Q, sv, vt = np.linalg.svd(self._pdesign, full_matrices=False)
        self._W = vt.T / sv

    def _sample(self, spectrum, nu_MHz=None):
        nu = self.nu_MHz if nu_MHz is None else nu_MHz
        if nu is None:
            raise ValueError("Supply the original frequency grid in MHz")
        values = CubicSpline(nu, spectrum, axis=-1, extrapolate=False)(self.nu)
        if not np.all(np.isfinite(values)):
            raise ValueError("Spectrum must cover every channel")
        return values

    def channels(self, delta_K, nu_MHz=None):
        return (self._sample(delta_K, nu_MHz) * self.trans) @ self.w / self.sig

    def whiten(self, y):
        """Apply the symmetric inverse square root to thermal-noise units."""
        y = np.asarray(y, float)
        return y if self._left is None else y + (y @ self._left) @ self._right

    def unwhiten(self, z):
        """Undo the covariance weighting, leaving channel thermal units."""
        if self._left is None:
            return z
        return z + ((z @ self._left) * (np.hypot(1.0, self._s) - 1.0)) @ self._left.T

    def _model(self, y, bg, dp, need_jac=True):
        # Work with parameter increments and expm1. A subtraction of two
        # ~10^5 K brightnesses would spoil the weak-signal limit.
        da, db, d_alpha, d_F, d_beta = dp.T[:, :, None, None]
        dt = d_F * self._opacity
        att = np.expm1(-dt)
        dg = self.g * np.expm1(
            np.log1p(da / FID[0])
            - d_alpha * self._log
            + np.log1p(-att / self._em1)
            - np.log1p(d_F / FID[3])
        )
        dx = self.x * np.expm1(np.log1p(db / FID[1]) - d_beta * self._log - dt)
        r = self.whiten(y + ((dg + dx + bg * att) @ self.w) / self.sig)
        if not need_jac:
            return r
        g, x = self.g + dg, self.x + dx
        tau = self._tau + dt
        df = self._opacity * (g * (1.0 / np.expm1(tau) - 1.0 / tau) - x - bg * (1.0 + att))
        j = np.stack(
            [
                v @ self.w
                for v in (g / (FID[0] + da), x / (FID[1] + db), -g * self._log, df, -x * self._log)
            ],
            axis=1,
        )
        return r, self.whiten(j / self.sig).transpose(0, 2, 1)

    def _fit(self, y, observed_delta):
        y = np.asarray(y, float)
        flat = y.reshape(-1, len(self.sig))
        res = np.empty_like(flat)
        params = np.empty((len(flat), 5))
        observed_delta = observed_delta.reshape(-1, *self.nu.shape)
        for i in range(0, len(flat), 192):
            sl = slice(i, i + 192)
            s = flat[sl]
            d = observed_delta[sl]
            bg = self._bg + d
            dp = -(self.whiten(s) @ self._Q) @ self._W.T
            bad = np.zeros(len(dp), bool)
            for _ in range(3):
                bad |= ~np.all((dp > LO - FID) & (dp < HI - FID), axis=1)
                dp[bad] = 0.0
                r, jac = self._model(s, bg, dp)
                j = jac @ self._W
                jt = j.transpose(0, 2, 1)
                dp -= np.linalg.solve(jt @ j, jt @ r[..., None])[..., 0] @ self._W.T
            bad |= ~np.all((dp > LO - FID) & (dp < HI - FID), axis=1)
            dp[bad] = 0.0
            params[sl] = dp + FID
            res[sl] = self._model(s, bg, dp, False)
            # Trial PBH signals are tiny and the optima lie well inside the
            # adopted box. For larger inputs enforce the box explicitly.
            for k in np.flatnonzero(bad):
                res[i + k], params[i + k] = self._bounded(s[k], bg[k], FID)
        return res.reshape(y.shape), params.reshape(*y.shape[:-1], 5)

    def _bounded(self, s, bg, start):
        def fun(p):
            return self._model(s[None], bg[None], (p - FID)[None], False)[0]

        def jac(p):
            return self._model(s[None], bg[None], (p - FID)[None])[1][0]

        fit = least_squares(
            fun,
            start,
            jac=jac,
            bounds=(LO, HI),
            x_scale="jac",
            ftol=1.0e-13,
            xtol=1.0e-13,
            gtol=1.0e-12,
            max_nfev=2000,
        )
        if not fit.success:
            raise ArithmeticError(fit.message)
        return fit.fun, fit.x


def save_reference(data, out, order):
    band = Band(data["nu_MHz"], data["null_K"], data["J_K"], data["cov"], order)
    spectra = data["delta_K"]
    flat = spectra.reshape(-1, spectra.shape[-1])
    transmitted = []
    residuals = []
    for i in range(0, len(flat), 72):
        v = band._sample(flat[i : i + 72]) * band.trans
        y = v @ band.w / band.sig
        r, _ = band._fit(y, v)
        transmitted.append(y)
        residuals.append(r)
    shape = (*spectra.shape[:2], len(band.center))
    np.savez_compressed(
        out / "reference.npz",
        nu_MHz=band.center,
        transmitted_K=np.vstack(transmitted).reshape(shape) * band.sig,
        residual_K=band.unwhiten(np.vstack(residuals)).reshape(shape) * band.sig,
    )
