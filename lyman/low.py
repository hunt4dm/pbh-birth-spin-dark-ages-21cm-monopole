"""Batch equivalent of DarkHistory low_energy.lowE_deposition.

Fixed options are method='no_He', cross_check=False, cmbloss=0, and the
default log-bilinear two-dimensional MEDEA interpolation. Photon bin cuts
use DarkHistory's exact atomic energies and log-energy partial bins.
"""

from functools import lru_cache

import numpy as np
from darkhistory import config
from darkhistory import physics as phys
from darkhistory.low_energy import lowE_electrons
from darkhistory.spec import spectools
from scipy.sparse import csr_matrix


@lru_cache(maxsize=1)
def _weights():
    grids = config.load_data("binning")
    ep, ee = grids["phot"], grids["elec"]
    table = lowE_electrons.make_interpolator(interp_type="2D", cross_check=False)

    # Combine electron energy bins only when the clipped MEDEA coordinate
    # coincides. All actual energies still enter the power integral.
    em, group = np.unique(np.clip(ee, table.engs[0], table.engs[-1]), return_inverse=True)
    rows = np.arange(ee.size)
    electron = csr_matrix((ee, (group, rows)), shape=(len(em), len(ee)))
    lx = np.log(table.xes)
    log_frac = table.interp_func((lx[:, None], np.log(em)[None, :]))
    # MEDEA file order is heat, Ly_alpha, ion H, ion He, continuum.
    log_frac = np.ascontiguousarray(log_frac[:, :, [2, 3, 1, 0, 4]])

    # Spectrum.toteng / totN integrate a constant dN/dlnE in each bin.
    # The native continuum integration starts at the first bin center.
    bounds = spectools.get_bin_bound(ep)
    b0, ba, bi = np.interp(
        np.log([ep[0], phys.lya_eng, phys.rydberg]), np.log(bounds), np.arange(bounds.size)
    )
    j = np.arange(ep.size)

    def overlap(a, b):
        return np.maximum(0.0, np.minimum(j + 1.0, b) - np.maximum(j, a))

    ion = overlap(bi, len(ep))
    direct = np.column_stack((phys.rydberg * ion, ep * overlap(ba, bi), ep * overlap(b0, ba)))

    # Each ionizing bin yields a photoelectron at the log midpoint of the
    # ionizing portion, minus the Rydberg energy. Spectrum.rebin distributes
    # its number linearly in energy, dropping the underflow from the budget.
    edges = spectools.get_bounds_between(ep, phys.rydberg)
    second = np.exp((np.log(edges[1:]) + np.log(edges[:-1])) / 2.0) - phys.rydberg
    before = np.exp(np.log(ee[0]) - (np.log(ee[1]) - np.log(ee[0])))
    u = np.interp(second, np.r_[before, ee], np.arange(ee.size + 1) - 1, left=-2, right=ee.size + 1)
    k = np.floor(u).astype(int)
    cols = np.flatnonzero(ion)
    assert len(k) == len(cols)
    r = np.r_[k, k + 1]
    c = np.tile(cols, 2)
    weight = np.r_[k + 1 - u, u - k] * ion[c]
    keep = (r >= 0) & (r < len(ee))
    rebin = csr_matrix((weight[keep], (r[keep], c[keep])), shape=(ee.size, ep.size))
    return electron, electron @ rebin, direct, lx, log_frac


def f(Elec, Phot, xHII, xHeII, rs, dt, high, rate):
    """Return (fc, fe, fb, fh) in the native DarkHistory normalization.

    Elec and Phot are particle counts per baryon per step. High-energy
    channels (ionization, excitation, heating, continuum) use eV/baryon/s.
    fc has columns H ion, He ion, excitation, heat, continuum. Its third
    column sums contributions from electrons, photons and high energies.
    """
    electron, secondary, direct, lx, log_frac = _weights()
    e, p, high = map(np.asarray, (Elec, Phot, high))
    x = np.broadcast_to(np.asarray(xHII), (len(e),))
    # In no_He, the native code uses 1 - x_HI as the MEDEA coordinate.
    x = np.log(np.maximum(1.0 - (1.0 - x), np.finfo(float).tiny)).clip(lx[0], lx[-1])
    j = np.clip(np.searchsorted(lx, x) - 1, 0, len(lx) - 2)
    w = ((x - lx[j]) / (lx[j + 1] - lx[j]))[:, None, None]
    prob = (1.0 - w) * log_frac[j] + w * log_frac[j + 1]
    np.exp(prob, out=prob)
    prob /= prob.sum(axis=2, keepdims=True)
    per_rate = np.broadcast_to(phys.nB * rs**3 / np.asarray(rate), (len(e),))
    norm = per_rate / dt
    e_power = (electron @ e.T + secondary @ p.T).T
    fc = np.einsum("ij,ijk->ik", e_power, prob) * norm[:, None]
    fe = fc[:, 2].copy()
    phot = (p @ direct) * norm[:, None]
    fc[:, 0] += phot[:, 0]
    fc[:, 2] += phot[:, 1]
    fc[:, 4] += phot[:, 2]
    high_norm = high * per_rate[:, None]
    fc[:, 0] += high_norm[:, 0]
    fc[:, 2:] += high_norm[:, 1:]
    return fc, fe, phot[:, 1], high_norm[:, 1]
