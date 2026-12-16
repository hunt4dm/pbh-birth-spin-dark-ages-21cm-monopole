"""Local Ly-alpha production from radiative Case B hydrogen recombination.

Intended only at observed dark-age redshifts where the TLA Peebles factor is
effectively unity. Evaluate separately for both PBH and no-PBH histories.
"""

import numpy as np
from darkhistory import physics as phys
from scipy.interpolate import PchipInterpolator

# Approximate readings from Liu et al. (arXiv:2509.20361v2), Fig. 12, Case B.
LOG10_T = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
CASE_B = np.array([0.87, 0.83, 0.77, 0.68, 0.58])
_curve = PchipInterpolator(LOG10_T, CASE_B, extrapolate=False)


def branching(T):
    """Radiative Ly-alpha photon yield per Case B event at T in K."""
    T = np.asarray(T, dtype=float)
    if np.any((T < 10.0) | (T > 1.0e5)):
        raise ValueError("Expected 10 <= T <= 1e5 K")
    return _curve(np.log10(T))


def recomb(rs, T, X, he):
    """Ly-alpha power per H nucleus [eV/s], consistent with gas.signal.

    rs is 1+z, T the kinetic temperature [K], X and he the HII and HeII
    densities divided by nH. Use the effective Case B coefficient of the
    parent DarkHistory TLA, including its 1.125 rescaling.
    """
    r, T, X, he = (np.asarray(x, dtype=float) for x in (rs, T, X, he))
    ndim = max(x.ndim for x in (T, X, he, r))
    if r.ndim == 1 and ndim > 1:
        if he.shape == r.shape:
            he = he.reshape((len(r),) + (1,) * (ndim - 1))
        r = r.reshape((len(r),) + (1,) * (ndim - 1))
    b = branching(T)
    alpha = phys.alpha_recomb(phys.kB * T, "HI")
    return 10.2 * b * alpha * (phys.nH * r**3) * X * (X + he + 2.0e-12)
