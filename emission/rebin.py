"""Integrate inclusive BlackHawk spectra and rebin onto the DarkHistory grids."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.constants import c, electron_volt

MASS_ENERGY = 1.0e-3 * c * c / electron_volt
ME = 510998.9461  # DarkHistory electron rest energy, eV
CAL = 1.93 / 2.57  # Xu, Qin & Slatyer (2024), Table II, 143 GHz, 100 MeV per pair


def population(run_dir):
    with (Path(run_dir) / "BH_spectrum.txt").open() as f:
        desc, head, *body = [line for line in f if line.strip()]
    columns = head.split()
    if len(columns) != 2 or columns[0] != "mass/spin" or len(body) != 1:
        raise ValueError(f"Expected one Kerr mass and spin in {run_dir}")
    mass, density = map(float, body[0].split())
    if not mass > 0 or not density > 0:
        raise ValueError("Invalid black-hole mass or tabulated physical number density")
    return mass, float(columns[1]), density


def quadrature(energy, rate, rest, order):
    """Integrate in total energy before switching to kinetic energy."""
    left = np.maximum(energy[:-1], rest)
    right = energy[1:]
    valid = (right > left) & ((rate[:-1] > 0) | (rate[1:] > 0))
    low, high = np.log(left[valid]), np.log(right[valid])
    nodes, weights = leggauss(order)
    loge = 0.5 * (low + high)[:, None] + 0.5 * (high - low)[:, None] * nodes
    total = np.exp(loge)
    e0, e1 = energy[:-1][valid, None], energy[1:][valid, None]
    r0, r1 = rate[:-1][valid], rate[1:][valid]
    positive = (r0 > 0) & (r1 > 0)
    # Use log interpolation between positive rates and linear interpolation at zero.
    value = r0[:, None] + (r1 - r0)[:, None] * (total - e0) / (e1 - e0)
    w = (loge[positive] - np.log(e0[positive])) / np.log(e1[positive] / e0[positive])
    value[positive] = np.exp(
        np.log(r0[positive, None]) + w * (np.log(r1[positive, None]) - np.log(r0[positive, None]))
    )
    lum = (0.5 * (high - low)[:, None] * weights) * total**2 * value
    return (total - rest).ravel(), lum.ravel()


def read_em(run_dir, source="secondary", order=4):
    """Use an output directory or a GeV table for one PBH per cubic centimetre."""
    if source != "secondary":
        raise ValueError("Expected the inclusive secondary yield.")
    if isinstance(run_dir, np.ndarray):
        a, density = run_dir, 1.0
    else:
        _, _, density = population(run_dir)
        path = Path(run_dir) / "instantaneous_secondary_spectra.txt"
        with path.open() as f:
            next(f)
            if next(f).split() != ["energy/particle", "photon", "electron"]:
                raise ValueError("Expected a Hazma spectrum.")
            a = np.loadtxt(f)
    if a.shape[1] != 3 or not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError("Invalid secondary spectrum.")
    energy = a[:, 0] * 1.0e9
    if np.any(np.diff(energy) <= 0):
        raise ValueError("Invalid energy ordering.")
    components = []
    # The electron column is summed over charges.
    for col, kind, rest in [(1, "phot", 0.0), (2, "elec", ME)]:
        rate = a[:, col] / (1.0e9 * density)
        kinetic, lum = quadrature(energy, rate, rest, order)
        components.append((kind, kinetic, lum, kind))
    return components


def project_cmb(inputs, pc):
    coeff = np.zeros(pc.shape[1] - 1)
    lost = total = 0.0
    for particle, e, weights, _ in inputs:
        arm = pc[75:] if particle == "phot" else pc[1:75]
        x = np.log10(2 * e)
        inside = (x >= arm[0, 0]) & (x <= arm[-1, 0])
        # Bin a piecewise-linear interpolation on the signed PC energy axis.
        grid = arm[:, 0]
        ix = np.searchsorted(grid, x[inside], side="right").clip(1, len(grid) - 1)
        u = (x[inside] - grid[ix - 1]) / (grid[ix] - grid[ix - 1])
        nodal = np.bincount(ix - 1, weights[inside] * (1 - u), minlength=len(grid)) + np.bincount(
            ix, weights[inside] * u, minlength=len(grid)
        )
        coeff += nodal @ arm[:, 1:]
        lost += weights[~inside].sum()
        total += weights.sum()
    return coeff, lost / total


@lru_cache(maxsize=1)
def cmb_table():
    return np.loadtxt(Path(__file__).with_name("pc143_all.dat"))


def calibrated_abundance(mass_g, components):
    pc = cmb_table()
    coeff, _ = project_cmb(components, pc)
    return min(1.0, (2e-25 * mass_g * MASS_ENERGY / CAL) / np.sqrt(pc[0, 1:] @ coeff**2))


def conservative_bins(energy, luminosity, target, rest):
    """Redistribute each number quadrature node between its bracketing bins."""
    if energy.min() < target[0] or energy.max() > target[-1]:
        raise ValueError("Emission spectrum extends outside the native grid.")
    n = luminosity / (energy + rest)
    right = np.clip(np.searchsorted(target, energy), 1, len(target) - 1)
    left = right - 1
    f = (energy - target[left]) / (target[right] - target[left])
    bins = np.zeros_like(target)
    np.add.at(bins, left, (1 - f) * n)
    np.add.at(bins, right, f * n)
    np.testing.assert_allclose(
        [bins.sum(), np.dot(bins, target + rest)], [n.sum(), luminosity.sum()], rtol=5e-14
    )
    return bins


def binned(parts, grid):
    output = {}
    for kind, energy, lum, _ in parts:
        rest = ME if kind == "elec" else 0.0
        on = (energy >= grid[kind][0]) & (energy <= grid[kind][-1])
        lost = lum[~on].sum() / lum.sum()
        if lost > 1.0e-8:
            raise ValueError(f"Unrepresented luminosity {kind}: {lost}")
        output[kind] = conservative_bins(energy[on], lum[on], grid[kind], rest)
    return output
