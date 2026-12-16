"""Compute the CMB, extragalactic and Galactic photon ceilings."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import PchipInterpolator

from cosmo.line import hubble
from emission.rebin import CAL, MASS_ENERGY, project_cmb, read_em

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "output"
RHO_DM = 2.2416248885590212e-30  # DarkHistory present DM density in g/cm^3
LIGHT_SPEED = 2.99792458e10  # cm/s
RATIOS = np.array(
    [
        0.0001,
        0.001,
        0.003,
        0.01,
        0.02,
        0.04,
        0.065,
        0.10,
        0.15,
        0.22,
        0.30,
        0.40,
        0.50,
        0.625,
        0.75,
        0.90,
        1.0,
    ]
)


def anticenter_column():
    """NFW integral from the Sun to infinity toward the Galactic anticenter, g/cm^2."""
    kpc = 3.0856775814913673e21
    scale, solar = 9.98 * kpc, 8.34 * kpc
    x = scale / solar
    return 2.2e-24 * scale * (np.log1p(x) - x / (1 + x))


def segment(x):
    return np.divide(np.expm1(x), x, out=np.ones_like(x), where=x != 0)


def bin_average(energy, rate, rs, lo, hi):
    """Integrate each positive power-law segment in emitted energy over an observed bin."""
    rate = np.atleast_2d(rate)
    ind = np.arange(len(rate))[:, None]
    x = np.log(energy)
    h = np.diff(x)
    logy = np.log(np.maximum(rate, 1.0e-200))
    alpha = np.diff(logy, axis=1) / h
    active = (rate[:, :-1] > 0) & (rate[:, 1:] > 0)
    alpha[~active] = 0.0
    counts = np.where(active, rate[:, :-1] * energy[:-1] * h * segment(h * (alpha + 1)), 0.0)
    reverse = np.cumsum(counts[:, ::-1], axis=1)[:, ::-1]
    reverse = np.pad(reverse, ((0, 0), (0, 1)))

    def above(observed):
        val = np.log(rs[:, None] * observed)
        j = np.clip(np.searchsorted(x, val, side="right") - 1, 0, len(energy) - 2)
        d = np.clip(val - x[j], 0.0, h[j])
        k = alpha[ind, j]
        q = np.where(active[ind, j], np.exp(logy[ind, j] + k * d), 0.0)
        rem = h[j] - d
        return reverse[ind, j + 1] + q * energy[j] * np.exp(d) * rem * segment((k + 1) * rem)

    return np.maximum((above(lo) - above(hi)) / (rs[:, None] * (hi - lo)), 0.0)


def intensity(q, rs, hz, mass):
    return LIGHT_SPEED / (4 * np.pi) * RHO_DM / mass * trapezoid(q / hz[:, None], x=rs, axis=0)


def ceiling(prediction, measured):
    if np.any(prediction < 0.0) or not np.isfinite(prediction).all():
        raise ValueError("Invalid photon intensity")
    with np.errstate(over="ignore"):
        limit = np.divide(
            measured, prediction, out=np.full_like(prediction, np.inf), where=prediction > 0.0
        )
    return limit.min(axis=1)


def cmb_ceiling(data):
    """Project the inclusive birth spectra using the mass in the BlackHawk output."""
    pc = np.loadtxt(HERE.parent / "emission" / "pc143_all.dat")
    raw = []
    for mass, photon, lepton in zip(
        data["cmb_mass_g"], data["birth"], data["birth_electron"], strict=False
    ):
        spectrum = np.column_stack((data["energy_GeV"], photon, lepton))
        particles = read_em(spectrum, source="secondary", order=2)
        projection, _ = project_cmb(particles, pc)
        modes = 0.5e25 * CAL * np.sqrt(pc[0, 1:]) * projection / (mass * MASS_ENERGY)
        raw.append(1.0 / np.linalg.norm(modes))
    return np.asarray(raw)


def calculate(data, observations):
    logm, spin = data["items"].T
    energy = data["energy_GeV"]
    lo, hi, measured = observations
    if not np.all((hi > lo) & (lo > 0) & (measured > 0)):
        raise ValueError("Invalid background data")
    offsets = data["offsets"]
    if (
        len(offsets) != len(logm) + 1
        or offsets[0]
        or offsets[-1] != len(data["rate"])
        or not np.all(np.diff(offsets) > 1)
    ):
        raise ValueError("Invalid photon history offsets")
    rs = np.unique(np.r_[np.geomspace(1.0, 1101.0, 1601), 6.0, 11.0])
    hz = np.array([hubble(float(r - 1)) for r in rs])
    masses = np.array([10.0 ** float(m) for m in logm])
    evolved, frozen, current = [], [], []
    for i, mass in enumerate(masses):
        rates = data["rate"][offsets[i] : offsets[i + 1]]
        u = np.log(1101.0) * np.linspace(0.0, 1.0, len(rates)) ** 2
        photons = np.maximum(PchipInterpolator(u, rates, axis=0)(np.log(rs)), 0.0)
        evolving_bins = bin_average(energy, photons, rs, lo, hi)
        frozen_bins = bin_average(energy, data["birth"][i], rs, lo, hi)
        evolved.append(intensity(evolving_bins, rs, hz, mass))
        frozen.append(intensity(frozen_bins, rs, hz, mass))
        current.append(rates[0])

    direct = bin_average(energy, current, np.ones(len(logm)), lo, hi)
    halo = direct * anticenter_column() / (4 * np.pi * (10.0**logm)[:, None])
    gamma = ceiling(np.array(evolved), measured)
    fixed = ceiling(np.array(frozen), measured)
    eg_halo = ceiling(np.array(evolved) + halo, measured)
    cmb = np.minimum(1.0, cmb_ceiling(data))
    joint = np.minimum(cmb, gamma)
    if not np.all((eg_halo > 0.0) & (eg_halo <= gamma) & np.isfinite(gamma) & (fixed > 0.0)):
        raise ValueError("Nonphysical abundance ceiling")
    names = np.array([f"{m:g}_{a:g}" for m, a in data["items"]], dtype="U20")
    limits = dict(
        C=cmb, G=gamma, J=joint, names=names, items=data["items"], ratio=RATIOS, eg_halo=eg_halo
    )
    photons = dict(
        log10_M_g=logm,
        spin=spin,
        f_gamma=gamma,
        frozen=fixed,
        energy_GeV=energy,
        electron=data["electron"],
        mass_ratio_today=data["today"][:, 0] / masses,
        spin_today=data["today"][:, 1],
    )
    return limits, photons


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--epochs",
        type=Path,
        default=HERE / "epochs.npz",
        help="BlackHawk photon and lepton spectra",
    )
    args = parser.parse_args()
    with np.load(args.epochs) as archive:
        data = dict(archive)
    # Isatis central intensities. EGRET tabulates bin edges, the other instruments offsets.
    observations = np.loadtxt(
        HERE / "isatis.csv", delimiter=",", skiprows=1, usecols=(1, 2, 3), unpack=True
    )
    limits, photons = calculate(data, observations)
    (OUTPUT / "emission").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT / "emission" / "limits.npz", **limits)
    np.savez_compressed(OUTPUT / "photons.npz", **photons)
    print("Grid size:", len(limits["C"]))
    print("Max evolving/frozen photon ceiling:", (photons["f_gamma"] / photons["frozen"]).max())


if __name__ == "__main__":
    main()
