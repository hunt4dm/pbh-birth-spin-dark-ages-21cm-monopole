"""Regenerate the inclusive spectra for the photon and CMB comparisons."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from emission.blackhawk import compile_tail, native
from emission.loss import grid, trajectory
from emission.rebin import population

OUTPUT = Path(__file__).resolve().parents[1] / "output"


def history_grid(logm):
    n = (
        64
        if logm == 15.0
        else 40
        if logm <= 15.375
        else 24
        if logm <= 15.75
        else 12
        if logm <= 16.25
        else 6
    )
    return np.exp(np.log(1101.0) * np.linspace(0.0, 1.0, n + 1) ** 2)


def load_spectrum(directory):
    return np.loadtxt(directory / "instantaneous_secondary_spectra.txt", skiprows=2).T


def compute_one(work, logm, spin):
    states = trajectory(logm, spin, history_grid(logm))
    folder = native(work, "epoch", 10.0 ** float(logm), spin)
    mass, spin_card, density = population(folder)
    if density != 1.0 or spin != spin_card:
        raise ValueError("Expected a single Kerr hole with unit number density")
    energy, birth, birth_electron = load_spectrum(folder)
    rates = []
    for m, a in states:
        e, g, lepton = load_spectrum(native(work, "epoch", m, a))
        np.testing.assert_array_equal(energy, e)
        if not rates:
            electron = lepton
        rates.append(g)
    return dict(
        energy_GeV=energy,
        rate=np.array(rates),
        birth=birth,
        electron=electron,
        birth_electron=birth_electron,
        today=states[0],
        cmb_mass_g=mass,
    )


def sample(item):
    with TemporaryDirectory(dir=OUTPUT) as work:
        return compute_one(Path(work), *item)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    compile_tail()
    items = grid()
    rows = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for i, row in enumerate(pool.map(sample, items), 1):
            rows.append(row)
            np.testing.assert_array_equal(row["energy_GeV"], rows[0]["energy_GeV"])
            if i % 10 == 0:
                print(f"{i}/{len(items)} models", flush=True)
    columns = {
        key: np.array([r[key] for r in rows])
        for key in ("birth", "electron", "birth_electron", "today", "cmb_mass_g")
    }
    rates = [r["rate"] for r in rows]
    np.savez_compressed(
        OUTPUT / "epochs.npz",
        items=items,
        energy_GeV=rows[0]["energy_GeV"],
        offsets=np.cumsum([0] + list(map(len, rates))),
        rate=np.concatenate(rates),
        **columns,
    )


if __name__ == "__main__":
    main()
