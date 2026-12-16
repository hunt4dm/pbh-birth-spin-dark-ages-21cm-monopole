"""Reproduce the two radio forecasts and the Galactic tests."""

import argparse
from pathlib import Path

import numpy as np

from fit.forecast import run
from fit.limits import save_limits
from fit.reference import save_reference

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"


def read(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def from_histories(data, line):
    """Combine regenerated spectra with the prior and 511 keV reference data."""
    if (OUT / "line_reference.npz").is_file():
        line.update(read(OUT / "line_reference.npz"))
    radio = read(OUT / "radio/spectra.npz")
    pair = read(OUT / "pair.npz")
    assert list(radio["modes"]) == ["lines"]
    np.testing.assert_array_equal(radio["items"], np.column_stack((data["logM"], data["spin"])))
    np.testing.assert_array_equal(radio["nu_MHz"], data["nu_MHz"])
    np.testing.assert_array_equal(radio["F"], radio["J"][:, None] * radio["ratio"])
    data.update(
        null_K=radio["null_K"],
        delta_K=radio["delta"][0],
        fraction=radio["ratio"],
        f=radio["F"],
        joint=radio["J"],
        eg_halo=radio["eg_halo"],
    )
    if (OUT / "response.npz").is_file():
        z = read(OUT / "response.npz")
        np.testing.assert_array_equal(z["nu_MHz"], data["nu_MHz"])
        np.testing.assert_array_equal(z["columns"], data["cosmology"])
        data["J_K"] = z["J_K"]
    if (OUT / "planck18.npz").is_file():
        z = read(OUT / "planck18.npz")
        np.testing.assert_array_equal(z["names"], data["cosmology"])
        data["cov"] = z["cov"]
    if (OUT / "photons.npz").is_file():
        z = read(OUT / "photons.npz")
        n = len(line["mass_ratio_today"])
        np.testing.assert_array_equal(z["log10_M_g"][:n], data["logM"][:n])
        np.testing.assert_array_equal(z["spin"][:n], data["spin"][:n])
        # Both charges per GeV to positrons per MeV.
        line.update(
            energy=z["energy_GeV"] * 1e3,
            positron=z["electron"][:n] * 0.5e-3,
            mass_ratio_today=z["mass_ratio_today"][:n],
            spin_today=z["spin_today"][:n],
        )
    return data, line, pair


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions for the physics checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recomputed",
        action="store_true",
        help="Read newly computed thermal and radio histories from output/",
    )
    parser.add_argument(
        "--order", type=int, choices=(16, 24, 32), default=24, help="Quadrature nodes per channel"
    )
    args = parser.parse_args()
    data = read(ROOT / "fit/spectra.npz")
    line = read(ROOT / "fit/line.npz")
    if args.recomputed:
        data, line, pair = from_histories(data, line)
    else:
        pair = read(ROOT / "fit/pair.npz")
    OUT.mkdir(exist_ok=True)
    run(data, line, pair, args.order, OUT)
    save_limits(data, OUT, args.order)
    save_reference(data, OUT, args.order)


if __name__ == "__main__":
    main()
