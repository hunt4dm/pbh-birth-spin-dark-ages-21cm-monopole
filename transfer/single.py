"""Propagate the fixed Schwarzschild comparison on the first block's ionization nodes."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from radio.spectra import frequencies, spectra
from transfer.run import OUT, expansion, grid, propagate


def run():
    d = grid(0)
    idx = np.flatnonzero((d["items"][:, 0] == 15.125) & (d["items"][:, 1] == 0.0))
    if idx.size != 1 or idx.item() not in d["sel"]:
        raise ValueError("Missing Schwarzschild reference")
    star = (9, 9)
    with np.load(OUT / "radio/spectra.npz") as g:
        for key in ("items", "ratio", "J"):
            np.testing.assert_array_equal(g[key], d[key])
        np.testing.assert_array_equal(g["items"][star[0]], [15.125, 0.99])
        np.testing.assert_equal(g["ratio"][star[1]], 0.22)
        abundance = 4.0 * g["F"][star]
        nu = frequencies()
        np.testing.assert_array_equal(g["nu_MHz"], nu)
        expected_null = g["null_K"]
    d.update(sel=idx, F=np.array([[abundance]]))
    with expansion(), np.load(OUT / "transfer/0.npz") as ref:
        for key in ("items", "ratio", "J"):
            np.testing.assert_array_equal(ref[key], d[key])
        propagate(d, baseline=ref)
    null, delta, rs, heat = spectra(d, nu)
    np.testing.assert_allclose(null, expected_null, atol=1.0e-12, rtol=0.0)
    with np.load(OUT / "radio/heating.npz") as g:
        np.testing.assert_array_equal(rs, g["rs"])
        target_heat = g["heat"][star]
    np.savez_compressed(OUT / "transfer/single.npz", **d)
    np.savez_compressed(
        OUT / "pair.npz",
        logM=15.125,
        abundance=abundance,
        nu_MHz=nu,
        delta_K=delta[0, 0],
        rs=rs,
        heatS=heat[0, 0],
        heatK=target_heat,
        example_index=star,
    )


if __name__ == "__main__":
    run()
