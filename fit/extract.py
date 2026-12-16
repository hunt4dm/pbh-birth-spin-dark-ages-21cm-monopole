"""Extract the corrected abundance limits and the two positron spectra from arXiv:2406.11949v2."""

import argparse
import hashlib
import re
import zlib
from pathlib import Path

import numpy as np


def path(blob, name):
    matches = list(
        re.finditer(rb"FileName \(\./" + re.escape(name.encode()) + rb"\.pdf\).*?\nstream\n", blob)
    )
    assert len(matches) == 1, name
    i = matches[0].end()
    return zlib.decompress(blob[i : blob.index(b"endstream", i)]).decode("latin1")


def points(chunk):
    return np.array(
        [
            (float(a), float(b))
            for a, b in re.findall(r"(?m)^([-\d.]+) ([-\d.]+) [ml]$", chunk.split("\nS\n")[0])
        ]
    ).T


def limits(blob):
    graph = path(blob, "Figures_Err/PBH_Limits_511Comps")
    # Bottom and top frame: 10^-11, 1. Major x ticks: 10^15 and 10^16 g.
    for start in ("151.092189 181.166976 m", "151.092189 171.517764 m"):
        x, y = points(graph[graph.index(start) :])
        logm = 15 + (x - 241.153581) / (421.276367 - 241.153581)
        np.testing.assert_allclose(logm[:5], [14.5, 14.75, 15, 15.25, 15.5], atol=2.0e-7)
        yield 10 ** (-11 + 11 * (y[:5] - 72.56) / (565.2 - 72.56))


def spectrum(blob, spin):
    graph = path(blob, "figures/PBH_evaporation_spectra_a" + spin + "_e")
    x, y = points(graph.split("1.5 w 1 0.6470588235 0 RG")[1])
    # Use the published 10^15 g curve. Omit the renderer's off-frame clipping
    # vertices. The MeV axis is total energy. Values below the visible lower
    # edge of the plot at high energy are dropped (conservative for a bound).
    valid = (y > 0) & (x <= 777.6001)
    E = 10 ** ((x[valid] - 398.654776) / (524.969851 - 398.654776))
    Q = 10 ** (15 + (y[valid] - 63.36) / 73.92)
    assert abs(E[0] - 0.515) < 1e-6 and np.all(np.diff(E) > 0)
    E[0] = 0.515
    return E, Q


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdf", type=Path)
    blob = p.parse_args().pdf.read_bytes()
    here = Path(__file__).resolve().parent
    with np.load(here / "line.npz") as ref:
        if hashlib.sha256(blob).hexdigest() != str(ref["source_sha256"]):
            raise ValueError("Use the original arXiv:2406.11949v2 PDF.")
        s, k = limits(blob)
        e0, y0 = spectrum(blob, "0")
        e1, y1 = spectrum(blob, "0.9999")
        values = dict(
            logM=np.arange(14.5, 15.501, 0.25),
            s_limit=s,
            k_limit=k,
            E0=e0,
            positron0=y0,
            E1=e1,
            positron1=y1,
        )
        for key, val in values.items():
            np.testing.assert_allclose(val, ref[key], rtol=1e-12, atol=0.0)
    out = here.parent / "output"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "line_reference.npz", **values)
    print("Verified the 511 keV reference curves.")


if __name__ == "__main__":
    main()
