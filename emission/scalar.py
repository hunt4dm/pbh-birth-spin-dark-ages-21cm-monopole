"""Kerr scalar number and angular momentum flux tail, using an ingoing radial boundary condition."""

import ctypes
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import obl_cv

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "output/emission"
BAD = 0.966402


def solve(fn, x, a=BAD):
    b = np.sqrt(1 - a * a)
    omega = a / (2 * (1 + b))
    T = b / (4 * np.pi * (1 + b))
    w = x / 2
    nmax, du, R, phase = (int(2 * x) + 14, 0.017, 220.0, 0.16)
    number = angle = 0.0
    for l in range(nmax):
        for m in range(-l, l + 1):
            if (w - m * omega) / T > 48:
                continue
            occ = fn(a, w, m, obl_cv(abs(m), l, a * w), du, R, phase)
            number += occ
            angle += m * occ
    return number, angle


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        lib = Path(tmp) / "scalar.so"
        subprocess.run(
            [
                os.getenv("CC", "cc"),
                "-O3",
                "-shared",
                "-fPIC",
                str(HERE / "scalar_wave.c"),
                "-lm",
                "-o",
                str(lib),
            ],
            check=True,
        )
        f = ctypes.CDLL(str(lib)).scalar_occupation
        f.restype = ctypes.c_double
        f.argtypes = [ctypes.c_double] * 2 + [ctypes.c_int] + [ctypes.c_double] * 4
        x = np.unique(
            np.r_[np.linspace(5, 11, 97), np.linspace(11, 15, 33), np.linspace(15, 24, 37)]
        )
        rows = [[t, *solve(f, t)] for t in x]
        np.savetxt(OUTPUT / "wave.csv", rows, delimiter=",", header="x,number,angle", comments="")
        np.testing.assert_allclose(
            rows,
            np.loadtxt(HERE / "wave.csv", delimiter=",", skiprows=1),
            rtol=1.0e-8,
            atol=1.0e-33,
        )


if __name__ == "__main__":
    main()
