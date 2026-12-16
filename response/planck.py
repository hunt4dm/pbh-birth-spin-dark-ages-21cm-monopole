"""Extract the four-parameter radio prior from the Planck 2018 posterior."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np

OUTPUT = Path(__file__).resolve().parents[1] / "output"
SHA256 = "52cf6793f14e250ffc1436ce7f6fe6d92f6a066c433ec9efc66e4178f3d45a1f"
KEY = "plikHM_TTTEEE_lowl_lowE_lensing"
CHAIN = "base_" + KEY + "_post_BAO"
COLUMNS = [
    "omegabh2",
    "omegach2",
    "H0",
    "yheused",
    "theta",
    "tau",
    "logA",
    "ns",
    "calPlanck",
    "YpBBN",
    "zrei",
    "sigma8",
]


def moments(archive):
    prefix = f"base/{KEY}/"
    path = prefix + CHAIN
    if b"burn_removed=T" not in archive.read(path + ".properties.ini"):
        raise ValueError("Expected chains with burn-in removed")
    params = [
        line.split()[0].rstrip("*")
        for line in archive.read(path + ".paramnames").decode().splitlines()
        if line.strip()
    ]
    columns = [0] + [2 + params.index(name) for name in COLUMNS]
    rows = np.vstack(
        [np.loadtxt(archive.open(f"{path}_{i}.txt"), usecols=columns) for i in range(1, 5)]
    )
    if not np.isfinite(rows).all() or not (rows[:, 0] > 0).all():
        raise ValueError("Invalid chain values or weights")
    weights = rows[:, 0] / rows[:, 0].sum()
    x = rows[:, 1:]
    mean = weights @ x
    cov = ((x - mean).T * weights) @ (x - mean)

    # Check the sampled parameters against the archive before selecting derived ones.
    dist = prefix + "dist/" + CHAIN
    stats = {
        fields[0].rstrip("*"): list(map(float, fields[1:3]))
        for line in archive.read(dist + ".margestats").decode().splitlines()[3:]
        if (fields := line.split())
    }
    mu, sigma = np.array([stats[name] for name in COLUMNS]).T
    idx = [
        COLUMNS.index(c)
        for c in ("omegabh2", "omegach2", "theta", "tau", "logA", "ns", "calPlanck")
    ]
    reference = np.loadtxt(archive.open(dist + ".covmat"))[:7, :7]
    scaled = (cov[np.ix_(idx, idx)] - reference) / np.outer(sigma[idx], sigma[idx])
    if (
        max(
            abs((mean - mu) / sigma).max(),
            abs(np.sqrt(np.diag(cov)) / sigma - 1).max(),
            abs(scaled).max(),
        )
        >= 0.001
    ):
        raise ValueError("Chain moments disagree with the Planck release")
    return mean[:4], cov[:4, :4]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Planck 2018 base plikHM R3.00 zip")
    path = parser.parse_args().archive
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the Planck base plikHM TTTEEE lowl lowE R3.00 archive")
    with ZipFile(path) as archive:
        mean, cov = moments(archive)

    OUTPUT.mkdir(exist_ok=True)
    np.savez_compressed(
        OUTPUT / "planck18.npz",
        mean=mean,
        cov=cov,
        source=CHAIN,
        names=["ombh2", "omch2", "H0", "YHe"],
    )


if __name__ == "__main__":
    main()
