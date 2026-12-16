"""Build per-hole photon and charge-summed lepton yields per native bin per second."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory

import numpy as np

from .blackhawk import compile_tail, native
from .loss import HERE, OUTPUT, age, grid, trajectory
from .rebin import binned, calibrated_abundance, population, read_em

RS = np.geomspace(27.0, 1460.0, 33)


def nodes(m, a):
    if m <= 15.125 or (a >= 0.95 and m <= 15.375) or (a == 0.0 and m in (15.25, 16.5)):
        return 33
    if m <= 15.375 or (a >= 0.90 and m <= 15.625):
        return 17
    if m <= 15.75 or (a >= 0.90 and m <= 16.0):
        return 9
    if m <= 16.25:
        return 5
    return 3


def sample(item, bins):
    m, a = map(float, item)
    state = trajectory(m, a, RS)
    assert np.all(np.diff(state, axis=0) >= -np.array([1.0e-13 * 10.0**m, 1.0e-13]))
    ids = np.linspace(0, len(RS) - 1, nodes(m, a), dtype=int)
    fields = dict(
        mass_g=state[:, 0],
        spin=state[:, 1],
        n_direct=len(ids),
        initial_mass_g=10.0**m,
        initial_spin=a,
    )
    with TemporaryDirectory(dir=OUTPUT) as work:
        initial = native(work, "birth", 10.0**m, a)
        mass, spin, density = population(initial)
        assert np.isclose(mass, 10.0**m, rtol=5.0e-6) and spin == a and density == 1.0
        birth = read_em(initial)
        fields["f_reference"] = calibrated_abundance(mass, birth)
        for kind, spectrum in binned(birth, bins).items():
            fields["initial_" + kind] = spectrum
        rows = []
        for j in ids:
            path = native(work, "epoch", *state[j])
            np.testing.assert_allclose(population(path)[:2], state[j], rtol=5.0e-6)
            rows.append(binned(read_em(path), bins))
    for kind in bins:
        fields[kind] = np.stack([row[kind] for row in rows])
    if len(ids) != len(RS):
        # Interpolate the source in cosmic time between the direct evaluations.
        t = age(RS)
        j = np.clip(np.searchsorted(ids, np.arange(len(t))), 1, len(ids) - 1)
        w = ((t - t[ids[j - 1]]) / (t[ids[j]] - t[ids[j - 1]]))[:, None]
        assert np.all((0 <= w) & (w <= 1))
        for kind in bins:
            y = fields[kind]
            fields[kind] = (1.0 - w) * y[j - 1] + w * y[j]
            np.testing.assert_array_equal(fields[kind][ids], y)
    return fields


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    compile_tail()
    items = grid()
    with np.load(HERE / "sources.npz") as ref:
        bins = {k: ref["grid_" + k] for k in ("phot", "elec")}
    rows = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for i, result in enumerate(pool.map(lambda item: sample(item, bins), items), 1):
            rows.append(result)
            if i % 10 == 0:
                print(f"{i}/{len(items)} models", flush=True)
    fields = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    fields.update(items=items, rs=RS, grid_phot=bins["phot"], grid_elec=bins["elec"])
    for key, values in fields.items():
        assert np.isfinite(values).all() and np.min(values) >= 0, key
    np.savez_compressed(OUTPUT / "sources.npz", **fields)


if __name__ == "__main__":
    main()
