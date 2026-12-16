"""Propagate a block of the mass, spin and abundance grid with DarkHistory."""

import argparse
import sys
from pathlib import Path

import numpy as np
from darkhistory import config, main
from darkhistory import physics as phys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cosmo import gas
from lyman import low
from lyman.delayed import delayed
from transfer.backend import EV_PER_G, expansion, memory_mapped_tables

OUT = ROOT / "output"
STEP = 3
REFINE = 0.65


def inputs(name):
    path = OUT / "emission" / name
    if not path.exists():
        path = ROOT / "emission" / name
    print("Input:", path.relative_to(ROOT))
    return path


def grid(block):
    with np.load(inputs("limits.npz")) as data:
        d = dict(data)
    ids = np.arange(len(d["items"]))
    bins = np.searchsorted([15.5, 16.125, 16.875], d["items"][:, 0], side="right")
    sel = ids[bins == block]
    d.update(W=np.eye(len(ids)), sel=sel, F=d["J"][sel, None] * d["ratio"])
    return d


def factors(x, base=None):
    """Interpolate on ionization nodes shared by all models in a mass block."""
    ref = x if base is None else base
    lo, hi = ref.min(), ref.max()
    if hi <= lo * (1.0 + 1.0e-7):
        yield lo, slice(None), 1.0
        return
    if x.min() < lo - 1.0e-12 or x.max() > hi + 1.0e-12:
        raise ValueError("Ionization state outside the reference block")
    n = 1 + max(1, int(np.ceil(np.log(hi / lo) / REFINE)))
    knots = np.geomspace(lo, hi, n)
    j = np.clip(np.searchsorted(knots, x) - 1, 0, n - 2)
    w = (x - knots[j]) / (knots[j + 1] - knots[j])
    if base is not None:
        yield knots[j[0]], slice(None), 1.0 - w[0]
        yield knots[j[0] + 1], slice(None), w[0]
        return
    for i, v in enumerate(knots):
        idx = np.where((j == i) | (j == i - 1))[0]
        if len(idx):
            yield v, idx, np.where(j[idx] == i, 1 - w[idx], w[idx])[:, None]


def propagate(d, baseline=None):
    with np.load(inputs("sources.npz")) as mass:
        np.testing.assert_array_equal(mass["items"], d["items"])
        np.testing.assert_allclose(mass["initial_mass_g"], 10.0 ** d["items"][:, 0], rtol=1.0e-12)
        np.testing.assert_array_equal(mass["initial_spin"], d["items"][:, 1])
        ep = mass["grid_phot"]
        ee = mass["grid_elec"]
        n0 = phys.rho_DM / (mass["initial_mass_g"] * EV_PER_G)
        phot = mass["phot"] * n0[:, None, None] / phys.nB
        elec = mass["elec"] * n0[:, None, None] / phys.nB
        knots = np.log(mass["rs"])
    W = d["W"][d["sel"]]
    f = d["F"].ravel()
    ids = np.arange(len(W)).repeat(d["F"].shape[1])
    memory_mapped_tables()
    bins = config.load_data("binning")
    np.testing.assert_array_equal(bins["elec"], ee)
    np.testing.assert_array_equal(bins["phot"], ep)
    dep = config.load_data("dep_tf")
    ics = config.load_data("ics_tf")
    se, ex, ic = main.get_elec_cooling_data(ee, ep)
    ps = main.pos.weighted_photon_spec(ep)
    ps.switch_spec_type("N")
    ps = ps.N / 2  # The input lepton count includes both charges.

    r0 = 1200.0
    dr = 0.001 * STEP
    rows = []
    r = r0
    while r > 27.5:
        rows.append(r)
        r = np.exp(np.log(r) - dr)
    rs = np.array(rows)
    if not (knots[0] < np.log(rs[-1]) and knots[-1] >= np.log(r0)):
        raise ValueError("Insufficient source redshift coverage")
    if baseline is not None:
        np.testing.assert_array_equal(rs, baseline["rs"])
        ref = baseline["X"][:, 1:]
    dt = dr / phys.hubble(rs)
    n = len(f) + 1  # Column zero follows the no-PBH history.
    X = np.zeros((len(rows), n))
    T, fe, fb, fh, power = (np.zeros_like(X) for _ in range(5))
    Q = np.zeros((*X.shape, 5))
    UV = np.zeros_like(Q)
    xhe = np.array([phys.xHeII_std(r) for r in rows])
    T[0] = phys.Tm_std(r0) / phys.kB
    X[0] = phys.xHII_std(r0)
    high = np.zeros((n - 1, len(ep)))
    p, e = high.copy(), high.copy()
    h = np.zeros((n - 1, 4))

    def mix(a, j, v):
        base = (1 - v) * a[:, j] + v * a[:, j + 1]
        return (W @ base) * dt[k]

    for k, r in enumerate(rs):
        x = X[k, 1:]
        he = xhe[k]
        j = np.searchsorted(knots, np.log(r)) - 1
        v = (np.log(r) - knots[j]) / (knots[j + 1] - knots[j])
        a = mix(phot, j, v)
        b = mix(elec, j, v)
        power[k, 1:] = ((a @ ep + b @ (ee + phys.me))[ids] * f) * (phys.nB / phys.nH) / dt[k]
        high += (a + b.sum(1)[:, None] * ps)[ids] * f[:, None]
        anchors = list(factors(x, None if baseline is None else ref[k]))
        for xi, t, w in anchors:
            it, et, di, dx, dh, _, dc = main.get_elec_cooling_tf(
                ee,
                ep,
                r,
                xi,
                xHeII=he,
                raw_thomson_tf=ics["thomson"],
                raw_rel_tf=ics["rel"],
                raw_engloss_tf=ics["engloss"],
                coll_ion_sec_elec_specs=se,
                coll_exc_sec_elec_specs=ex,
                ics_engloss_data=ic,
            )
            scale = w * f[t, None]
            e[t] += (b @ et.grid_vals)[ids[t]] * scale
            high[t] += (b @ it.grid_vals)[ids[t]] * scale
            h[t] += (b @ np.column_stack([di, dx, dh, dc]))[ids[t]] * (scale / dt[k])
        # Unit power per H returns deposited powers in eV/H/s.
        Q[k, 1:], fe[k, 1:], fb[k, 1:], fh[k, 1:] = low.f(e, p, x, he, r, dt[k], h, phys.nH * r**3)
        UV[k, 1:] = p[:, 149:154]
        if k + 1 == len(rows):
            break
        T[k + 1], X[k + 1] = gas.step(r, rs[k + 1], T[k], X[k], he, Q[k])
        out = np.zeros_like(high)
        p.fill(0)
        e.fill(0)
        h.fill(0)
        for xi, t, w in anchors:
            ht, pt, et, hm, _ = main.get_tf(r, xi, he, 0.001, dep, coarsen_factor=STEP)
            inp = high[t] * w
            out[t] += inp @ ht.grid_vals
            p[t] += inp @ pt.grid_vals
            e[t] += inp @ et.grid_vals
            h[t] += inp @ hm
        high = out
        if k % 100 == 0:
            print(f"{k}/{len(rs)}  1+z = {r:.3f}", flush=True)
    ly = delayed(rs, dt, UV) * phys.lya_eng * (phys.nB / phys.nH)
    d.update(rs=rs, dt=dt, T=T, X=X, xhe=xhe, Q=Q, fe=fe, fb=fb, fh=fh, power=power, ly=ly)
    if not (np.isfinite(Q).all() and np.min(X) > 0 and np.min(T) > 0):
        raise ValueError("Invalid deposition or gas history")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("block", type=int, choices=range(4))
    block = cli.parse_args().block
    data = grid(block)
    with expansion():
        propagate(data)
    (OUT / "transfer").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "transfer" / f"{block}.npz", **data)
