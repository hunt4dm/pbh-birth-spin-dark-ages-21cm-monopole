"""Sufficient 511 keV comparison for the benchmark in PRD 112, 109904(E).
The limit-only comparison for a nonrotating population is log-linear in the
published log coordinates. For rotating sources use the positive linear map
from positron injection to line intensity, and convexity of the one-sided
criterion. A failed sufficient test has no exclusion significance.
"""

import numpy as np
from scipy.integrate import trapezoid


def assess(d, line, pair):
    np.testing.assert_array_equal(pair["nu_MHz"], d["nu_MHz"])
    # Fig. 8, individual charges. The plots have a common energy grid.
    # Where one curve falls below the display, set its contribution to zero.
    E = line["energy"]

    def component(k):
        x, y = line["E" + k], line["positron" + k]
        return np.exp(np.interp(np.log(E), np.log(x), np.log(y), left=-np.inf, right=-np.inf))

    ref = (component("0") * line["s_limit"][2] + component("1") * line["k_limit"][2]) / (2 * 1.0e15)
    sel = ref > 0
    # Today n_PBH/rho_DM = f/M_i, including mass loss.
    n = len(line["mass_ratio_today"])
    assert np.all(d["spin"][n:] < 0.90)
    src = line["positron"] / 10.0 ** d["logM"][:n, None]
    idx = np.flatnonzero(sel)
    assert not np.any(src[:, : idx.min()]) and np.all(np.diff(idx) == 1)
    tail = trapezoid(src[:, idx.max() :], E[idx.max() :], axis=1) / trapezoid(src, E, axis=1)
    r = d["f"][:n] * (src[:, sel] / ref[sel]).max(axis=1)[:, None]
    # The error control is for numerical coverage, not a detection criterion.
    eligible = np.zeros_like(d["f"], dtype=bool)
    eligible[:n] = (r <= 1.0) & (tail[:, None] < 1e-10) & (d["spin"][:n, None] >= 0.90)
    eligible &= d["f"] <= d["eg_halo"][:, None]

    def nonrot(i, f):
        assert d["spin"][i] == 0.0
        x = line["mass_ratio_today"][i]
        lm = d["logM"][i] + np.log10(x)
        assert line["logM"][0] <= lm <= line["logM"][-1]
        bound = 10.0 ** np.interp(lm, line["logM"], np.log10(line["s_limit"]))
        return dict(
            logMi=float(d["logM"][i]),
            f=float(f),
            M0_g=float(10**lm),
            f0=float(f * x),
            f0_511=float(bound),
            f_511=float(bound / x),
            f_EG_halo=float(d["eg_halo"][i]),
        )

    s = np.flatnonzero((d["logM"] == pair["logM"]) & (d["spin"] == 0)).item()
    star = tuple(pair["example_index"])
    i = star[0]
    f = d["f"][star]
    S = nonrot(s, pair["abundance"].item())
    assert S["f"] <= min(S["f_EG_halo"], S["f_511"], d["joint"][s])
    assert S["f"] == 4.0 * f
    assert eligible[star] and d["logM"][i] == pair["logM"]
    info = dict(
        S=S,
        K=dict(
            logMi=float(d["logM"][i]),
            ai=float(d["spin"][i]),
            f=float(f),
            M0_g=float(10 ** d["logM"][i] * line["mass_ratio_today"][i]),
            a0=float(line["spin_today"][i]),
            f0=float(f * line["mass_ratio_today"][i]),
            f_EG_halo=float(d["eg_halo"][i]),
            max_ratio=float(r[star]),
            above_reference_range=float(tail[i]),
        ),
        energy_MeV=E[sel][[0, -1]].tolist(),
    )
    return info, eligible, r
