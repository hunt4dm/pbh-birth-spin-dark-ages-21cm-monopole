"""Finite differences of the no-PBH brightness spectrum on the radio grid."""

import sys
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
from darkhistory.history import tla

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cosmo.gas import line, phys, signal
from lyman.recomb import recomb

COLUMNS = ["ombh2", "omch2", "H0", "YHe"]
H = line.H0_KMS_MPC / 100.0
FID = np.array(
    [line.OMEGA_B * H * H, (line.OMEGA_CB - line.OMEGA_B) * H * H, line.H0_KMS_MPC, line.YHE]
)
STEP = np.array([1.4e-4, 1.0e-3, 4.0, 1.0e-3])
RTOL = 2.0e-11
NU = np.linspace(6.5, 50.5, 881)
RZ = line.NU_HZ / (NU * 1.0e6)
RS = np.r_[np.geomspace(1200.0, RZ[0], 200)[:-1], RZ]


def hubble(rs, *args, **kwargs):
    if np.isscalar(rs):
        return line.hubble(rs - 1.0)
    return np.array([line.hubble(r - 1.0) for r in rs])


@contextmanager
def cosmology(parameters, rtol):
    """Apply the same perturbation to DarkHistory and 21 cm transport, serially."""
    ob, oc, H0, Y = map(float, parameters)
    h2 = (H0 / 100.0) ** 2
    scale = (ob / FID[0]) * ((1 - Y) / (1 - FID[3]))
    nH = phys.nH * scale
    chi = Y / (4 * (1 - Y))
    with ExitStack() as stack:
        stack.enter_context(
            patch.multiple(
                line,
                H0_KMS_MPC=H0,
                OMEGA_B=ob / h2,
                OMEGA_CB=(ob + oc) / h2,
                YHE=Y,
                NH0_M3=line.NH0_M3 * scale,
            )
        )
        stack.enter_context(
            patch.multiple(
                phys,
                nH=nH,
                nHe=chi * nH,
                nB=phys.nB * ob / FID[0],
                nA=nH * (1 + chi),
                chi=chi,
                YHe=Y,
                rho_DM=phys.rho_DM * (oc / FID[1]),
                hubble=hubble,
            )
        )
        if rtol is not None:
            stack.enter_context(patch.object(tla, "odeint", partial(tla.odeint, atol=rtol / 10)))
        yield


def spectrum(parameters, rtol):
    with cosmology(parameters, rtol):
        history = tla.get_history(
            RS,
            injection_rate=0.0,
            f_H_ion=0.0,
            f_H_exc=0.0,
            f_heating=0.0,
            helium_TLA=False,
            reion_switch=False,
            mxstep=10000,
            rtol=1.0e-10 if rtol is None else rtol,
        )
        te, x, he, _ = history[-len(NU) :].T
        t = te / phys.kB
        return signal(RZ, t, x, he, recomb(RZ, t, x, he))


def jacobian(step, rtol):
    return np.column_stack(
        [
            (spectrum(FID + v, rtol) - spectrum(FID - v, rtol)) / (2 * d)
            for v, d in zip(np.diag(step), step, strict=False)
        ]
    )


def main():
    base = spectrum(FID, None)
    J = jacobian(STEP, RTOL)
    fine = jacobian(STEP / 2, RTOL / 4)
    error = np.linalg.norm(fine - J, axis=0) / np.linalg.norm(J, axis=0)
    if not np.isfinite(error).all() or error.max() >= 0.02:
        raise ValueError("Unstable derivatives in the half-step test")
    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    np.savez_compressed(
        output / "response.npz",
        nu_MHz=NU,
        null_K=base,
        J_K=J,
        fid=FID,
        columns=COLUMNS,
        step=STEP,
        J_half_K=fine,
    )


if __name__ == "__main__":
    main()
