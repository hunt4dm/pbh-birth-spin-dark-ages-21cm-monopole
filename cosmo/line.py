"""Expansion history and H-H, e-H and p-H collision rates in cgs units."""

import math

T0 = 2.7255
H0_KMS_MPC = 67.66
OMEGA_B = 0.04897
OMEGA_CB = 0.30966
YHE = 0.245
NEFF = 3.046
MNU_EV = 0.06
G = 6.67430e-11
K_B = 1.380649e-23
C = 299792458.0
M_PROTON = 1.67262192369e-27
MPC = 3.085677581491367e22
NU_HZ = 1420.40575177e6
A10 = 2.85e-15
TSTAR = 6.62607015e-34 * NU_HZ / K_B
NH0_M3 = (1 - YHE) * OMEGA_B * 3 * (H0_KMS_MPC * 1e3 / MPC) ** 2 / (8 * math.pi * G * M_PROTON)


def _massive_neutrino_term(rs):
    tnu = T0 * (4 / 11) ** (1 / 3)
    y = MNU_EV / (8.617343e-5 * tnu * rs)
    f = 0.0457584 * y**3.47446
    return (1 + f * (0.317322 * y + 2.05298 / y)) / (1 + f) * 3.45e-8 * tnu**4 * 5.6822 * 2


def hubble(z):
    """Standalone HYREC-2 background, s^-1, flat LCDM with one massive neutrino."""
    rs = 1 + z
    h2 = (H0_KMS_MPC / 100) ** 2
    orh2 = 4.48162687719e-7 * T0**4 * (1 + 0.227107317660239 * (NEFF - 1))
    olh2 = (1 - OMEGA_CB) * h2 - orh2 - _massive_neutrino_term(1)
    return 3.2407792896393e-18 * math.sqrt(
        OMEGA_CB * h2 * rs**3 + olh2 + (orh2 + _massive_neutrino_term(rs)) * rs**4
    )


class LogRate:
    def __init__(self, temperature, coefficients, unit):
        self.x = [math.log(t) for t in temperature]
        self.y = [math.log(k * unit) for k in coefficients]


# H-H rates from Zygelman and high-temperature extension tabulated in
# Furlanetto, Oh & Briggs (2006); e-H/p-H: Furlanetto & Furlanetto Tables 1.
HH = LogRate(
    [
        1,
        2,
        4,
        6,
        8,
        10,
        15,
        20,
        25,
        30,
        40,
        50,
        60,
        70,
        80,
        90,
        100,
        200,
        300,
        500,
        700,
        1000,
        2000,
        3000,
        5000,
        7000,
        10000,
    ],
    [
        0.00138,
        0.00143,
        0.00271,
        0.00660,
        0.0147,
        0.0288,
        0.0910,
        0.178,
        0.273,
        0.367,
        0.538,
        0.686,
        0.814,
        0.925,
        1.02,
        1.11,
        1.19,
        1.75,
        2.09,
        2.56,
        2.91,
        3.31,
        4.27,
        4.97,
        6.03,
        6.87,
        7.87,
    ],
    1e-10,
)
TEMPS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 3000, 5000, 7000, 10000, 15000, 20000]
EH = LogRate(
    TEMPS,
    [
        0.239,
        0.337,
        0.530,
        0.746,
        1.05,
        1.63,
        2.26,
        3.11,
        4.59,
        5.92,
        7.15,
        7.71,
        8.17,
        8.32,
        8.37,
        8.29,
        8.11,
    ],
    1e-9,
)
PH = LogRate(
    TEMPS,
    [
        0.4028,
        0.4517,
        0.4301,
        0.3699,
        0.3172,
        0.3047,
        0.3379,
        0.4043,
        0.5471,
        0.7051,
        0.9167,
        1.070,
        1.301,
        1.480,
        1.695,
        1.975,
        2.201,
    ],
    1e-9,
)
