"""BlackHawk 3.0 interface for Kerr spectra with the low-energy Hazma tables."""

import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .loss import HERE, MGEV, OUTPUT, G

DIRECT = OUTPUT / "BlackHawk_inst_direct.x"


def installation():
    if not os.environ.get("BLACKHAWK_DIR"):
        raise RuntimeError("Set BLACKHAWK_DIR to the BlackHawk 3.0 installation.")
    return Path(os.environ["BLACKHAWK_DIR"]).expanduser().resolve()


def compile_tail():
    """Substitute the scalar tail at a=0.966402 in a temporary copy of primary.c."""
    bh = installation()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table = np.loadtxt(HERE / "wave.csv", delimiter=",", skiprows=1)
    xx = ",".join(format(x, ".16g") for x in table[:, 0])
    yy = ",".join(format(x, ".16g") for x in np.log(table[:, 1]))
    callback = """
static double scalar_tail(double x){
    static const double xx[] = {XX}, ly[] = {YY};
    const int n=sizeof(xx)/sizeof(xx[0]);
    if(x<xx[0] || x>xx[n-1]){fprintf(stderr,"Wave table used out of range at x=%g\\n",x); exit(98);}
    int j=1; while(j<n-1 && xx[j]<x) ++j;
    double u=(x-xx[j-1])/(xx[j]-xx[j-1]);
    return exp((1-u)*ly[j-1]+u*ly[j]);
}
""".replace("XX", xx).replace("YY", yy)
    src = (bh / "src/primary.c").read_text()
    header = '#include "include.h"'
    row = r"(?m)^\s*fit1=dof\[particle_index\]\*pow\(10\.,a1\*\(2\.\*M\*E\*G\).*;$"
    if src.count(header) != 1 or len(re.findall(row, src)) != 1:
        raise ValueError("Expected the BlackHawk 3.0 scalar fit.")
    src = src.replace(header, header + "\n" + callback)
    src = re.sub(
        row,
        lambda m: (
            m[0]
            + """
            if(type==0 && fabs(gamma_param[counter_param-1]-.966402)<5.e-7)
                fit0=dof[particle_index]*scalar_tail(x)/(2*pi);
            if(type==0 && fabs(gamma_param[counter_param]-.966402)<5.e-7)
                fit1=dof[particle_index]*scalar_tail(x)/(2*pi);
"""
        ),
        src,
    )
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        code = Path(tmp) / "primary_single_row.c"
        code.write_text(src)
        exe = Path(tmp) / DIRECT.name
        subprocess.run(
            [
                os.getenv("CC", "cc"),
                "-O3",
                "-I",
                bh / "src",
                bh / "BlackHawk_inst.c",
                code,
                bh / "src/libblackhawk.a",
                "-lm",
                "-o",
                exe,
            ],
            check=True,
        )
        exe.replace(DIRECT)
    return DIRECT


def native(workdir, name, m, a, vertices=2001, cap=3.0):
    """Generate an instantaneous spectrum at mass m in grams and dimensionless spin a."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name):
        raise ValueError("Invalid BlackHawk output name.")
    bh = installation()
    work = Path(workdir)
    if not (work / "src").exists():
        (work / "src").symlink_to(bh / "src", target_is_directory=True)
    (work / "results").mkdir(exist_ok=True)
    special = 0.951671 <= a <= 0.976643
    high = min(3.0, cap * 1.0e15 / m) if special else 3.0
    if special and 2 * G * MGEV * m * high > 24.0:
        raise ValueError("Energy outside the resolved scalar tail.")
    card = (bh / "parameters.txt").read_text()
    values = dict(
        destination_folder=name,
        full_output=0,
        interpolation_method=2,
        metric=0,
        BH_number=1,
        Mmin=m,
        Mmax=m,
        param_number=1,
        amin=a,
        amax=a,
        spectrum_choice=0,
        spectrum_choice_param=0,
        E_number=vertices,
        Emin=1.0e-6,
        Emax=high,
        grav=1,
        add_DM=0,
        primary_only=0,
        hadronization_choice=3,
    )
    for key, value in values.items():
        card, count = re.subn(
            rf"(?m)^({key}\s*=\s*)\S+", lambda s, val=value: s[1] + str(val), card
        )
        if count != 1:
            raise ValueError(f"Invalid card parameter {key}")
    (work / "card.txt").write_text(card)
    exe = DIRECT if special else bh / "BlackHawk_inst.x"
    run = subprocess.run(
        [exe, "card.txt"],
        cwd=work,
        capture_output=True,
        check=False,
        stdin=subprocess.DEVNULL,
        timeout=90,
    )
    folder = work / "results" / name
    # BlackHawk 3.0 returns 1 on successful completion.
    if (
        run.returncode != 1
        or b"END OF EXECUTION" not in run.stdout
        or not (folder / "instantaneous_secondary_spectra.txt").is_file()
    ):
        raise RuntimeError((run.returncode, run.stdout[-1500:], run.stderr))
    return folder
