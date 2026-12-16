# Rebuilding the numerical inputs

Run from the repository root in a fresh checkout. Each stage writes to `output/`. The short commands in the [README](README.md) work without the large external data sets.

## 1. Emission and abundance bounds

Set `BLACKHAWK_DIR` to an unpacked [BlackHawk 3.0](https://blackhawk.hepforge.org/) source directory. Use a C99 compiler and Make. The decay spectra use the Hazma tables distributed with BlackHawk.

```sh
make -C "$BLACKHAWK_DIR" BlackHawk_inst
python -m emission.build
python -m bounds.epochs
python -m bounds.compute --epochs output/epochs.npz
```

The source and photon integrations use different redshift grids and the same mass and spin evolution. The interface builds a local executable with a replacement high-frequency scalar tail at spin 0.966402. To verify the supplied radial and loss tables independently, run `python -m emission.scalar` and `python -m emission.loss --rebuild`.

The CMB projection uses the [143 GHz principal components](https://arxiv.org/src/2408.13305v1/anc/pc_planck1band_aboveion.txt) of [Xu, Qin and Slatyer](https://doi.org/10.1103/PhysRevD.110.123529). The diffuse photon bins come from [Isatis](https://doi.org/10.1140/epjc/s10052-022-10199-y) in BlackHawk. The 511 keV comparison uses [De la Torre Luque, Koechler and Balaji](https://doi.org/10.1103/PhysRevD.110.123022) and their [erratum](https://doi.org/10.1103/msry-jczm). To extract the corrected limits and positron spectra again, run `python -m fit.extract 2406.11949v2.pdf` on the [v2 PDF](https://arxiv.org/pdf/2406.11949v2).

## 2. Thermal histories and radio spectra

Use [DarkHistory](https://pypi.org/project/darkhistory/1.1.2.20250616/) with the [full HDF5 data](https://doi.org/10.5281/zenodo.13931543). Set `DH_DATA_DIR` to the extracted directory containing `binning.h5`. The calculation uses tabulated transfer functions. The four blocks cover the full grid of 230 mass–spin pairs and 17 birth abundances.

```sh
python -m pip install -r requirements-thermal.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python response/jacobian.py
for block in 0 1 2 3; do python transfer/run.py "$block" || break; done
python radio/spectra.py
python transfer/single.py
python run.py --recomputed
```

This stage can also start from the supplied `emission/` tables. Regenerated tables in `output/emission/` take precedence. To rebuild the cosmological covariance as well, run `python response/planck.py COM_CosmoParams_base-plikHM-TTTEEE-lowl-lowE_R3.00.zip` on the [Planck 2018 archive](https://irsa.ipac.caltech.edu/data/Planck/release_3/ancillary-data/cosmoparams/COM_CosmoParams_base-plikHM-TTTEEE-lowl-lowE_R3.00.zip) before the final fit. The prior uses the lensing and BAO chains from [Planck 2018 VI](https://doi.org/10.1051/0004-6361/201833910).

## Outputs

| File in `output/` | Contents |
| --- | --- |
| `reference.npz`, `limits.csv` | Transmitted temperatures and fitted residuals in K, fixed-foreground limits at 10–45 MHz |
| `emission/trajectories.npz`, `photons.npz` | Mass in g and spin versus 1 + z, evolving and frozen photon limits |
| `distances.csv`, `summary.json` | Grid distances, Galactic checks and the common-mass example |
| `spin_test.npz` | 7–50 MHz fits, temperatures in K, residuals in thermal-noise units and heating in units of 10⁻¹⁸ eV per H per second |

The abundance denotes the present dark matter fraction for conserved birth mass. The present mass enters the 511 keV limit. Failure of the sufficient positron test alone does not establish exclusion.
