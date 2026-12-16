# PBH spin and the dark-age 21 cm monopole

Numerical calculations for *Probing the birth spin of primordial black holes with the dark-age 21 cm monopole*. The code follows Kerr evaporation, computes the global 21 cm signal and fits the radio foreground. The fixed Schwarzschild comparison uses four times the selected Kerr target's birth abundance.

## Run

Use Python 3.12 with [NumPy](https://numpy.org/) and [SciPy](https://scipy.org/). From the repository root, run

```sh
python -m pip install -r requirements.txt
python run.py
python -m emission.loss
python -m bounds.compute
```

The first calculation uses the supplied spectra. It writes the radio fits, abundance limits and signed residuals to `output/`. For the selected pair, `summary.json` gives **q(0,K) = 3.3490** and **q(S,K) = 0.9322** after foreground fitting. The last two commands recover the mass and spin histories and the photon and CMB bounds.

## Recompute the spectra

See [Reproduction](REPRODUCE.md) for the optional steps using [BlackHawk 3.0](https://blackhawk.hepforge.org/) with [Hazma](https://github.com/LoganAMorrison/Hazma) tables and [DarkHistory 1.1.2](https://github.com/hongwanliu/DarkHistory). The [transfer tables](https://doi.org/10.5281/zenodo.13931543) and [Planck chains](https://irsa.ipac.caltech.edu/data/Planck/release_3/ancillary-data/cosmoparams/COM_CosmoParams_base-plikHM-TTTEEE-lowl-lowE_R3.00.zip) are hosted upstream.

## Software citations

Please cite the relevant software papers when using these calculations. [BibTeX](references.bib)

- **BlackHawk** — A. Arbey and J. Auffinger, Eur. Phys. J. C **79**, 693 (2019) [1905.04268](https://arxiv.org/abs/1905.04268) and **81**, 910 (2021) [2108.02737](https://arxiv.org/abs/2108.02737). M. Calzá, Phys. Dark Univ. **53**, 102406 (2026) [2606.06339](https://arxiv.org/abs/2606.06339). A. Arbey et al., Phys. Dark Univ. **53**, 102407 (2026) [2606.06355](https://arxiv.org/abs/2606.06355).
- **Hazma** — A. Coogan, L. Morrison and S. Profumo, JCAP **01**, 056 (2020) [1907.11846](https://arxiv.org/abs/1907.11846).
- **DarkHistory** — H. Liu, G. W. Ridgway and T. R. Slatyer, Phys. Rev. D **101**, 023530 (2020) [1904.09296](https://arxiv.org/abs/1904.09296). Y. Sun and T. R. Slatyer, Phys. Rev. D **107**, 063541 (2023) [2207.06425](https://arxiv.org/abs/2207.06425).
- **[Isatis](https://doi.org/10.1140/epjc/s10052-022-10199-y)** — J. Auffinger, Eur. Phys. J. C **82**, 384 (2022) [2201.01265](https://arxiv.org/abs/2201.01265).
