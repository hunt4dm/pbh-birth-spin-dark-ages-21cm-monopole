"""Read the DarkHistory transfer matrices and use the shared expansion history."""

from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np
from darkhistory import config
from darkhistory import physics as phys

from cosmo.line import hubble

EV_PER_G = 299792458.0**2 / (1.602176634e-19 * 1e3)


def matched_hubble(rs, *args, **kwargs):
    if np.isscalar(rs):
        return hubble(rs - 1.0)
    return np.vectorize(hubble, otypes=[float])(np.asarray(rs) - 1.0)


@contextmanager
def expansion():
    native = phys.hubble
    try:
        phys.hubble = matched_hubble
        yield
    finally:
        phys.hubble = native


def memory_mapped_tables():
    """Retain upstream interpolation. Back large contiguous datasets by read-only mmap."""
    original = config.load_h5_dict

    def reader(path):
        if Path(path).stem not in ("highengphot", "lowengphot", "lowengelec"):
            return original(path)
        with h5py.File(path, "r") as f:
            data = {}
            for key, item in f.items():
                if key.startswith("grid_vals"):
                    if item.chunks or item.compression or item.id.get_offset() is None:
                        raise ValueError("HDF5 layout incompatible with contiguous array mapping.")
                    data[key] = np.memmap(
                        path,
                        mode="r",
                        dtype=item.dtype,
                        offset=item.id.get_offset(),
                        shape=item.shape,
                    )
                    np.testing.assert_equal(
                        data[key].flat[13], item[(0,) * (item.ndim - 1) + (13,)]
                    )
                else:
                    data[key] = item[()]
            return data

    config.load_h5_dict = reader
