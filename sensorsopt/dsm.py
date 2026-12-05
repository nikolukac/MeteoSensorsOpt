"""DSM GeoTIFF input, and the slope computed from the DSM."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt


@dataclass
class Grid:
    """A north-up raster with square cells. Row 0 is the northern edge."""

    dsm: np.ndarray             # surface height [m], NaN where the DSM has no data
    slope: np.ndarray           # [rad], 0 = flat, NaN where the DSM has no data
    cls: Optional[np.ndarray]   # class per cell (e.g. ASPRS codes), or None
    transform: object           # rasterio Affine of the DSM
    crs: object                 # rasterio CRS of the DSM, or None

    @property
    def shape(self):
        return self.dsm.shape

    @property
    def cell(self):
        return float(self.transform.a)

    @property
    def valid(self):
        return ~np.isnan(self.dsm)

    def centres(self, rows, cols):
        """Map coordinates of cell centres."""
        x0, y0 = self.transform.c, self.transform.f
        return (x0 + (np.asarray(cols) + 0.5) * self.cell,
                y0 - (np.asarray(rows) + 0.5) * self.cell)

    def filled_dsm(self):
        """DSM with cells without data set to the height of the nearest cell with data."""
        return fill_nodata(self.dsm)


def fill_nodata(dsm):
    empty = np.isnan(dsm)
    if not empty.any():
        return dsm
    if empty.all():
        raise ValueError("the DSM has no data")
    nearest = distance_transform_edt(empty, return_distances=False, return_indices=True)
    return dsm[tuple(nearest)]


def dsm_slope(dsm, cell, gpu=False):
    """Slope [rad] from central differences of the DSM, one-sided at the edges.

    The slope is atan(|grad z|), with dz/dx along the columns and dz/dy along the rows.
    gpu=True computes it with CuPy.
    """
    if gpu:
        from . import gpu as _gpu
        return _gpu.dsm_slope(dsm, cell)
    dz_dy, dz_dx = np.gradient(np.asarray(dsm, np.float64), cell)
    return np.arctan(np.hypot(dz_dx, dz_dy)).astype(np.float32)


def load_dsm(path, classes_path=None, gpu=False):
    """Read a single-band DSM GeoTIFF (heights in metres, projected CRS in metres).

    `classes_path` is an optional class raster on the same grid. The slope is computed
    from the DSM (on the GPU if gpu=True), with cells without data filled from their
    nearest neighbour and then set to NaN again.
    """
    with rasterio.open(path) as src:
        t = src.transform
        if t.b != 0 or t.d != 0 or t.e >= 0 or not np.isclose(t.a, -t.e):
            raise ValueError(f"{path}: a north-up DSM with square cells is needed")
        if src.crs is not None and src.crs.is_geographic:
            raise ValueError(f"{path}: the DSM must be in a projected CRS in metres")
        dsm = src.read(1, masked=True).astype(np.float32).filled(np.nan)
        crs = src.crs

    cls = None
    if classes_path:
        with rasterio.open(classes_path) as src:
            if src.shape != dsm.shape or not src.transform.almost_equals(t):
                raise ValueError(f"{classes_path}: the class raster must be on the DSM's grid")
            cls = src.read(1)

    slope = dsm_slope(fill_nodata(dsm), float(t.a), gpu=gpu)
    slope[np.isnan(dsm)] = np.nan
    return Grid(dsm, slope, cls, t, crs)
