"""Sky view factor of every grid cell by hemispherical ray casting (Eq. 4)."""

import math

import numpy as np
from numba import njit, prange


def sky_directions(hres=10.0, vres=10.0, mode="relative"):
    """Azimuths and elevations of the bin centres of a 360 x 90 degree hemisphere, and bin weights.

    mode="relative": every direction counts the same, so the SVF is the share of the
    hres x vres directions that see the sky. This is the relative SVF of the paper.
    mode="isotropic": directions are weighted by sin(e) cos(e), the view factor of an
    isotropic sky seen from a horizontal surface, so an open site has SVF 1 and a street
    canyon of height H and width W has cos(atan(2H/W)) in the middle.
    """
    n_az = int(math.ceil(360.0 / hres))
    n_el = int(math.ceil(90.0 / vres))
    az = np.radians((np.arange(n_az) + 0.5) * hres)
    edges = np.radians(np.minimum(np.arange(n_el + 1) * vres, 90.0))
    el = 0.5 * (edges[:-1] + edges[1:])
    if mode == "relative":
        w = np.full(n_el, 1.0 / (n_az * n_el))
    elif mode == "isotropic":
        w = (np.sin(edges[1:]) ** 2 - np.sin(edges[:-1]) ** 2) / n_az
    else:
        raise ValueError(f"unknown SVF mode: {mode}")
    return az, el, w


@njit(parallel=True, cache=True)
def _svf_kernel(dsm, cell, sin_az, cos_az, tan_el, weight):
    rows, cols = dsm.shape
    out = np.empty((rows, cols), np.float32)
    zmax = dsm.max()
    tan_low = tan_el[0]
    for r in prange(rows):
        for c in range(cols):
            z0 = dsm[r, c]
            rise = zmax - z0
            svf = 0.0
            for a in range(sin_az.size):
                dx = sin_az[a]    # east
                dy = -cos_az[a]   # rows grow southwards, so north is -1
                horizon = -1e30   # tangent of the highest obstruction seen so far
                k = 1
                while True:
                    cc = int(math.floor(c + 0.5 + k * dx))
                    rr = int(math.floor(r + 0.5 + k * dy))
                    if cc < 0 or cc >= cols or rr < 0 or rr >= rows:
                        break
                    d = k * cell
                    t = (dsm[rr, cc] - z0) / d
                    if t > horizon:
                        horizon = t
                    # Nothing further away can rise above the current horizon
                    # or above the lowest sky direction.
                    if rise / d <= max(horizon, tan_low):
                        break
                    k += 1
                for e in range(tan_el.size):
                    if horizon <= tan_el[e]:  # the ray at this elevation is not blocked
                        svf += weight[e]
            out[r, c] = svf
    return out


def sky_view_factor(dsm, cell, hres=10.0, vres=10.0, mode="relative", gpu=False):
    """SVF of every cell of a filled DSM (no NaNs). Rays that leave the grid see the sky.

    A ray from the cell's surface in direction (azimuth, elevation) is blocked if the
    surface anywhere along it is higher than the ray. Each azimuth is traced once, in
    steps of one cell, to find the highest obstruction angle, which decides all its
    elevations at once. gpu=True runs the same algorithm on the GPU (CuPy).
    """
    az, el, w = sky_directions(hres, vres, mode)
    if gpu:
        from . import gpu as _gpu
        return _gpu.sky_view_factor(dsm, float(cell), az, el, w)
    return _svf_kernel(np.ascontiguousarray(dsm, dtype=np.float64), float(cell),
                       np.sin(az), np.cos(az), np.tan(el), w)
