"""Slope and sky view factor on an NVIDIA GPU with CuPy."""

import numpy as np

# One thread per cell. For each azimuth the ray is traced in steps of one cell to find the
# highest obstruction angle, which decides all elevations of that azimuth at once.
_SVF_SOURCE = r"""
extern "C" __global__ void svf_kernel(
    const float* dsm, const int rows, const int cols, const float cell, const float zmax,
    const float* sin_az, const float* cos_az, const int n_az,
    const float* tan_el, const float* weight, const int n_el, float* out)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= rows * cols) return;
    const int r = i / cols, c = i % cols;
    const float z0 = dsm[i];
    const float rise = zmax - z0;
    const float tan_low = tan_el[0];
    float svf = 0.0f;
    for (int a = 0; a < n_az; ++a) {
        const float dx = sin_az[a];    // east
        const float dy = -cos_az[a];   // rows grow southwards
        float horizon = -1e30f;
        for (int k = 1;; ++k) {
            const int cc = (int)floorf(c + 0.5f + k * dx);
            const int rr = (int)floorf(r + 0.5f + k * dy);
            if (cc < 0 || cc >= cols || rr < 0 || rr >= rows) break;
            const float d = k * cell;
            const float t = (dsm[rr * cols + cc] - z0) / d;
            if (t > horizon) horizon = t;
            if (rise / d <= fmaxf(horizon, tan_low)) break;
        }
        for (int e = 0; e < n_el; ++e)
            if (horizon <= tan_el[e]) svf += weight[e];
    }
    out[i] = svf;
}
"""

_kernel = None


def _svf_kernel():
    global _kernel
    if _kernel is None:
        import cupy as cp
        _kernel = cp.RawKernel(_SVF_SOURCE, "svf_kernel")
        _kernel.compile()
    return _kernel


def check():
    """None if a GPU can be used, otherwise the reason why not."""
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            return "no CUDA device found"
        _svf_kernel()
    except Exception as e:  # CuPy missing, no driver, NVRTC not found, ...
        return f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"
    return None


def device_name():
    import cupy as cp
    return cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode()


def dsm_slope(dsm, cell):
    """GPU version of sensorsopt.dsm.dsm_slope (same central differences)."""
    import cupy as cp
    dz_dy, dz_dx = cp.gradient(cp.asarray(dsm, dtype=cp.float64), cell)
    return cp.asnumpy(cp.arctan(cp.hypot(dz_dx, dz_dy))).astype(np.float32)


def sky_view_factor(dsm, cell, az, el, weight):
    """GPU version of sensorsopt.svf.sky_view_factor for given sky directions."""
    import cupy as cp
    z = np.asarray(dsm, np.float64)
    z = (z - z.min()).astype(np.float32)  # heights relative to the lowest cell keep float32 precise
    rows, cols = z.shape
    out = cp.empty(rows * cols, cp.float32)
    block = 256
    _svf_kernel()(((rows * cols + block - 1) // block,), (block,), (
        cp.asarray(z), np.int32(rows), np.int32(cols), np.float32(cell), np.float32(z.max()),
        cp.asarray(np.sin(az), cp.float32), cp.asarray(np.cos(az), cp.float32), np.int32(az.size),
        cp.asarray(np.tan(el), cp.float32), cp.asarray(weight, cp.float32), np.int32(el.size),
        out))
    return cp.asnumpy(out).reshape(rows, cols)
