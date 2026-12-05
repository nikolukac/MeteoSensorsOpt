"""Checks on synthetic data. Run with: python -m unittest discover tests"""

import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from sensorsopt import candidate_mask, dsm_slope, load_dsm, optimise, sky_view_factor
from sensorsopt import gpu

GPU = gpu.check() is None
ROOT = Path(__file__).resolve().parents[1]


def tilted_plane(slope_deg, aspect_deg, n=40, cell=0.5):
    """DSM of a plane that faces `aspect_deg` (0 north, 90 east) with the given slope."""
    rows, cols = np.mgrid[0:n, 0:n]
    east, north = cols * cell, -rows * cell
    a = math.radians(aspect_deg)
    return -(east * math.sin(a) + north * math.cos(a)) * math.tan(math.radians(slope_deg))


def write_tif(path, data, dtype, nodata, cell=0.5):
    with rasterio.open(path, "w", driver="GTiff", height=data.shape[0], width=data.shape[1],
                       count=1, dtype=dtype, nodata=nodata, crs="EPSG:3794",
                       transform=from_origin(500000, 150000, cell, cell)) as dst:
        dst.write(data.astype(dtype), 1)


class TestSlope(unittest.TestCase):
    def check(self, gpu_on):
        for s, a in ((30, 0), (30, 90), (10, 180), (20, 270), (15, 45)):
            slope = dsm_slope(tilted_plane(s, a), 0.5, gpu=gpu_on)
            self.assertTrue(np.allclose(np.degrees(slope), s, atol=1e-3))

    def test_cpu(self):
        self.check(False)

    @unittest.skipUnless(GPU, "no usable GPU")
    def test_gpu(self):
        self.check(True)


class TestDSMFile(unittest.TestCase):
    def test_nodata_and_classes(self):
        dsm = np.full((60, 60), 300.0)
        dsm[10:20, 10:20] = np.nan
        cls = np.full((60, 60), 2, np.uint8)
        cls[30:, :] = 6
        with tempfile.TemporaryDirectory() as d:
            write_tif(Path(d) / "dsm.tif", dsm, "float32", np.nan)
            write_tif(Path(d) / "cls.tif", cls, "uint8", 0)
            g = load_dsm(Path(d) / "dsm.tif", Path(d) / "cls.tif")
            self.assertEqual(g.cell, 0.5)
            self.assertEqual(int((~g.valid).sum()), 100)
            self.assertTrue(np.isnan(g.slope[15, 15]))
            self.assertEqual(float(np.nanmax(g.slope)), 0.0)  # the filled DSM stays flat
            svf = sky_view_factor(g.filled_dsm(), g.cell)
            cand = candidate_mask(g, svf, classes=(6,), boundary=1.0)
            self.assertFalse(cand[:30].any())
            self.assertTrue(cand[30:58, 2:58].all())
            write_tif(Path(d) / "small.tif", cls[:50], "uint8", 0)
            with self.assertRaises(ValueError):
                load_dsm(Path(d) / "dsm.tif", Path(d) / "small.tif")


class TestSVF(unittest.TestCase):
    def test_open_surface(self):
        dsm = np.zeros((60, 60))
        for mode in ("relative", "isotropic"):
            self.assertTrue(np.allclose(sky_view_factor(dsm, 0.5, mode=mode), 1.0))

    def test_street_canyon(self):
        # Long canyon along north-south with walls of H = 10 m; the plateau beyond the
        # walls is at the same height. In the middle of the floor, an isotropic sky gives
        # SVF = cos(atan(H / half_width)).
        cell, h = 0.5, 10.0
        dsm = np.full((4000, 101), h)
        dsm[:, 30:71] = 0.0  # floor cells 30..70
        svf = sky_view_factor(dsm, cell, hres=1.0, vres=1.0, mode="isotropic")
        half_width = (71 - 50.5) * cell  # from the middle of cell 50 to the wall face
        expected = math.cos(math.atan(h / half_width))
        self.assertAlmostEqual(float(svf[2000, 50]), expected, delta=0.015)

    @unittest.skipUnless(GPU, "no usable GPU")
    def test_gpu_matches_cpu(self):
        rng = np.random.default_rng(1)
        dsm = 280.0 + rng.random((300, 300)) * 0.3  # rough ground
        for _ in range(60):  # blocks of buildings
            r, c = rng.integers(0, 280, 2)
            dsm[r:r + rng.integers(5, 20), c:c + rng.integers(5, 20)] += rng.uniform(3, 30)
        for mode in ("relative", "isotropic"):
            cpu = sky_view_factor(dsm, 0.5, mode=mode)
            gpu_svf = sky_view_factor(dsm, 0.5, mode=mode, gpu=True)
            diff = np.abs(cpu - gpu_svf)
            self.assertLess(float(np.mean(diff > 1e-5)), 0.001)  # float32 ties only
            self.assertLess(float(diff.max()), 0.02)


class TestGA(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        u, v = np.meshgrid(np.arange(0, 200, 2.0), np.arange(0, 200, 2.0))
        self.cx, self.cy = u.ravel(), v.ravel()
        self.svf = rng.choice([0.9, 1.0], size=self.cx.size)
        self.slope = np.zeros(self.cx.size)

    def run_ga(self, **kw):
        args = dict(n_sensors=10, population=40, generations=200, min_dist=40.0, seed=3)
        args.update(kw)
        return optimise(self.cx, self.cy, self.svf, self.slope, **args)

    def test_spacing_is_kept(self):
        res = self.run_ga()
        self.assertEqual(len(set(res.index.tolist())), 10)
        self.assertGreaterEqual(res.nearest.min(), 40.0)
        self.assertLessEqual(res.d_avg, 1.0)
        self.assertTrue(0.0 <= res.fitness <= 1.0)

    def test_prefers_open_sites(self):
        res = self.run_ga()
        self.assertGreater(res.svf_avg, 0.98)
        self.assertTrue(np.all(np.diff(res.history) >= 0))  # elitism: never worse

    def test_same_seed_same_result(self):
        self.assertTrue(np.array_equal(self.run_ga().index, self.run_ga().index))

    def test_hexagonal_reference_spreads_further(self):
        hexa = self.run_ga(generations=400, area=200.0 * 200.0)
        self.assertAlmostEqual(hexa.dist_ref, math.sqrt(2 * 40000 / (math.sqrt(3) * 10)))
        at_dmin = self.run_ga(generations=400, dist_ref=40.0)  # D_ref = D_min: no spreading
        self.assertAlmostEqual(at_dmin.d_avg, 1.0)
        self.assertGreater(hexa.nearest.mean(), at_dmin.nearest.mean() + 5.0)

    def test_impossible_spacing(self):
        with self.assertRaises(RuntimeError):
            self.run_ga(n_sensors=50, min_dist=100.0)


class TestLidarToDsm(unittest.TestCase):
    @unittest.skipUnless(__import__("importlib").util.find_spec("laspy"), "laspy not installed")
    def test_highest_point_and_its_class(self):
        import laspy
        pts = np.array([  # x, y, z, class
            [0.10, 0.90, 5.0, 2], [0.20, 0.70, 9.0, 6],  # same cell: the building point wins
            [0.70, 0.80, 1.0, 2],
            [0.80, 0.60, 50.0, 7],                         # noise, ignored
            [0.30, 0.20, 3.0, 3],
        ])
        with tempfile.TemporaryDirectory() as d:
            header = laspy.LasHeader(point_format=6, version="1.4")
            header.scales = [0.01, 0.01, 0.01]
            header.offsets = [0.0, 0.0, 0.0]
            las = laspy.LasData(header)
            las.x, las.y, las.z = pts[:, 0], pts[:, 1], pts[:, 2]
            las.classification = pts[:, 3].astype(np.uint8)
            las.write(Path(d) / "t.las")
            subprocess.run([sys.executable, str(ROOT / "tools" / "lidar_to_dsm.py"),
                            str(Path(d) / "t.las"), "-o", d, "--epsg", "3794",
                            "--bbox", "0", "0", "1", "1"], check=True, capture_output=True)
            with rasterio.open(Path(d) / "dsm.tif") as s:
                dsm = s.read(1)
                self.assertEqual(s.crs.to_epsg(), 3794)
            with rasterio.open(Path(d) / "classes.tif") as s:
                cls = s.read(1)
        self.assertEqual(dsm.shape, (2, 2))
        self.assertAlmostEqual(float(dsm[0, 0]), 9.0, places=4)
        self.assertEqual(int(cls[0, 0]), 6)
        self.assertAlmostEqual(float(dsm[0, 1]), 1.0, places=4)  # the noise point is gone
        self.assertAlmostEqual(float(dsm[1, 0]), 3.0, places=4)
        self.assertEqual(int(cls[1, 0]), 3)
        self.assertTrue(np.isnan(dsm[1, 1]))
        self.assertEqual(int(cls[1, 1]), 0)


if __name__ == "__main__":
    unittest.main()
