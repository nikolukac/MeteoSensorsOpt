"""Command line: DSM GeoTIFF in, sensor positions out."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from . import __version__
from .dsm import load_dsm
from .ga import candidate_mask, optimise
from .svf import sky_view_factor


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="sensorsopt",
        description="Place meteorological sensors on a digital surface model (DSM) "
                    "with a genetic algorithm.")
    p.add_argument("dsm", help="DSM GeoTIFF: one band, heights in metres, north up, square "
                               "cells, projected CRS in metres")
    p.add_argument("-o", "--out", default="output", help="output folder (default: output)")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--classes-tif", default=None,
                   help="optional class raster on the DSM's grid (e.g. ASPRS codes)")
    p.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto",
                   help="where slope and SVF are computed (default: auto, the GPU "
                        "if CuPy can use one)")

    g = p.add_argument_group("sky view factor")
    g.add_argument("--hres", type=float, default=10.0, help="azimuth step in degrees (default: 10)")
    g.add_argument("--vres", type=float, default=10.0, help="elevation step in degrees (default: 10)")
    g.add_argument("--svf-mode", choices=("relative", "isotropic"), default="relative",
                   help="relative: share of free directions, as in the paper (default); "
                        "isotropic: weighted for an isotropic sky over a horizontal surface")

    g = p.add_argument_group("candidate cells")
    g.add_argument("--classes", type=int, nargs="+", default=[2, 3, 6],
                   help="classes where a sensor may stand, used with --classes-tif "
                        "(default: 2 3 6, ASPRS ground, low vegetation, building)")
    g.add_argument("--svf-min", type=float, default=0.85, help="minimum SVF (default: 0.85)")
    g.add_argument("--slope-max", type=float, default=5.0,
                   help="maximum slope in degrees (default: 5)")
    g.add_argument("--boundary", type=float, default=25.0,
                   help="margin along the edges of the DSM in metres (default: 25)")

    g = p.add_argument_group("genetic algorithm")
    g.add_argument("-n", "--sensors", type=int, default=30, help="number of sensors (default: 30)")
    g.add_argument("--population", type=int, default=100, help="population size (default: 100)")
    g.add_argument("--generations", type=int, default=5000, help="generations (default: 5000)")
    g.add_argument("--min-dist", type=float, default=50.0,
                   help="minimum distance between sensors in metres (default: 50)")
    g.add_argument("--dist-ref", type=float, default=None,
                   help="distance that normalises the spacing term (default: the spacing "
                        "of the sensors on a hexagonal lattice over the area)")
    g.add_argument("--weights", type=float, nargs=3, default=[0.4, 0.3, 0.3],
                   metavar=("W_DIST", "W_SVF", "W_SLOPE"),
                   help="fitness weights (default: 0.4 0.3 0.3)")
    g.add_argument("--seed", type=int, default=1, help="random seed (default: 1)")

    g = p.add_argument_group("output")
    g.add_argument("--no-rasters", action="store_true", help="skip the GeoTIFF rasters")
    g.add_argument("--no-figure", action="store_true", help="skip the overview figure")
    return p.parse_args(argv)


def pick_device(choice):
    if choice == "cpu":
        return False, "CPU"
    from . import gpu
    reason = gpu.check()
    if reason is None:
        return True, f"GPU ({gpu.device_name()})"
    if choice == "gpu":
        raise SystemExit(f"Error: no usable GPU ({reason})")
    print(f"No usable GPU ({reason}), using the CPU")
    return False, "CPU"


def write_rasters(out, grid, svf, cand):
    import rasterio

    profile = dict(driver="GTiff", height=grid.shape[0], width=grid.shape[1], count=1,
                   crs=grid.crs, transform=grid.transform, compress="deflate")
    layers = [("slope_deg.tif", np.degrees(grid.slope), "float32", np.nan),
              ("svf.tif", svf, "float32", np.nan),
              ("candidates.tif", cand, "uint8", None)]
    for name, data, dtype, nodata in layers:
        with rasterio.open(out / name, "w", dtype=dtype, nodata=nodata, **profile) as dst:
            dst.write(data.astype(dtype), 1)


def write_sensors(out, grid, rows, cols, svf, nearest):
    x, y = grid.centres(rows, cols)
    lon = lat = None
    epsg = None
    if grid.crs is not None:
        from rasterio.warp import transform
        lon, lat = transform(grid.crs, "EPSG:4326", list(x), list(y))
        epsg = grid.crs.to_epsg()

    def cls_of(r, c):
        return "" if grid.cls is None else int(grid.cls[r, c])

    with open(out / "sensors.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "x", "y", "z", "lon", "lat", "class", "svf", "slope_deg", "nearest_m"])
        for i, (r, c) in enumerate(zip(rows, cols)):
            w.writerow([i + 1, f"{x[i]:.2f}", f"{y[i]:.2f}", f"{grid.dsm[r, c]:.2f}",
                        "" if lon is None else f"{lon[i]:.7f}",
                        "" if lat is None else f"{lat[i]:.7f}",
                        cls_of(r, c), f"{svf[r, c]:.3f}",
                        f"{np.degrees(grid.slope[r, c]):.2f}", f"{nearest[i]:.1f}"])

    features = [{"type": "Feature", "id": i + 1,
                 "geometry": {"type": "Point",
                              "coordinates": [round(float(x[i]), 2), round(float(y[i]), 2),
                                              round(float(grid.dsm[r, c]), 2)]},
                 "properties": {"id": i + 1, "class": cls_of(r, c),
                                "svf": round(float(svf[r, c]), 3),
                                "slope_deg": round(float(np.degrees(grid.slope[r, c])), 2)}}
                for i, (r, c) in enumerate(zip(rows, cols))]
    collection = {"type": "FeatureCollection", "features": features}
    if epsg is not None:
        collection["crs"] = {"type": "name",
                             "properties": {"name": f"urn:ogc:def:crs:EPSG::{epsg}"}}
    (out / "sensors.geojson").write_text(json.dumps(collection, indent=1))


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    use_gpu, device = pick_device(a.device)
    timings = {}

    t = time.perf_counter()
    grid = load_dsm(a.dsm, a.classes_tif, gpu=use_gpu)
    timings["dsm_slope_s"] = time.perf_counter() - t
    rows, cols = grid.shape
    print(f"DSM {cols} x {rows} cells of {grid.cell} m, {np.count_nonzero(grid.valid):,} with data"
          + ("" if grid.cls is not None else ", no classes"))
    print(f"Read the DSM, slope on the {device} ({timings['dsm_slope_s']:.2f} s)")

    t = time.perf_counter()
    svf = sky_view_factor(grid.filled_dsm(), grid.cell, a.hres, a.vres, a.svf_mode, gpu=use_gpu)
    svf[~grid.valid] = np.nan
    timings["svf_s"] = time.perf_counter() - t
    print(f"Sky view factor, {int(np.ceil(360 / a.hres))} x {int(np.ceil(90 / a.vres))} "
          f"directions, on the {device} ({timings['svf_s']:.2f} s)")

    cand = candidate_mask(grid, svf, a.classes, a.svf_min, a.slope_max, a.boundary)
    cr, cc = np.nonzero(cand)
    cx, cy = grid.centres(cr, cc)
    print(f"Candidate cells: {cr.size:,}")

    # Area the sensors should cover: cells with data inside the edge margin.
    b = int(np.ceil(a.boundary / grid.cell))
    area = np.count_nonzero(grid.valid[b:rows - b, b:cols - b]) * grid.cell ** 2

    t = time.perf_counter()
    try:
        res = optimise(cx, cy, svf[cr, cc], grid.slope[cr, cc], a.sensors, a.population,
                       a.generations, a.min_dist, a.dist_ref, a.weights, a.seed,
                       svf_min=a.svf_min, slope_max=np.radians(a.slope_max), area=area)
    except (RuntimeError, ValueError) as e:
        raise SystemExit(f"Error: {e}")
    timings["ga_s"] = time.perf_counter() - t
    print(f"GA: {a.sensors} sensors, population {a.population}, {a.generations} generations, "
          f"D_ref {res.dist_ref:.1f} m ({timings['ga_s']:.2f} s)")
    if res.dist_ref <= a.min_dist:
        print("Note: D_ref is not above --min-dist, so the spacing term is 1 for every "
              "layout; use fewer sensors or a smaller --min-dist")
    print(f"Best fitness {res.fitness:.4f} (D_avg {res.d_avg:.3f}, SVF_avg {res.svf_avg:.3f}, "
          f"slope_avg {np.degrees(res.slope_avg):.2f} deg); nearest neighbour "
          f"{res.nearest.min():.1f}-{res.nearest.max():.1f} m, mean {res.nearest.mean():.1f} m")

    sr, sc = cr[res.index], cc[res.index]
    write_sensors(out, grid, sr, sc, svf, res.nearest)
    np.savetxt(out / "ga_history.csv", np.column_stack([np.arange(res.history.size), res.history]),
               fmt=["%d", "%.6f"], delimiter=",", header="generation,best_fitness", comments="")
    if not a.no_rasters:
        write_rasters(out, grid, svf, cand)
    if not a.no_figure:
        from .plot import overview
        overview(out / "overview.png", grid, svf, cand, (sr, sc),
                 f"(e) {a.sensors} sensors (red) on {cr.size:,} candidate cells (grey)")

    summary = {"dsm": str(a.dsm), "classes_tif": a.classes_tif, "device": device,
               "parameters": {k: v for k, v in vars(a).items()
                              if k not in ("dsm", "classes_tif", "out", "device")},
               "grid": {"cols": cols, "rows": rows, "cell_m": grid.cell,
                        "crs_epsg": grid.crs.to_epsg() if grid.crs is not None else None},
               "candidates": int(cr.size), "area_m2": float(area),
               "result": {"fitness": res.fitness, "dist_ref_m": res.dist_ref,
                          "d_avg": res.d_avg, "svf_avg": res.svf_avg,
                          "slope_avg_deg": float(np.degrees(res.slope_avg)),
                          "nearest_min_m": float(res.nearest.min()),
                          "nearest_mean_m": float(res.nearest.mean())},
               "timings_s": {k: round(v, 3) for k, v in timings.items()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out}")
