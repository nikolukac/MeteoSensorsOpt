"""Make a DSM and a class raster (GeoTIFF) from classified LiDAR point clouds (LAS or LAZ).

Every cell takes the height of its highest point (dsm.tif, no data where a cell has no
points) and that point's class (classes.tif, 0 where a cell has no points). Noise points
(ASPRS classes 7 and 18) and withheld points are ignored.

    python tools/lidar_to_dsm.py tile1.laz [tile2.laz ...] -o <folder> [--cell 0.5]
                                 [--bbox XMIN YMIN XMAX YMAX] [--epsg CODE]

Needs laspy with a LAZ backend: pip install "laspy[lazrs]" (and pyproj to read the CRS
of the point clouds; otherwise give --epsg).
"""

import argparse
import math
from pathlib import Path

import laspy
import numpy as np
import rasterio
from rasterio.transform import from_origin

NOISE = (7, 18)


def main():
    p = argparse.ArgumentParser(description="DSM and class GeoTIFFs from LAS/LAZ point clouds")
    p.add_argument("inputs", nargs="+", help="LAS or LAZ files")
    p.add_argument("-o", "--out", default=".", help="output folder (default: current)")
    p.add_argument("--cell", type=float, default=0.5, help="cell size in metres (default: 0.5)")
    p.add_argument("--bbox", type=float, nargs=4, metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                   help="area to keep (default: all points)")
    p.add_argument("--epsg", type=int, help="CRS of the output (default: from the first file)")
    a = p.parse_args()

    if a.bbox:
        xmin, ymin, xmax, ymax = a.bbox
    else:
        heads = []
        for f in a.inputs:
            with laspy.open(f) as r:
                heads.append(r.header)
        xmin, ymin = (min(h.mins[i] for h in heads) for i in (0, 1))
        xmax, ymax = (max(h.maxs[i] for h in heads) for i in (0, 1))
    cell = a.cell
    x0 = math.floor(xmin / cell) * cell
    ys = math.floor(ymin / cell) * cell  # southern edge
    ncols = max(1, math.ceil((xmax - x0) / cell))
    nrows = max(1, math.ceil((ymax - ys) / cell))
    dsm = np.full(nrows * ncols, np.nan)
    cls = np.zeros(nrows * ncols, np.uint8)

    for f in a.inputs:
        with laspy.open(f) as r:
            for pts in r.chunk_iterator(5_000_000):
                x, y, z = np.asarray(pts.x), np.asarray(pts.y), np.asarray(pts.z)
                c = np.asarray(pts.classification, np.uint8)
                keep = ~np.isin(c, NOISE)
                if "withheld" in pts.point_format.dimension_names:
                    keep &= ~np.asarray(pts.withheld, bool)
                if a.bbox:
                    keep &= (x >= xmin) & (x < xmax) & (y >= ymin) & (y < ymax)
                x, y, z, c = x[keep], y[keep], z[keep], c[keep]
                col = np.clip(((x - x0) // cell).astype(np.int64), 0, ncols - 1)
                row = nrows - 1 - np.clip(((y - ys) // cell).astype(np.int64), 0, nrows - 1)
                idx = row * ncols + col
                # Highest point per cell in this chunk, then keep it if it is the highest so far.
                order = np.lexsort((z, idx))
                top = order[np.r_[np.nonzero(np.diff(idx[order]))[0], order.size - 1]] \
                    if order.size else order
                cells = idx[top]
                higher = ~(dsm[cells] >= z[top])  # also true where the cell is still empty
                dsm[cells[higher]] = z[top][higher]
                cls[cells[higher]] = c[top][higher]
        print(f"Read {f}")

    if a.epsg:
        crs = rasterio.crs.CRS.from_epsg(a.epsg)
    else:
        with laspy.open(a.inputs[0]) as r:
            try:
                parsed = r.header.parse_crs()
            except Exception:  # no CRS records, or pyproj missing
                parsed = None
        crs = rasterio.crs.CRS.from_wkt(parsed.to_wkt()) if parsed is not None else None
        if crs is None:
            print("Warning: no CRS found in the point cloud; give --epsg")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    profile = dict(driver="GTiff", height=nrows, width=ncols, count=1, crs=crs,
                   transform=from_origin(x0, ys + nrows * cell, cell, cell),
                   compress="deflate", zlevel=9, tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(out / "dsm.tif", "w", dtype="float32", nodata=np.nan, predictor=3,
                       **profile) as dst:
        dst.write(dsm.reshape(nrows, ncols).astype(np.float32), 1)
    with rasterio.open(out / "classes.tif", "w", dtype="uint8", nodata=0, predictor=2,
                       **profile) as dst:
        dst.write(cls.reshape(nrows, ncols), 1)
    print(f"Wrote {out / 'dsm.tif'} and {out / 'classes.tif'}: {ncols} x {nrows} cells of "
          f"{cell} m, {np.count_nonzero(~np.isnan(dsm)):,} with points")


if __name__ == "__main__":
    main()
