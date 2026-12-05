# SensorsOpt

[![Version](https://img.shields.io/badge/version-1.0-blue)](../../releases/tag/v1.0)
[![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-lightgrey)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
[![CuPy](https://img.shields.io/badge/GPU-CuPy-76B900?logo=nvidia&logoColor=white)](https://cupy.dev)
[![Numba](https://img.shields.io/badge/CPU-Numba-00A3E0?logo=numba&logoColor=white)](https://numba.pydata.org)

[![DOI CINTI 2024](https://img.shields.io/badge/DOI-10.1109%2FCINTI63048.2024.10830842-blue)](https://doi.org/10.1109/CINTI63048.2024.10830842)

**Version 1.0**

Placement of meteorological sensors over a digital surface model (DSM) with a genetic
algorithm. SensorsOpt finds the locations where a sensor sees the open sky and stands on a
flat surface, and spreads a chosen number of sensors over them with a minimum spacing.
Slope and sky view factor are computed on the GPU. It implements the method
published at IEEE CINTI 2024 (see [Citation](#citation)).

![Example: DSM, classes, slope, sky view factor, candidate cells and 30 sensors](example/output/overview.png)

## How it works

1. **Input.** A DSM GeoTIFF and, optionally, a class raster on the same grid (for example
   the ASPRS class of the highest LiDAR point in each cell). `tools/lidar_to_dsm.py` makes
   both from classified LiDAR point clouds.
2. **Slope** from central differences of the DSM (one-sided at the edges): atan(|∇z|).
3. **Sky view factor (SVF).** From every cell, rays are cast over the hemisphere
   (360° × 90°, in steps of 10° by default). A ray is blocked if the surface anywhere along
   it is higher than the ray. The SVF is the share of directions that see the sky. One GPU
   thread per cell traces each azimuth once to find its highest obstruction angle, which
   decides all elevations of that azimuth.
4. **Candidate cells.** A cell can hold a sensor if its SVF is above 0.85, its slope is
   below 5°, it lies at least 25 m inside the DSM, and (with a class raster) its class is
   ground, low vegetation or building.
5. **Genetic algorithm.** An individual is a set of S candidate cells that are pairwise at
   least D_min apart. In every generation the better half of the population survives and
   the other half is replaced by offspring. Two parents are chosen by tournament among a
   quarter of the population. The child takes each sensor of the second parent with
   probability 1/3 if the spacing allows it, and mutation then moves one sensor to a random
   candidate that keeps the spacing. The result is the best individual of the last
   generation.

Slope and SVF run on an NVIDIA GPU with [CuPy](https://cupy.dev). Without a usable
GPU they run on the CPU, compiled with [Numba](https://numba.pydata.org), which also runs
the genetic algorithm.

### Fitness

The fitness of a layout of S sensors is

$$\text{fitness} = W_{dist}\,D_{avg} + W_{SVF}\,\overline{SVF'} + W_{\beta}\,\left(1 - \overline{\beta'}\right)$$

with the weights 0.4, 0.3 and 0.3, where the bars are means over the S sensors. It is a
slight improvement of the paper's fitness: each term is normalised so that it spans 0 to 1.

$$D_{avg} = \frac{1}{S}\sum_{i=1}^{S}\min\left(1, \frac{d_i}{D_{ref}}\right), \qquad D_{ref} = \sqrt{\frac{2A}{\sqrt{3}\,S}}$$

$$SVF' = \frac{SVF - T_S}{1 - T_S}$$

$$\beta' = \frac{\beta}{T_{\beta}}$$

Here d_i is the distance from sensor i to its nearest neighbour, D_ref is the spacing of S
sensors on a hexagonal lattice over the area A (the cells with data inside the margin),
T_S = 0.85 and T_β = 5° are the SVF and slope thresholds of the candidate cells, and β is
the slope in radians.

## Installation

Python 3.9 or newer:

```bash
pip install -r requirements.txt
```

`requirements.txt` installs CuPy for CUDA 12 (`cupy-cuda12x`). For CUDA 11, install
`cupy-cuda11x` instead. CuPy needs an NVIDIA driver and finds the CUDA libraries of the
installed CUDA Toolkit. `laspy` and `pyproj` are only needed for `tools/lidar_to_dsm.py`.
Alternatively, `pip install .[gpu,lidar]` installs the package and the `sensorsopt` command.

Tested on Windows 11 with Python 3.11, an NVIDIA RTX 4090 (CuPy 13.2, CUDA 11.8),
NumPy 1.26, SciPy 1.14, Numba 0.60, rasterio 1.3, Matplotlib 3.9 and laspy 2.5.

## Usage

```bash
python -m sensorsopt <dsm.tif> [--classes-tif <classes.tif>] -o <output folder> [options]
```

The DSM is a single-band GeoTIFF with heights in metres, north up, with square cells, in a
projected CRS in metres. Cells without data are never candidates. For the SVF and the
slope they take the height of the nearest cell with data.

| Option | Default | Meaning |
|---|---|---|
| `--classes-tif` | none | Class raster on the DSM's grid. Without it, cells are not filtered by class |
| `--classes` | 2 3 6 | Classes where a sensor may stand (ASPRS ground, low vegetation, building) |
| `--device` | `auto` | `gpu`, `cpu`, or `auto` (the GPU if CuPy can use one) for slope and SVF |
| `--hres`, `--vres` | 10, 10 | Azimuth and elevation step of the hemisphere [°] |
| `--svf-mode` | `relative` | `relative`: share of free directions, as in the paper. `isotropic`: directions weighted for an isotropic sky over a horizontal surface |
| `--svf-min` | 0.85 | Minimum SVF of a candidate cell |
| `--slope-max` | 5 | Maximum slope of a candidate cell [°] |
| `--boundary` | 25 | Margin along the edges of the DSM [m] |
| `-n`, `--sensors` | 30 | Number of sensors S |
| `--population` | 100 | Population size |
| `--generations` | 5000 | Number of generations |
| `--min-dist` | 50 | Minimum distance between sensors D_min [m] |
| `--dist-ref` | hexagonal spacing | Distance D_ref that normalises the spacing term (see [Fitness](#fitness)) |
| `--weights` | 0.4 0.3 0.3 | W_dist, W_SVF, W_slope |
| `--seed` | 1 | Random seed |
| `--no-rasters`, `--no-figure` | | Skip the GeoTIFFs or the figure |

### Outputs

| File | Content |
|---|---|
| `sensors.csv` | One row per sensor: map coordinates (cell centre), height, longitude and latitude, class, SVF, slope, distance to the nearest sensor |
| `sensors.geojson` | The same points in the CRS of the DSM |
| `overview.png` | DSM, classes, slope, SVF, candidate cells and sensors, and the numbered sensors on the DSM |
| `slope_deg.tif`, `svf.tif`, `candidates.tif` | The computed layers as GeoTIFFs on the DSM's grid |
| `ga_history.csv` | Best fitness after each generation |
| `summary.json` | Parameters, device, number of candidates, result and run times |

### DSM and classes from LiDAR

`tools/lidar_to_dsm.py` turns classified point clouds (LAS or LAZ) into `dsm.tif` and
`classes.tif`. Each cell takes the height of its highest point and that point's class.
Noise (ASPRS classes 7 and 18) and withheld points are ignored. The files are read in
chunks, so many large tiles can be combined.

```bash
python tools/lidar_to_dsm.py tile1.laz tile2.laz -o <folder> [--cell 0.5] [--bbox XMIN YMIN XMAX YMAX] [--epsg CODE]
```

The CRS is taken from the first point cloud, or from `--epsg`.

## Example

`example/dsm.tif` and `example/classes.tif` cover 500 m × 500 m around the campus of the
Faculty of Electrical Engineering and Computer Science, University of Maribor, Slovenia,
in cells of 0.5 m (EPSG:3794). They were made from four tiles of the Slovenian national
airborne LiDAR survey of 25 March 2024 (CLSS), which can be downloaded from
`https://assets.flycom.si/clss/raw/11-maribor/zls/gkot/GKOT_<x>_<y>.laz`:

```bash
python tools/lidar_to_dsm.py GKOT_548_157.laz GKOT_549_157.laz GKOT_548_158.laz GKOT_549_158.laz --bbox 548700 157700 549200 158200 --cell 0.5 -o example
```

Run the example with:

```bash
python -m sensorsopt example/dsm.tif --classes-tif example/classes.tif -o example/output
```

```
DSM 1000 x 1000 cells of 0.5 m, 983,741 with data
Read the DSM, slope on the GPU (NVIDIA GeForce RTX 4090) (0.08 s)
Sky view factor, 36 x 9 directions, on the GPU (NVIDIA GeForce RTX 4090) (0.05 s)
Candidate cells: 32,799
GA: 30 sensors, population 100, 5000 generations, D_ref 87.5 m (0.92 s)
Best fitness 0.8422 (D_avg 0.898, SVF_avg 0.966, slope_avg 0.82 deg); nearest neighbour 67.1-95.0 m, mean 79.3 m
Wrote example\output
```

On the CPU (`--device cpu`, AMD Ryzen 9 7950X, 16 cores) the SVF takes 1.1 s. Times are
after the first run, which compiles the GPU and Numba code. The GeoTIFFs of the example
output are not in the repository; the command above writes them.

## Notes

- Rays that leave the DSM see the sky, so the SVF near the edges is too high. The margin
  (`--boundary`) keeps sensors away from them.
- If S sensors do not fit on the candidates with the spacing D_min, the program stops at
  the start. Lower `--sensors` or `--min-dist`.
- Sensors are placed at cell centres. When several layouts score about the same, the final
  choice is up to a domain expert, who can weigh what the method does not know (permits,
  safety, power, radio coverage).

## Tests

```bash
python -m unittest discover tests
```

The tests check the slope of tilted planes, DSMs with missing data and class
rasters, the SVF of an open surface and of a street canyon against its analytic value, GPU
against CPU results (skipped without a GPU), the spacing and reproducibility of the genetic
algorithm, that the hexagonal D_ref spreads the sensors further than D_ref = D_min, and
`tools/lidar_to_dsm.py` on a small point cloud.

## Citation

If you use SensorsOpt, please cite:

```bibtex
@inproceedings{lukac2024sensors,
  author    = {Luka{\v{c}}, Niko and Kavran, Domen and Ferk Ov{\v{c}}jak, Monika and Bizjak, Marko},
  title     = {Genetic algorithm for optimizing meteorological sensors placement using airborne {LiDAR} data},
  booktitle = {2024 IEEE 24th International Symposium on Computational Intelligence and Informatics (CINTI)},
  pages     = {197--202},
  year      = {2024},
  address   = {Budapest, Hungary},
  doi       = {10.1109/CINTI63048.2024.10830842}
}
```

## Acknowledgement

Developed at the Faculty of Electrical Engineering and Computer Science, University of
Maribor, with financial support from the Slovenian Research and Innovation Agency
(research project J7-50095, SAMPA, and research core funding P2-0041).

## License

Code: [PolyForm Noncommercial 1.0.0](LICENSE), © 2026 Niko Lukač, University of Maribor.

Example data: Geodetska uprava Republike Slovenije (Surveying and Mapping Authority of the
Republic of Slovenia), CLSS classified point cloud (GKOT), 2024, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Converted to a DSM and a class
raster as described above.
