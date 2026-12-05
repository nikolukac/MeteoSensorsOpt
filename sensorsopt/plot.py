"""Overview figure: DSM, classes, slope, SVF, candidate cells and the sensors."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import BoundaryNorm, LightSource, ListedColormap  # noqa: E402
from mpl_toolkits.axes_grid1 import make_axes_locatable  # noqa: E402

# ASPRS classes: (code, label, colour)
CLASSES = [
    (2, "Ground", "#c8a46e"),
    (3, "Low vegetation", "#b5e48c"),
    (4, "Medium vegetation", "#76c893"),
    (5, "High vegetation", "#2d6a4f"),
    (6, "Building", "#d62828"),
    (9, "Water", "#4ea8de"),
]
OTHER = "#9e9e9e"


def _side(ax):
    return make_axes_locatable(ax).append_axes("right", size="4%", pad=0.1)


def overview(path, grid, svf, cand, sensors_rc, title=""):
    rows, cols = grid.shape
    extent = [0, cols * grid.cell, 0, rows * grid.cell]  # metres from the south-west corner
    r, c = sensors_rc
    sx, sy = (c + 0.5) * grid.cell, (rows - r - 0.5) * grid.cell
    fig, ax = plt.subplots(2, 3, figsize=(17, 10.5))

    a = ax[0, 0]
    im = a.imshow(grid.dsm - np.nanmin(grid.dsm), cmap="terrain", interpolation="nearest",
                  extent=extent)
    fig.colorbar(im, cax=_side(a), label="Height above the lowest cell [m]")
    a.set_title("(a) DSM")

    a = ax[0, 1]
    if grid.cls is not None:
        labels = [l for _, l, _ in CLASSES] + ["Other"]
        colours = [c_ for _, _, c_ in CLASSES] + [OTHER]
        lut = np.full(256, len(labels), np.int64)  # other classes
        lut[0] = 0  # no data
        for i, (code, _, _) in enumerate(CLASSES, start=1):
            lut[code] = i
        a.imshow(lut[grid.cls], cmap=ListedColormap(["white"] + colours), vmin=0,
                 vmax=len(labels), interpolation="nearest", extent=extent)
        sm = ScalarMappable(norm=BoundaryNorm(np.arange(0.5, len(labels) + 1), len(labels)),
                            cmap=ListedColormap(colours))
        cb = fig.colorbar(sm, cax=_side(a), ticks=range(1, len(labels) + 1))
        cb.ax.set_yticklabels(labels, fontsize=8)
    else:
        a.text(0.5, 0.5, "No class raster given", ha="center", va="center",
               transform=a.transAxes)
        _side(a).axis("off")
    a.set_title("(b) Classes")

    a = ax[0, 2]
    im = a.imshow(np.degrees(grid.slope), cmap="jet", vmin=0, vmax=90,
                  interpolation="nearest", extent=extent)
    fig.colorbar(im, cax=_side(a), label="Slope [°]")
    a.set_title("(c) Slope")

    a = ax[1, 0]
    im = a.imshow(svf, cmap="gray", vmin=0, vmax=1, interpolation="nearest", extent=extent)
    fig.colorbar(im, cax=_side(a), label="SVF")
    a.set_title("(d) Sky view factor")

    a = ax[1, 1]
    a.imshow(cand, cmap=ListedColormap(["black", "#9e9e9e"]), vmin=0, vmax=1,
             interpolation="nearest", extent=extent)
    a.scatter(sx, sy, s=28, c="red", edgecolors="white", linewidths=0.8, zorder=3)
    _side(a).axis("off")
    a.set_title(title or "(e) Candidate cells (grey) and sensors (red)", fontsize=10)

    a = ax[1, 2]
    filled = np.where(grid.valid, grid.dsm, np.nanmin(grid.dsm))
    shade = LightSource(azdeg=315, altdeg=45).hillshade(filled, dx=grid.cell, dy=grid.cell)
    a.imshow(shade, cmap="gray", vmin=0, vmax=1, interpolation="nearest", extent=extent)
    a.scatter(sx, sy, s=28, c="red", edgecolors="white", linewidths=0.8, zorder=3)
    halo = [patheffects.withStroke(linewidth=2.5, foreground="white")]
    for i, (x, y) in enumerate(zip(sx, sy), start=1):
        a.annotate(str(i), (x, y), xytext=(4, 3), textcoords="offset points", fontsize=8,
                   fontweight="bold", color="black", path_effects=halo, zorder=4)
    _side(a).axis("off")
    a.set_title("(f) Sensors on the DSM, numbered as in sensors.csv", fontsize=10)

    for a in ax.flat:
        a.set_xlabel("m")
        a.set_ylabel("m")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
