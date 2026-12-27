"""
rainfall_gif_woreda.py
----------------------
Same daily CHIRPS-final animation as rainfall_gif.py, zoomed to a single woreda
(default ET030503 / Ensaro) with its neighbours for context.

Palette, boundary styling, legend and frame timing are imported from rainfall_gif
so the two animations stay in the same format.

Outputs (WORK_DIR):
  frames_<pcode>/chirps_YYYYMMDD.png
  <pcode>_rainfall_YYYYMMDD_YYYYMMDD.gif
"""
import argparse
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask as rio_mask
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

from rainfall_gif import (CHIRPS_DIR, ETH_SHP, WORK_DIR, START, END,
                          FRAME_MS, HOLD_MS, DPI, LEVELS, CMAP, NORM,
                          TARGET_EDGE, ONSET_FILL, load_boundaries,
                          onset_class, plot_onset, onset_handles, render_frames)

# ── configuration ────────────────────────────────────────────────────────────────
PCODE = "ET030612"
PAD_DEG = 0.65                       # half-width of the square window around the woreda
FRAME_DIR = os.path.join(WORK_DIR, f"frames_{PCODE}")
GIF_PATH = os.path.join(
    WORK_DIR, f"{PCODE}_rainfall_{START:%Y%m%d}_{END:%Y%m%d}.gif")

FOCUS_EDGE = "#1a1a1a"               # the zoomed woreda's own outline


def read_window(day, bbox):
    """CHIRPS rainfall for `day` over `bbox` (west, south, east, north)."""
    path = os.path.join(CHIRPS_DIR, f"chirps-v3.0.sat.{day:%Y.%m.%d}.tif")
    west, south, east, north = bbox
    box = {"type": "Polygon", "coordinates": [[(west, south), (east, south),
                                               (east, north), (west, north),
                                               (west, south)]]}
    with rasterio.open(path) as src:
        arr, transform = rio_mask(src, [box], crop=True, filled=True,
                                  nodata=np.nan, all_touched=True)
    arr = arr[0].astype("float32")
    arr[arr < -100] = np.nan
    h, w = arr.shape
    w0, n0 = transform * (0, 0)
    e0, s0 = transform * (w, h)
    return arr, (w0, e0, s0, n0)


def woreda_mean(day, geom):
    """Mean CHIRPS rainfall over `geom` for `day`."""
    path = os.path.join(CHIRPS_DIR, f"chirps-v3.0.sat.{day:%Y.%m.%d}.tif")
    with rasterio.open(path) as src:
        arr, _ = rio_mask(src, [geom], crop=True, filled=True,
                          nodata=np.nan, all_touched=True)
    arr = arr[0].astype("float32")
    arr[arr < -100] = np.nan
    return float(np.nanmean(arr))


# Context the workers inherit across the fork -- see rainfall_gif.render_frames().
_CTX = {}


def _render_day(day):
    """Render, save and describe one frame. Runs in a worker process."""
    eth, eth_outline = _CTX["eth"], _CTX["eth_outline"]
    tgt, tgt_outline = _CTX["tgt"], _CTX["tgt_outline"]
    focus, geom, bbox = _CTX["focus"], _CTX["geom"], _CTX["bbox"]
    name, zone = _CTX["name"], _CTX["zone"]
    onset_date, p10, p90 = _CTX["onset_date"], _CTX["p10"], _CTX["p90"]

    arr, (west, east, south, north) = read_window(day, bbox)
    wmean = woreda_mean(day, geom)
    reached = pd.notna(onset_date) and onset_date <= day

    fig, ax = plt.subplots(figsize=(7.4, 7.0), dpi=DPI)
    im = ax.imshow(arr, extent=(west, east, south, north), origin="upper",
                   cmap=CMAP, norm=NORM, interpolation="nearest")

    eth.boundary.plot(ax=ax, color="#c9c4bd", linewidth=0.5, zorder=2)
    eth_outline.boundary.plot(ax=ax, color="#4a4a4a", linewidth=0.9, zorder=3)
    plot_onset(ax, tgt, day)
    tgt.boundary.plot(ax=ax, color=TARGET_EDGE, linewidth=0.5, alpha=0.55,
                      zorder=5)
    tgt_outline.boundary.plot(ax=ax, color=TARGET_EDGE, linewidth=1.7, zorder=6)
    focus.boundary.plot(ax=ax, color=FOCUS_EDGE, linewidth=2.4, zorder=7)

    ax.set_xlim(bbox[0], bbox[2])
    ax.set_ylim(bbox[1], bbox[3])
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude (°E)", fontsize=8, color="#5a5a5a")
    ax.set_ylabel("Latitude (°N)", fontsize=8, color="#5a5a5a")
    ax.tick_params(labelsize=7.5, colors="#5a5a5a", length=2)
    for s in ax.spines.values():
        s.set_color("#d5d1cb")

    ax.set_title(f"{day:%d %B %Y}", fontsize=15, weight="semibold",
                 color="#1f1f1f", loc="left", pad=22)
    if pd.notna(onset_date):
        onset_txt = f"onset {onset_date:%d %b}"
        if pd.notna(p10):
            onset_txt += f" (clim {p10:%d %b}-{p90:%d %b})"
    else:
        onset_txt = "no onset"
    ax.text(0, 1.010,
            f"CHIRPS v3.0 final - {name} ({PCODE}), {zone} - "
            f"{onset_txt} - woreda mean {wmean:.1f} mm",
            transform=ax.transAxes, fontsize=8.5, color="#6b6b6b", va="bottom")
    handles = [Line2D([], [], color=FOCUS_EDGE, linewidth=2.4,
                      label=f"{name} ({PCODE})"),
               Line2D([], [], color=TARGET_EDGE, linewidth=1.7,
                      label="target region")]
    handles += onset_handles(tgt, END)
    leg = ax.legend(handles=handles, loc="lower left", fontsize=8, frameon=True,
                    framealpha=0.95, edgecolor="#d5d1cb", labelcolor="#3a3a3a")
    leg.set_zorder(10)

    cbar = fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.036,
                        pad=0.02, ticks=LEVELS, extend="max")
    cbar.set_label("Rainfall (mm day⁻¹)", fontsize=8.5, color="#5a5a5a")
    cbar.ax.tick_params(labelsize=7.5, colors="#5a5a5a", length=2)
    cbar.outline.set_edgecolor("#d5d1cb")

    fig.tight_layout()
    out = os.path.join(FRAME_DIR, f"chirps_{day:%Y%m%d}.png")
    fig.savefig(out, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out, (f"{day:%Y-%m-%d}  {name} mean {wmean:6.2f} mm"
                 f"{'  [onset]' if reached else ''}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-j", "--jobs", type=int, default=None, metavar="N",
                    help="frames rendered in parallel (default: one per CPU; 1 runs "
                         "serially, which is what to use when debugging a frame)")
    args = ap.parse_args()

    os.makedirs(FRAME_DIR, exist_ok=True)
    eth, eth_outline, tgt, tgt_outline = load_boundaries()

    focus = tgt[tgt["adm3_pcode"] == PCODE]
    if focus.empty:
        raise SystemExit(f"{PCODE} not found in the target shapefile")
    name = focus["adm3_name"].iloc[0]
    zone = focus["adm2_name"].iloc[0]
    onset_date = focus["onset_date"].iloc[0]
    p10, p90 = focus["clim_p10"].iloc[0], focus["clim_p90"].iloc[0]
    geom = focus.geometry.iloc[0]

    cx, cy = geom.centroid.x, geom.centroid.y
    bbox = (cx - PAD_DEG, cy - PAD_DEG, cx + PAD_DEG, cy + PAD_DEG)

    days = pd.date_range(START, END, freq="D")

    # Everything a frame needs, parked where a forked worker can reach it.
    _CTX.update(eth=eth, eth_outline=eth_outline, tgt=tgt, tgt_outline=tgt_outline,
                focus=focus, geom=geom, bbox=bbox, name=name, zone=zone,
                onset_date=onset_date, p10=p10, p90=p90)
    frames = render_frames(_render_day, days, args.jobs)

    imgs = [Image.open(f).convert("P", palette=Image.ADAPTIVE, colors=256)
            for f in frames]
    durations = [FRAME_MS] * (len(imgs) - 1) + [HOLD_MS]
    imgs[0].save(GIF_PATH, save_all=True, append_images=imgs[1:],
                 duration=durations, loop=0, disposal=2)
    print(f"\nwrote {GIF_PATH}  ({len(imgs)} frames)")


if __name__ == "__main__":
    main()
