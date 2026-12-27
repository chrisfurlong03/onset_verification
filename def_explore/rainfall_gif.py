"""
rainfall_gif.py
---------------
Daily CHIRPS-final rainfall over Ethiopia, 24 May - 1 Jun 2026, as an animation
with the onset target region (manual_zones_woredas) highlighted.

Source: IMERG/data/ethiopia/chirps_final/chirps-v3.0.sat.YYYY.MM.DD.tif
        (global 0.05 deg grid; windowed to Ethiopia, masked to the national
        boundary built by dissolving the admin3 layer)

Outputs (WORK_DIR):
  frames/chirps_YYYYMMDD.png   one frame per day
  ethiopia_rainfall_20260524_20260601.gif
"""
import argparse
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask as rio_mask
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

# ── configuration ────────────────────────────────────────────────────────────────
# Inputs are READ-ONLY. Anything cfurlong's data directory carries is read from
# there; the rest has no copy in it and stays on the operational mount.
DATA = "/home/cfurlong/ethiopia/data"
# Daily CHIRPS tifs, the admin3 layer and the run output exist only on the
# operational mount -- cfurlong's CHIRPS/ and ENACTS/ hold yearly .nc files, which
# are the source the climatology pickles were built from, not these.
CHIRPS_DIR = "/net/monsoon/operational/monsoon-onset/IMERG/data/ethiopia/chirps_final"
ETH_SHP = ("/net/monsoon/operational/monsoon-onset/model_diagnostics/utils/ethiopia/"
           "shapefiles/ethiopia_admin3/eth_admin3.shp")
ONSET_CSV = ("/net/monsoon/operational/monsoon-onset/IMERG/output/ethiopia/20260813/"
             "woreda_onset_features.csv")
# These two do live in cfurlong's directory. The shapefile is byte-identical to the
# operational copy; the pickle was `~/ethiopia/data/...`, which resolved to the home
# of whoever ran the script and so did not exist for anyone but cfurlong.
TARGET_SHP = os.path.join(DATA, "target_shp", "manual_zones_woredas.shp")
CLIM_PKL = os.path.join(DATA, "imd_clim_mok_date_wide.pkl")
CLIM_BASE = pd.Timestamp(2026, 5, 1)   # mr_onset_day is days from the 1 May cutoff

# ── outputs: inside this repo, never beside the inputs ───────────────────────────
# Was `~/ethiopia/onset_verification/def_explore`, which followed whoever ran the
# script instead of staying with the code. onset_movie.py, rainfall_gif_woreda.py
# and highlight_map.py all import WORK_DIR from here, so this one anchor places
# every frame, GIF, MP4 and PNG the def_explore scripts write.
WORK_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "def_explore")
FRAME_DIR = os.path.join(WORK_DIR, "frames")
GIF_PATH = os.path.join(WORK_DIR, "ethiopia_rainfall_20260520_20260605.gif")

START, END = date(2026, 5, 20), date(2026, 6, 20)
FRAME_MS, HOLD_MS = 600, 2000       # per-frame delay; longer hold on the last day
DPI = 130

# Sequential single-hue ramp (light -> dark blue); < 1 mm is drawn as dry, not as
# the palest blue, so the wet/dry edge is unambiguous.
LEVELS = [1, 2, 5, 10, 15, 20, 30, 40, 50, 75, 100]
RAMP = plt.get_cmap("Blues")(np.linspace(0.18, 1.0, len(LEVELS) - 1))
CMAP = ListedColormap(RAMP)
CMAP.set_under("#f2f0ec")            # dry land
CMAP.set_bad("#ffffff")              # outside the mask
CMAP.set_over("#06214a")             # above the top level
NORM = BoundaryNorm(LEVELS, CMAP.N)

TARGET_EDGE = "#1a1a1a"              # target region: outer border and woreda lines
ONSET_FILL = "#d1495b"               # onset earlier than the 10th percentile of clim
ONSET_ALPHA = 0.45

# Onset shading is keyed to the 10-90th percentile climatological window: a woreda
# that has reached onset is red if it beat the p10 date, light grey if it landed
# inside the window, amber if it came after p90.
ONSET_CLASSES = [("early", ONSET_FILL, "onset earlier than clim"),
                 ("normal", "#b0aca6", "onset within clim window"),
                 ("late", "#e0a458", "onset later than clim"),
                 ("noclim", "#b39b5e", "onset, no clim")]
CLASS_COLOR = {c: col for c, col, _ in ONSET_CLASSES}


def _norm(name):
    """Casefold a woreda name so 'Mota Town' and 'Mota town' collide."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def clim_window(ref, tgt, min_iou=0.5):
    """Per-woreda p10/p90 onset dates from the historical (2000-2022) record.

    The pickle is keyed by woreda name as spelt in the v04 admin3 layer, while the
    target shapefile is the v03 vintage, so 30 names drifted between the two. Each
    target woreda is matched in three passes: exact name, then case/punctuation-
    insensitive name, then pcode - but a pcode is only trusted when the v04 polygon
    it points at actually covers the v03 one (IoU >= `min_iou`). That last guard
    matters: the Finfine Special zone was renumbered between vintages, so seven
    pcodes there resolve to completely different woredas.

    Returns p10/p90 Series aligned to `tgt`, plus the clim name matched per woreda.
    """
    clim = pd.read_pickle(CLIM_PKL).dropna(subset=["mr_onset_day"])
    q = clim.groupby("id")["mr_onset_day"].quantile([0.1, 0.9]).unstack()
    by_name = pd.DataFrame({"p10": CLIM_BASE + pd.to_timedelta(q[0.1], unit="D"),
                            "p90": CLIM_BASE + pd.to_timedelta(q[0.9], unit="D")})

    matched = pd.Series(pd.NA, index=tgt.index, dtype=object)
    matched[:] = tgt["adm3_name"].where(tgt["adm3_name"].isin(by_name.index))

    norm = {_norm(n): n for n in by_name.index}
    hit = tgt["adm3_name"].map(lambda n: norm.get(_norm(n)))
    matched = matched.fillna(hit)

    # pcode fallback, validated against the v04 geometry it resolves to
    ref_m = ref[ref["adm3_name"].isin(by_name.index)].set_index("adm3_pcode")
    ref_m = ref_m.to_crs(20138)
    tgt_m = tgt.to_crs(20138)
    for i in matched[matched.isna()].index:
        code = tgt.at[i, "adm3_pcode"]
        if code not in ref_m.index:
            continue
        a, b = tgt_m.at[i, "geometry"], ref_m.at[code, "geometry"]
        inter = a.intersection(b).area
        if inter / (a.area + b.area - inter) >= min_iou:
            matched.at[i] = ref_m.at[code, "adm3_name"]

    return (matched.map(by_name["p10"]), matched.map(by_name["p90"]), matched)


# ── parallel frame rendering ─────────────────────────────────────────────────────
# Shared by rainfall_gif_woreda.py and onset_movie.py, which drive the same shape
# of animation: one wholly independent figure per day.
def resolve_jobs(jobs, n_frames):
    """Worker count: `jobs` if given, else one per CPU, never more than frames."""
    if jobs is None or jobs <= 0:
        jobs = os.cpu_count() or 1
    return max(1, min(jobs, max(1, n_frames)))


def render_frames(render, days, jobs=None):
    """Render one frame per day in parallel; return the paths in day order.

    `render(day)` opens its own raster, builds and saves its own figure, and
    returns `(path, log_line)`. Frames share nothing and never read each other's
    output, so there is no ordering constraint on the work itself -- only on the
    list handed back, which drives GIF frame order.

    Workers are FORKED rather than handed pickled arguments. What a frame needs --
    boundary GeoDataFrames, a rainfall series, a closure holding a rasterised
    national mask -- is either expensive to pickle or not picklable at all, so
    callers stash it in a module-level dict and the fork inherits it. `fork` is
    requested explicitly because Python 3.14 changed the Linux default to
    `forkserver`, which re-imports the module in a clean interpreter and would
    lose that context.

    `Executor.map` yields in submission order, so the log stays in date order and
    reads exactly like the serial run even though the work completes out of order.
    """
    days = list(days)
    n = resolve_jobs(jobs, len(days))
    print(f"rendering {len(days)} frames on {n} worker{'' if n == 1 else 's'}")
    if n == 1:
        results = map(render, days)
    else:
        ctx = multiprocessing.get_context("fork")
        pool = ProcessPoolExecutor(max_workers=n, mp_context=ctx)
        results = pool.map(render, days)
    frames = []
    try:
        for path, line in results:
            frames.append(path)
            print(line)
    finally:
        if n > 1:
            pool.shutdown()
    return frames


def load_boundaries():
    """National outline (dissolved admin3) and the target region with onset dates."""
    eth = gpd.read_file(ETH_SHP).to_crs("EPSG:4326")
    tgt = gpd.read_file(TARGET_SHP).to_crs("EPSG:4326")

    onset = pd.read_csv(ONSET_CSV, usecols=["adm3_pcode", "onset_date"])
    onset["onset_date"] = pd.to_datetime(onset["onset_date"], errors="coerce")
    tgt = tgt.merge(onset, on="adm3_pcode", how="left")

    tgt["clim_p10"], tgt["clim_p90"], tgt["clim_name"] = clim_window(eth, tgt)

    eth_outline = gpd.GeoSeries([eth.geometry.buffer(0).union_all()], crs="EPSG:4326")
    tgt_outline = gpd.GeoSeries([tgt.geometry.buffer(0).union_all()], crs="EPSG:4326")
    return eth, eth_outline, tgt, tgt_outline


def onset_class(tgt, day):
    """Class label per woreda for `day`; NaN where onset has not been reached."""
    reached = tgt["onset_date"].notna() & (tgt["onset_date"] <= pd.Timestamp(day))
    cls = pd.Series(np.nan, index=tgt.index, dtype=object)
    cls[reached & tgt["clim_p10"].isna()] = "noclim"
    cls[reached & (tgt["onset_date"] < tgt["clim_p10"])] = "early"
    cls[reached & (tgt["onset_date"] >= tgt["clim_p10"])
              & (tgt["onset_date"] <= tgt["clim_p90"])] = "normal"
    cls[reached & (tgt["onset_date"] > tgt["clim_p90"])] = "late"
    return cls


def plot_onset(ax, tgt, day, zorder=4):
    """Shade woredas that have reached onset, coloured by their climatology class."""
    cls = onset_class(tgt, day)
    for name, color, _ in ONSET_CLASSES:
        sel = tgt[cls == name]
        if not sel.empty:
            sel.plot(ax=ax, facecolor=color, alpha=ONSET_ALPHA, edgecolor="none",
                     zorder=zorder)
    return cls


def onset_handles(tgt, day):
    """Legend patches for the onset classes present on or before `day`."""
    present = set(onset_class(tgt, day).dropna())
    return [Patch(facecolor=color, alpha=ONSET_ALPHA, edgecolor="none", label=label)
            for name, color, label in ONSET_CLASSES if name in present]


def read_day(day, clip_geom):
    """CHIRPS rainfall for `day`, cropped and masked to `clip_geom`. NaN outside."""
    path = os.path.join(CHIRPS_DIR, f"chirps-v3.0.sat.{day:%Y.%m.%d}.tif")
    with rasterio.open(path) as src:
        arr, transform = rio_mask(src, clip_geom, crop=True, filled=True,
                                  nodata=np.nan, all_touched=True)
    arr = arr[0].astype("float32")
    arr[arr < -100] = np.nan          # CHIRPS fill value (-9999)
    h, w = arr.shape
    west, north = transform * (0, 0)
    east, south = transform * (w, h)
    return arr, (west, east, south, north)


# Context the workers inherit across the fork -- see render_frames().
_CTX = {}


def _render_day(day):
    """Render, save and describe one frame. Runs in a worker process."""
    eth, eth_outline = _CTX["eth"], _CTX["eth_outline"]
    tgt, tgt_outline = _CTX["tgt"], _CTX["tgt_outline"]
    clip_geom = _CTX["clip_geom"]

    arr, (west, east, south, north) = read_day(day, clip_geom)

    # target-region mean of the pixels inside the highlighted zones
    with rasterio.open(os.path.join(
            CHIRPS_DIR, f"chirps-v3.0.sat.{day:%Y.%m.%d}.tif")) as src:
        tarr, _ = rio_mask(src, [tgt_outline.iloc[0]], crop=True,
                           filled=True, nodata=np.nan, all_touched=True)
    tarr = tarr[0].astype("float32")
    tarr[tarr < -100] = np.nan
    tgt_mean = np.nanmean(tarr)

    fig, ax = plt.subplots(figsize=(7.4, 7.0), dpi=DPI)
    im = ax.imshow(arr, extent=(west, east, south, north), origin="upper",
                   cmap=CMAP, norm=NORM, interpolation="nearest")

    eth.boundary.plot(ax=ax, color="#c9c4bd", linewidth=0.25, zorder=2)
    eth_outline.boundary.plot(ax=ax, color="#4a4a4a", linewidth=0.9, zorder=3)
    # woredas whose onset has been reached, coloured against their climatology
    cls = plot_onset(ax, tgt, day)
    tgt.boundary.plot(ax=ax, color=TARGET_EDGE, linewidth=0.3, alpha=0.55,
                      zorder=5)
    tgt_outline.boundary.plot(ax=ax, color=TARGET_EDGE, linewidth=1.7, zorder=6)

    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude (°E)", fontsize=8, color="#5a5a5a")
    ax.set_ylabel("Latitude (°N)", fontsize=8, color="#5a5a5a")
    ax.tick_params(labelsize=7.5, colors="#5a5a5a", length=2)
    for s in ax.spines.values():
        s.set_color("#d5d1cb")

    ax.set_title(f"{day:%d %B %Y}", fontsize=15, weight="semibold",
                 color="#1f1f1f", loc="left", pad=22)
    ax.text(0, 1.010,
            "CHIRPS v3.0 final - "
            f"onset {cls.notna().sum()}/{len(tgt)} woredas",
            transform=ax.transAxes, fontsize=8.5, color="#6b6b6b", va="bottom")
    handles = [Line2D([], [], color=TARGET_EDGE, linewidth=1.7,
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
    counts = cls.value_counts()
    parts = "  ".join(f"{n} {counts.get(n, 0)}" for n, _, _ in ONSET_CLASSES)
    return out, (f"{day}  target mean {tgt_mean:6.2f} mm  "
                 f"onset {cls.notna().sum():3d}  ({parts})")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-j", "--jobs", type=int, default=None, metavar="N",
                    help="frames rendered in parallel (default: one per CPU; "
                         "1 runs serially, which is what to use when debugging a "
                         "frame, since a traceback from a worker is harder to read)")
    args = ap.parse_args()

    os.makedirs(FRAME_DIR, exist_ok=True)
    eth, eth_outline, tgt, tgt_outline = load_boundaries()
    # Stashed rather than passed: the workers are forked, so they inherit this.
    _CTX.update(eth=eth, eth_outline=eth_outline, tgt=tgt, tgt_outline=tgt_outline,
                clip_geom=[eth_outline.iloc[0]])

    days = [START + timedelta(d) for d in range((END - START).days + 1)]
    frames = render_frames(_render_day, days, args.jobs)

    imgs = [Image.open(f).convert("P", palette=Image.ADAPTIVE, colors=256)
            for f in frames]
    durations = [FRAME_MS] * (len(imgs) - 1) + [HOLD_MS]
    imgs[0].save(GIF_PATH, save_all=True, append_images=imgs[1:],
                 duration=durations, loop=0, disposal=2)
    print(f"\nwrote {GIF_PATH}  ({len(imgs)} frames)")


if __name__ == "__main__":
    main()
