"""
highlight_map.py
----------------
Static map in the same style as the rainfall animations: the onset target region
with a named subset of woredas highlighted. No rainfall layer.

The subset below is the late-May onset cohort flagged for review - onset dates and
statistics are carried through to the side table so the map is self-describing.

Output (WORK_DIR):
  highlighted_woredas.png
"""
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.patheffects as pe

from rainfall_gif import WORK_DIR, DPI, TARGET_EDGE, ONSET_FILL, load_boundaries

OUT_PATH = os.path.join(WORK_DIR, "highlighted_woredas.png")
PAD_DEG = 0.25

LAND_FILL = "#f2f0ec"                # matches the animations' dry-land shade
OTHER_FILL = "#ffffff"               # target woredas that are not highlighted

# woreda, onset, 3-day total (mm), mean rain rate (mm/day), % dry days, longest dry run
WOREDAS = [
    ("Ensaro",        "2026-05-28", 39.4, 0.59, 85.7, 6),
    ("Merhabete",     "2026-05-28", 23.1, 0.66, 76.2, 6),
    ("Debre Libanos", "2026-05-28", 29.9, 0.67, 85.7, 6),
    ("Wegde",         "2026-05-27", 21.4, 0.78, 66.7, 6),
    ("Lome (OR)",     "2026-05-27", 25.6, 0.81, 71.4, 6),
    ("Dawo",          "2026-05-29", 28.8, 0.81, 61.9, 5),
    ("Wuchale",       "2026-05-28", 28.6, 0.91, 66.7, 5),
    ("Liben Chukala", "2026-05-28", 21.2, 0.95, 71.4, 6),
    ("Burayu",        "2026-05-29", 52.8, 1.12, 61.9, 4),
    ("Sayint",        "2026-05-27", 28.4, 1.21, 52.4, 6),
]


def spread_labels(anchors, min_dist=0.36, pull=0.06, iters=400):
    """Nudge label positions apart from `anchors` until none are closer than
    `min_dist` degrees, while a weak spring keeps each near its own anchor."""
    pos = anchors.astype(float).copy()
    for _ in range(iters):
        moved = False
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                d = pos[j] - pos[i]
                dist = float(np.hypot(*d))
                if dist < min_dist:
                    if dist < 1e-9:
                        d, dist = np.array([1e-3, 0.0]), 1e-3
                    shift = (min_dist - dist) / 2 * d / dist
                    pos[i] -= shift
                    pos[j] += shift
                    moved = True
        pos += pull * (anchors - pos)
        if not moved:
            break
    return pos


def main():
    eth, eth_outline, tgt, tgt_outline = load_boundaries()

    names = [w[0] for w in WOREDAS]
    sel = tgt[tgt["adm3_name"].isin(names)].copy()
    missing = set(names) - set(sel["adm3_name"])
    if missing:
        raise SystemExit(f"not in the target shapefile: {sorted(missing)}")
    # keep the caller's ordering so the map numbers match the table rows
    sel["rank"] = sel["adm3_name"].map({n: i + 1 for i, n in enumerate(names)})
    sel = sel.sort_values("rank")

    fig = plt.figure(figsize=(11.6, 7.8), dpi=DPI)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.58], wspace=0.02)
    ax = fig.add_subplot(gs[0, 0])
    tab = fig.add_subplot(gs[0, 1])
    tab.axis("off")

    eth.plot(ax=ax, facecolor=LAND_FILL, edgecolor="#c9c4bd", linewidth=0.25,
             zorder=1)
    eth_outline.boundary.plot(ax=ax, color="#4a4a4a", linewidth=0.9, zorder=2)
    tgt.plot(ax=ax, facecolor=OTHER_FILL, edgecolor="none", zorder=3)
    sel.plot(ax=ax, facecolor=ONSET_FILL, alpha=0.8, edgecolor="none", zorder=4)
    tgt.boundary.plot(ax=ax, color=TARGET_EDGE, linewidth=0.3, alpha=0.55, zorder=5)
    tgt_outline.boundary.plot(ax=ax, color=TARGET_EDGE, linewidth=1.7, zorder=6)
    sel.boundary.plot(ax=ax, color="#1a1a1a", linewidth=1.1, zorder=7)

    # several of these woredas are neighbours, so the numbers are nudged apart and
    # tied back to their polygon with a leader line
    anchors = np.array([[p.representative_point().x, p.representative_point().y]
                        for p in sel.geometry])
    labels = spread_labels(anchors)
    for (ax_, ay), (lx, ly), rank in zip(anchors, labels, sel["rank"]):
        ax.plot([ax_, lx], [ay, ly], color="#6b6b6b", linewidth=0.6, zorder=8)
        ax.plot(ax_, ay, marker="o", markersize=2.0, color="#1a1a1a", zorder=8)
        ax.text(lx, ly, str(rank), fontsize=8.5, weight="bold", ha="center",
                va="center", color="#1a1a1a", zorder=9,
                bbox=dict(boxstyle="circle,pad=0.22", facecolor="white",
                          edgecolor="#6b6b6b", linewidth=0.6))

    west, south, east, north = tgt.total_bounds
    ax.set_xlim(west - PAD_DEG, east + PAD_DEG)
    ax.set_ylim(south - PAD_DEG, north + PAD_DEG)
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude (°E)", fontsize=8, color="#5a5a5a")
    ax.set_ylabel("Latitude (°N)", fontsize=8, color="#5a5a5a")
    ax.tick_params(labelsize=7.5, colors="#5a5a5a", length=2)
    for s in ax.spines.values():
        s.set_color("#d5d1cb")

    ax.set_title("Late-May onset cohort", fontsize=15, weight="semibold",
                 color="#1f1f1f", loc="left", pad=22)
    ax.text(0, 1.010, f"{len(sel)} woredas of {len(tgt)} in the onset target region",
            transform=ax.transAxes, fontsize=8.5, color="#6b6b6b", va="bottom")
    handles = [Line2D([], [], color=TARGET_EDGE, linewidth=1.7, label="target region"),
               Patch(facecolor=ONSET_FILL, alpha=0.8, edgecolor="#1a1a1a",
                     linewidth=1.1, label="highlighted woredas")]
    leg = ax.legend(handles=handles, loc="lower left", fontsize=8, frameon=True,
                    framealpha=0.95, edgecolor="#d5d1cb", labelcolor="#3a3a3a")
    leg.set_zorder(10)

    # side table, same ink colours as the map furniture
    hdr = f"{'#':>2}  {'woreda':<15}{'onset':<9}{'3d mm':>7}{'mm/day':>8}{'%dry':>7}{'maxdry':>8}"
    tab.text(0, 0.955, hdr, family="monospace", fontsize=9, color="#3a3a3a",
             weight="bold", va="top", transform=tab.transAxes)
    tab.plot([0, 1], [0.935, 0.935], color="#d5d1cb", linewidth=0.8,
             transform=tab.transAxes, clip_on=False)
    for i, (name, onset, d3, rate, pdry, maxdry) in enumerate(WOREDAS):
        onset_txt = f"{pd.Timestamp(onset):%d %b}"
        line = (f"{i + 1:>2}  {name:<15}{onset_txt:<9}{d3:>7.1f}{rate:>8.2f}"
                f"{pdry:>7.1f}{maxdry:>8d}")
        tab.text(0, 0.905 - i * 0.042, line, family="monospace", fontsize=9,
                 color="#3a3a3a", va="top", transform=tab.transAxes)
    tab.text(0, 0.905 - len(WOREDAS) * 0.042 - 0.02,
             "3d mm: wet-spell total at onset   mm/day: mean rate over the window\n"
             "%dry, maxdry: dry-day share and longest dry run after onset",
             fontsize=8, color="#6b6b6b", va="top", transform=tab.transAxes)

    os.makedirs(WORK_DIR, exist_ok=True)
    fig.savefig(OUT_PATH, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
