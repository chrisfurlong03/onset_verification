"""
onset_movie.py
--------------
Per-woreda onset movie: how the operational onset criterion plays out day by day.

The window runs from LEAD_DAYS before day-0 (the onset date) to the end of the
criterion's follow-up window, i.e. day0 + WET_RUN + POST_DAYS - 1.

Each frame carries three panels:
  top left   national CHIRPS rainfall, target region outlined, the woreda marked
  top right  the same field zoomed to the woreda and its neighbours
  strip      forecast messages issued for the woreda before the onset window
             closed, revealed as the frame date passes each issue date
  bottom     woreda-mean daily rainfall for the whole window, with the left-aligned
             3-day accumulation, the wet/dry and 3-day-total thresholds, the
             wet-spell and no-dry-spell windows shaded, and the days so far drawn
             solid against the rest of the window in outline

Rainfall in the maps is read from the CHIRPS GeoTIFFs; the time series uses the
operational area-weighted woreda aggregation (IMERG/data/ethiopia/aggregated),
merged final > prelim > mswep, so the series matches what the criterion scored.

Usage:
  uv run python onset_movie.py --pcode ET030503
  uv run python onset_movie.py --name Ensaro --lead 10 --fps 2
  uv run python onset_movie.py --pcode ET030503 --day0 2026-05-28   # override onset date
  uv run python onset_movie.py --pcode ET030503 --annotation "false onset"
  uv run python onset_movie.py --pcode ET042006 --no-messages
  uv run python onset_movie.py --pcode ET042006 --drop-last-messages 2
  uv run python onset_movie.py --pcode ET042006 --early-messages

Outputs (WORK_DIR):
  movie_<pcode>/frame_YYYYMMDD.png
  onset_movie_<pcode>_<name>.gif  (and .mp4 when ffmpeg is available)
"""
import argparse
import os
import re
import subprocess

import geopandas as gpd
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds

from rainfall_gif import (CHIRPS_DIR, WORK_DIR, DPI, LEVELS, CMAP, NORM,
                          TARGET_EDGE, ONSET_FILL, load_boundaries)
CHIRPS_PRELIM_DIR = ("/net/monsoon/operational/monsoon-onset/IMERG/data/ethiopia/"
                     "chirps_prelim")

# ── onset criterion, mirrored from IMERG/utils/ethiopia/onset_monitoring/config.py ──
WET_MM = 1.0          # per-day wet threshold (>=)
DRY_MM = 1.0          # per-day dry threshold (<)
WET_TOTAL_MM = 20.0   # cumulative threshold across the wet spell
WET_RUN = 3           # wet-day streak length
POST_DAYS = 21        # follow-up window after the wet streak
DRY_RUN = 7           # disqualifying dry-day streak length

AGG_DIR = "/net/monsoon/operational/monsoon-onset/IMERG/data/ethiopia/aggregated"
MESSAGES_CSV = os.path.expanduser(
    "~/ethiopia/data/onset_info/message_progression_update.csv")
MESSAGE_YEAR = 2026
# message wording -> colour; the onset-imminent wordings are the loud ones
MESSAGE_COLORS = {"week1": "#b3402f", "week1+week2": "#d1495b",
                  "week2+week3": "#c98b2e", "week3+week4": "#8a8f98",
                  "week4+later": "#6b7f99", "uncertain": "#9a958d"}
OBS_PRIORITY = ["chirps_final", "chirps_prelim", "mswep"]

LEAD_DAYS = 7         # days shown before day-0
PAD_DEG = 0.65        # half-width of the zoomed panel
FPS = 1.6

WET_BAND = "#cfe3f2"      # wet-spell window shading
POST_BAND = "#f4e7d0"     # no-dry-spell window shading
BAR_WET = "#2b6ea8"
BAR_DRY = "#b9b3aa"
ACCUM_LINE = "#1f3d57"    # trailing WET_RUN-day accumulation
FOCUS_EDGE = "#1a1a1a"


def chirps_path(day):
    """The day's CHIRPS raster: final where it exists, else prelim.

    Windows that run past the final archive (it lags by a few weeks) still render,
    with the frame labelled by the source it actually used.
    """
    final = os.path.join(CHIRPS_DIR, f"chirps-v3.0.sat.{day:%Y.%m.%d}.tif")
    if os.path.exists(final):
        return final, "final"
    prelim = os.path.join(CHIRPS_PRELIM_DIR, f"chirps-v3.0.prelim.{day:%Y.%m.%d}.tif")
    if os.path.exists(prelim):
        return prelim, "prelim"
    raise SystemExit(f"no CHIRPS raster (final or prelim) for {day:%Y-%m-%d}")


def read_bbox(day, bbox):
    """CHIRPS rainfall over `bbox` (west, south, east, north) for `day`."""
    path, kind = chirps_path(day)
    with rasterio.open(path) as src:
        win = from_bounds(*bbox, src.transform).round_offsets().round_lengths()
        arr = src.read(1, window=win).astype("float32")
        transform = src.window_transform(win)
    arr[arr < -100] = np.nan
    h, w = arr.shape
    west, north = transform * (0, 0)
    east, south = transform * (w, h)
    return arr, (west, east, south, north), kind


def national_reader(geom, ref_day):
    """Reader for the Ethiopia window of the CHIRPS grid.

    The national outline is rasterised once and reused, rather than re-masking the
    global grid every frame - that mask dominated the run time.
    """
    with rasterio.open(chirps_path(ref_day)[0]) as src:
        win = from_bounds(*geom.bounds, src.transform).round_offsets().round_lengths()
        transform = src.window_transform(win)
    shape = (int(win.height), int(win.width))
    outside = geometry_mask([geom], out_shape=shape, transform=transform,
                            invert=False, all_touched=True)
    west, north = transform * (0, 0)
    east, south = transform * (shape[1], shape[0])

    def read(day):
        path, kind = chirps_path(day)
        with rasterio.open(path) as src:
            arr = src.read(1, window=win).astype("float32")
        arr[arr < -100] = np.nan
        arr[outside] = np.nan
        return arr, kind

    return read, (west, east, south, north)


def load_series(pcode):
    """Merged daily woreda-mean rainfall (final > prelim > mswep) for one woreda."""
    frames = []
    for rank, name in enumerate(OBS_PRIORITY):
        path = os.path.join(AGG_DIR, f"{name}.csv")
        df = pd.read_csv(path, usecols=["adm3_pcode", "valid_date", "precip_mm"])
        df = df[df["adm3_pcode"] == pcode]
        frames.append(df.assign(rank=rank, source=name))
    obs = pd.concat(frames, ignore_index=True).dropna(subset=["precip_mm"])
    if obs.empty:
        raise SystemExit(f"no aggregated rainfall for {pcode}")
    obs["date"] = pd.to_datetime(obs["valid_date"])
    obs = (obs.sort_values(["date", "rank"])
              .drop_duplicates("date", keep="first")
              .set_index("date"))
    return obs["precip_mm"].sort_index()


def message_columns(columns, early):
    """(issue date, message column, probability column) for each issue date on the sheet.

    Two conventions live in the file. The original block is a bare date column with
    its probability in the pandas-suffixed repeat (`1-Jun` / `1-Jun.1`); the later
    additions (sheet columns Z-AE) carry explicit `_msg` / `_prob` suffixes and are
    only picked up when `early` is set.
    """
    date_re = r"(\d{1,2}-[A-Za-z]{3})"
    specs = []
    for col in columns:
        plain = re.fullmatch(date_re, col)
        if plain:
            specs.append((plain.group(1), col, f"{col}.1"))
            continue
        if early:
            suffixed = re.fullmatch(date_re + r"_msg", col)
            if suffixed:
                specs.append((suffixed.group(1), col, f"{suffixed.group(1)}_prob"))
    return specs


def load_messages(pcode, end, early=False):
    """Forecast messages issued for `pcode` on or before `end`."""
    if not os.path.exists(MESSAGES_CSV):
        return pd.DataFrame(columns=["issue", "message", "prob"])
    raw = pd.read_csv(MESSAGES_CSV)
    row = raw[raw["woreda_pcode"] == pcode]
    if row.empty:
        return pd.DataFrame(columns=["issue", "message", "prob"])
    row = row.iloc[0]

    out = []
    for stamp, msg_col, prob_col in message_columns(raw.columns, early):
        msg = row[msg_col]
        if pd.isna(msg) or not str(msg).strip():
            continue        # issue date whose message was dropped
        issue = pd.Timestamp(f"{stamp}-{MESSAGE_YEAR}")
        if issue > end:
            continue        # issued after the onset window closed
        prob = row[prob_col] if prob_col in raw.columns else np.nan
        out.append({"issue": issue, "message": str(msg).strip(),
                    "prob": float(prob) if pd.notna(prob) else np.nan})
    return pd.DataFrame(out).sort_values("issue").reset_index(drop=True)


def draw_messages(ax, msgs, days, day0, today):
    """Top strip: one marker per issue date, faded until the frame reaches it."""
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlim(days[0] - pd.Timedelta(hours=12), days[-1] + pd.Timedelta(hours=12))
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#d5d1cb")
    ax.tick_params(labelbottom=False, length=0)
    ax.axvline(day0, color="#3a3a3a", linewidth=1.0, linestyle=":", zorder=1)

    if msgs.empty:
        ax.text(days[0], 0.5, "no forecast messages issued before the window closed",
                fontsize=7.5, color="#9a958d", va="center", ha="left")
        return
    for _, m in msgs.iterrows():
        issued = m["issue"] <= today
        color = MESSAGE_COLORS.get(m["message"], "#6b6b6b")
        alpha = 1.0 if issued else 0.28
        ax.plot([m["issue"], m["issue"]], [0.06, 0.52], color=color, linewidth=1.6,
                alpha=alpha, solid_capstyle="butt", zorder=3)
        ax.plot(m["issue"], 0.52, marker="v", markersize=5, color=color,
                alpha=alpha, zorder=3)
        label = m["message"]
        if pd.notna(m["prob"]):
            label += f"  {m['prob']:.0f}%"
        ax.text(m["issue"], 0.60, label, fontsize=7.2, color=color, alpha=alpha,
                ha="center", va="bottom", rotation=0, zorder=3)
    ax.set_ylabel("messages", fontsize=8, color="#5a5a5a", rotation=0,
                  ha="right", va="center", labelpad=8)


def dry_runs(vals):
    """Start index and length of every dry run (< DRY_MM) in `vals`."""
    runs, start = [], None
    for i, v in enumerate(vals):
        if v < DRY_MM:
            start = i if start is None else start
        elif start is not None:
            runs.append((start, i - start))
            start = None
    if start is not None:
        runs.append((start, len(vals) - start))
    return runs


def criterion_state(series, day0, upto):
    """Evaluate the criterion with only the days up to `upto` revealed."""
    wet = series.reindex(pd.date_range(day0, periods=WET_RUN, freq="D"))
    seen_wet = wet[wet.index <= upto]
    state = {
        "wet_total": float(seen_wet.sum()),
        "wet_days_seen": int(seen_wet.notna().sum()),
        "wet_ok": bool(len(seen_wet.dropna()) == WET_RUN
                       and (seen_wet >= WET_MM).all()
                       and seen_wet.sum() >= WET_TOTAL_MM),
    }
    post = series.reindex(pd.date_range(day0 + pd.Timedelta(days=WET_RUN),
                                        periods=POST_DAYS, freq="D"))
    seen_post = post[post.index <= upto].dropna()
    runs = dry_runs(seen_post.to_numpy()) if len(seen_post) else []
    state["max_dry"] = max((n for _, n in runs), default=0)
    state["post_days_seen"] = len(seen_post)
    state["failed"] = state["max_dry"] >= DRY_RUN
    return state


def verdict(state, today, day0):
    if today < day0:
        n = (day0 - today).days
        return f"{n} day{'s' if n > 1 else ''} before day-0", "#6b6b6b"
    if state["failed"]:
        return f"dry spell of {state['max_dry']} days - criterion broken", "#b3402f"
    if state["wet_days_seen"] < WET_RUN:
        return f"wet spell {state['wet_total']:.1f} / {WET_TOTAL_MM:.0f} mm so far", "#6b6b6b"
    if not state["wet_ok"]:
        return f"wet spell {state['wet_total']:.1f} mm - not met", "#b3402f"
    if state["post_days_seen"] < POST_DAYS:
        return (f"wet spell met ({state['wet_total']:.1f} mm), "
                f"day {state['post_days_seen']}/{POST_DAYS} of follow-up, "
                f"longest dry run {state['max_dry']}"), "#2f6f4e"
    return f"onset confirmed - longest dry run {state['max_dry']}/{DRY_RUN}", "#2f6f4e"


def draw_series(ax, series, days, day0, today):
    """Bottom panel: the woreda-mean series with thresholds and criterion windows."""
    vals = series.reindex(days)
    # WET_RUN-day accumulation, left-aligned like the criterion: the value plotted on
    # day d is the total for days d, d+1, d+2, so day-0 carries the wet-spell total.
    span = pd.date_range(days[0], days[-1] + pd.Timedelta(days=WET_RUN - 1), freq="D")
    accum = (series.reindex(span).rolling(WET_RUN, min_periods=WET_RUN).sum()
                   .shift(-(WET_RUN - 1)).reindex(days))
    wet_end = day0 + pd.Timedelta(days=WET_RUN - 1)
    post_start = day0 + pd.Timedelta(days=WET_RUN)
    post_end = day0 + pd.Timedelta(days=WET_RUN + POST_DAYS - 1)
    half = pd.Timedelta(hours=12)

    ax.axvspan(day0 - half, wet_end + half, color=WET_BAND, zorder=0)
    ax.axvspan(post_start - half, post_end + half, color=POST_BAND, zorder=0)

    seen = vals.index <= today
    colors = np.where(vals.to_numpy() >= WET_MM, BAR_WET, BAR_DRY)
    ax.bar(vals.index[seen], vals[seen].fillna(0), width=0.78,
           color=colors[seen], zorder=3)
    ax.bar(vals.index[~seen], vals[~seen].fillna(0), width=0.78,
           facecolor="none", edgecolor="#d5d1cb", linewidth=0.6, zorder=2)

    # a left-aligned window only exists once its last day has been observed
    shown = accum[accum.index <= today - pd.Timedelta(days=WET_RUN - 1)]
    ax.plot(shown.index, shown.to_numpy(), color=ACCUM_LINE, linewidth=1.7,
            zorder=7, solid_capstyle="round")

    ax.axhline(WET_MM, color="#3a3a3a", linewidth=0.9, linestyle="--", zorder=4)
    ax.text(days[0], WET_MM, f" wet/dry threshold {WET_MM:g} mm", fontsize=7.5,
            color="#3a3a3a", va="bottom", ha="left", zorder=5)
    ax.axhline(WET_TOTAL_MM, color=ACCUM_LINE, linewidth=0.9, linestyle=":", zorder=4)
    ax.text(days[0], WET_TOTAL_MM, f" {WET_RUN}-day total {WET_TOTAL_MM:g} mm",
            fontsize=7.5, color=ACCUM_LINE, va="bottom", ha="left", zorder=5)
    ax.axvline(today, color="#b3402f", linewidth=1.4, zorder=6)

    peak = np.nanmax(np.concatenate([vals.to_numpy(), accum.to_numpy()]))
    top = max(float(peak) * 1.22, WET_TOTAL_MM * 1.35)
    ax.set_ylim(0, top)
    ax.set_xlim(days[0] - half, days[-1] + half)
    lbl = 0.965 * top
    ax.text(day0 + pd.Timedelta(days=(WET_RUN - 1) / 2), lbl,
            f"wet spell\n{WET_RUN}d >= {WET_TOTAL_MM:g} mm", fontsize=7.5,
            color="#2c5f86", ha="center", va="top", linespacing=1.25, zorder=5)
    ax.text(post_start + pd.Timedelta(days=(POST_DAYS - 1) / 2), lbl,
            f"no dry spell of {DRY_RUN} days within {POST_DAYS} days",
            fontsize=7.5, color="#8a6d3b", ha="center", va="top", zorder=5)

    ax.set_ylabel("Rainfall (mm)", fontsize=8, color="#5a5a5a")
    ax.tick_params(labelsize=7.5, colors="#5a5a5a", length=2)
    step = max(1, round(len(days) / 11))
    ax.set_xticks(list(days[::step]))
    ax.set_xticklabels([f"{d:%d %b}" for d in days[::step]])
    ax.axvline(day0, color="#3a3a3a", linewidth=1.0, linestyle=":", zorder=4)
    for s in ax.spines.values():
        s.set_color("#d5d1cb")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pcode", help="adm3_pcode, e.g. ET030503")
    g.add_argument("--name", help="adm3_name, e.g. Ensaro")
    ap.add_argument("--day0", help="override the onset date (YYYY-MM-DD)")
    ap.add_argument("--lead", type=int, default=LEAD_DAYS,
                    help=f"days shown before day-0 (default {LEAD_DAYS})")
    ap.add_argument("--fps", type=float, default=FPS, help=f"frames/sec (default {FPS})")
    ap.add_argument("--no-messages", action="store_true",
                    help="omit the forecast-message strip")
    ap.add_argument("--early-messages", action="store_true",
                    help="also include the 12/19/26 May forecasts (sheet columns Z-AE)")
    ap.add_argument("--drop-last-messages", type=int, default=0, metavar="N",
                    help="drop the N most recent qualifying forecast messages")
    ap.add_argument("--annotation", metavar="TEXT",
                    help="short label appended to the date title after a dot separator")
    args = ap.parse_args()

    eth, eth_outline, tgt, tgt_outline = load_boundaries()
    key, val = ("adm3_pcode", args.pcode) if args.pcode else ("adm3_name", args.name)
    focus = tgt[tgt[key] == val]
    if focus.empty:
        raise SystemExit(f"{val} is not in the target region")
    if len(focus) > 1:
        raise SystemExit(f"{val} matches {len(focus)} woredas; use --pcode")
    row = focus.iloc[0]
    pcode, name = row["adm3_pcode"], row["adm3_name"]

    day0 = pd.Timestamp(args.day0) if args.day0 else row["onset_date"]
    if pd.isna(day0):
        raise SystemExit(f"{name} ({pcode}) has no onset date; pass --day0 to pick one")

    series = load_series(pcode)
    days = pd.date_range(day0 - pd.Timedelta(days=args.lead),
                         day0 + pd.Timedelta(days=WET_RUN + POST_DAYS - 1), freq="D")

    # Messages issued before the onset window closed. Some predate the movie window,
    # so the series axis stretches back to cover them while the frames still start
    # `lead` days before day-0.
    msgs = (pd.DataFrame(columns=["issue", "message", "prob"]) if args.no_messages
            else load_messages(pcode, days[-1], early=args.early_messages))
    if args.drop_last_messages and not msgs.empty:
        n = min(args.drop_last_messages, len(msgs))
        dropped = msgs.tail(n)
        msgs = msgs.iloc[:len(msgs) - n].reset_index(drop=True)
        print("dropped last message(s): "
              + ", ".join(f"{d.issue:%d %b} {d.message}" for d in dropped.itertuples()))
    plot_days = days
    if not msgs.empty and msgs["issue"].min() < days[0]:
        plot_days = pd.date_range(msgs["issue"].min(), days[-1], freq="D")
        print(f"series axis extended back to {plot_days[0]:%d %b} "
              f"for {int((msgs['issue'] < days[0]).sum())} earlier message(s)")
    have = series.reindex(days).notna()
    if not have.any():
        raise SystemExit(f"no rainfall for {pcode} over {days[0]:%d %b}-{days[-1]:%d %b}")
    if not have.all():
        gap = [f"{d:%d %b}" for d in days[~have]]
        print(f"note: no aggregated rainfall for {len(gap)} day(s): "
              f"{gap[0]}..{gap[-1]}" if len(gap) > 1 else f"note: no rainfall for {gap[0]}")

    frame_dir = os.path.join(WORK_DIR, f"movie_{pcode}")
    os.makedirs(frame_dir, exist_ok=True)
    geom = row.geometry
    cx, cy = geom.centroid.x, geom.centroid.y
    bbox = (cx - PAD_DEG, cy - PAD_DEG, cx + PAD_DEG, cy + PAD_DEG)
    read_national, nat_ext = national_reader(eth_outline.iloc[0], days[0])
    # the national panel redraws 1148 admin3 polygons every frame; simplifying at
    # roughly the display resolution keeps that from dominating the run time
    eth_simple = eth.copy()
    eth_simple["geometry"] = eth.geometry.simplify(0.01)
    tgt_simple = tgt_outline.simplify(0.005)
    focus_pt = geom.representative_point()

    frames = []
    for today in days:
        state = criterion_state(series, day0, today)
        note, note_color = verdict(state, today, day0)

        fig = plt.figure(figsize=(13.0, 9.2), dpi=DPI)
        gs = fig.add_gridspec(3, 2, height_ratios=[1.55, 0.26, 1.0],
                              hspace=0.30, wspace=0.12)
        ax_nat = fig.add_subplot(gs[0, 0])
        ax_zoom = fig.add_subplot(gs[0, 1])
        ax_msg = fig.add_subplot(gs[1, :])
        ax_ts = fig.add_subplot(gs[2, :], sharex=ax_msg)

        # ── national panel ────────────────────────────────────────────────────────
        arr, kind = read_national(today)
        ext = nat_ext
        ax_nat.imshow(arr, extent=(ext[0], ext[1], ext[2], ext[3]), origin="upper",
                      cmap=CMAP, norm=NORM, interpolation="nearest")
        eth_simple.boundary.plot(ax=ax_nat, color="#c9c4bd", linewidth=0.2, zorder=2)
        eth_outline.boundary.plot(ax=ax_nat, color="#4a4a4a", linewidth=0.8, zorder=3)
        tgt_simple.boundary.plot(ax=ax_nat, color=TARGET_EDGE, linewidth=1.5, zorder=4)
        focus.boundary.plot(ax=ax_nat, color=ONSET_FILL, linewidth=1.2, zorder=5)
        ax_nat.plot(focus_pt.x, focus_pt.y, marker="o", markersize=9,
                    markerfacecolor="none", markeredgecolor=ONSET_FILL,
                    markeredgewidth=1.4, zorder=6)
        ax_nat.set_xlim(ext[0], ext[1])
        ax_nat.set_ylim(ext[2], ext[3])
        ax_nat.set_title("Ethiopia", fontsize=10, color="#3a3a3a", loc="left", pad=6)

        # ── zoom panel ────────────────────────────────────────────────────────────
        zarr, zext, _ = read_bbox(today, bbox)
        im = ax_zoom.imshow(zarr, extent=(zext[0], zext[1], zext[2], zext[3]),
                            origin="upper", cmap=CMAP, norm=NORM,
                            interpolation="nearest")
        eth.boundary.plot(ax=ax_zoom, color="#c9c4bd", linewidth=0.5, zorder=2)
        tgt.boundary.plot(ax=ax_zoom, color=TARGET_EDGE, linewidth=0.5, alpha=0.55,
                          zorder=3)
        tgt_outline.boundary.plot(ax=ax_zoom, color=TARGET_EDGE, linewidth=1.7,
                                  zorder=4)
        focus.boundary.plot(ax=ax_zoom, color=FOCUS_EDGE, linewidth=2.4, zorder=5)
        ax_zoom.set_xlim(bbox[0], bbox[2])
        ax_zoom.set_ylim(bbox[1], bbox[3])
        ax_zoom.set_title(f"{name} ({pcode})", fontsize=10, color="#3a3a3a",
                          loc="left", pad=6)

        for a in (ax_nat, ax_zoom):
            a.set_aspect("equal")
            a.tick_params(labelsize=7, colors="#5a5a5a", length=2)
            for s in a.spines.values():
                s.set_color("#d5d1cb")

        cbar = fig.colorbar(im, ax=ax_zoom, orientation="vertical", fraction=0.036,
                            pad=0.02, ticks=LEVELS, extend="max")
        cbar.set_label("Rainfall (mm day⁻¹)", fontsize=8, color="#5a5a5a")
        cbar.ax.tick_params(labelsize=7, colors="#5a5a5a", length=2)
        cbar.outline.set_edgecolor("#d5d1cb")

        # ── messages + time series ────────────────────────────────────────────────
        draw_messages(ax_msg, msgs, plot_days, day0, today)
        draw_series(ax_ts, series, plot_days, day0, today)
        today_mm = series.get(today, np.nan)
        today_txt = "no data" if pd.isna(today_mm) else f"{today_mm:.1f} mm"
        ax_ts.set_title(f"woreda-mean rainfall - {today:%d %b}: {today_txt}",
                        fontsize=10, color="#3a3a3a", loc="left", pad=6)
        handles = [Patch(facecolor=WET_BAND, edgecolor="none",
                         label=f"wet spell ({WET_RUN}d, >= {WET_TOTAL_MM:g} mm)"),
                   Patch(facecolor=POST_BAND, edgecolor="none",
                         label=f"no-dry-spell window ({POST_DAYS}d)"),
                   Patch(facecolor=BAR_WET, edgecolor="none",
                         label=f"wet day (>= {WET_MM:g} mm)"),
                   Patch(facecolor=BAR_DRY, edgecolor="none",
                         label=f"dry day (< {DRY_MM:g} mm)"),
                   Line2D([], [], color=ACCUM_LINE, linewidth=1.7,
                          label=f"{WET_RUN}-day total (day 0-{WET_RUN - 1})"),
                   Line2D([], [], color="#b3402f", linewidth=1.4, label="this frame")]
        leg = ax_ts.legend(handles=handles, loc="upper center",
                           bbox_to_anchor=(0.5, -0.13), fontsize=7.5, frameon=False,
                           labelcolor="#3a3a3a", ncol=6, columnspacing=1.6,
                           handlelength=1.5)
        leg.set_zorder(10)

        # ── titles ────────────────────────────────────────────────────────────────
        offset = (today - day0).days
        headline = f"{today:%d %B %Y}"
        if args.annotation:
            headline += f" \u00b7 {args.annotation}"
        fig.text(0.045, 0.995, headline, fontsize=16, weight="semibold",
                 color="#1f1f1f", ha="left", va="top")
        fig.text(0.045, 0.958,
                 f"{name} ({pcode}) - onset day-0 {day0:%d %b} "
                 f"({offset:+d} d) - CHIRPS v3.0 {kind}",
                 fontsize=9, color="#6b6b6b", va="top")
        fig.text(0.045, 0.936, note, fontsize=9, color=note_color, va="top")
        if not msgs.empty:
            sent = int((msgs["issue"] <= today).sum())
            fig.text(0.045, 0.915,
                     f"{sent}/{len(msgs)} forecast messages issued", fontsize=9,
                     color="#6b6b6b", va="top")

        out = os.path.join(frame_dir, f"frame_{today:%Y%m%d}.png")
        fig.savefig(out, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        frames.append(out)
        print(f"{today:%Y-%m-%d} ({offset:+3d} d)  {today_txt:>8s}  {note}")

    stem = os.path.join(WORK_DIR, f"onset_movie_{pcode}_{name.replace(' ', '_')}")
    imgs = [Image.open(f).convert("P", palette=Image.ADAPTIVE, colors=256)
            for f in frames]
    per = int(round(1000 / args.fps))
    imgs[0].save(f"{stem}.gif", save_all=True, append_images=imgs[1:],
                 duration=[per] * (len(imgs) - 1) + [per * 3], loop=0, disposal=2)
    print(f"\nwrote {stem}.gif  ({len(imgs)} frames)")

    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps),
             "-pattern_type", "glob", "-i", os.path.join(frame_dir, "frame_*.png"),
             "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p",
             f"{stem}.mp4"], check=True)
        print(f"wrote {stem}.mp4")
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(f"mp4 skipped ({exc})")


if __name__ == "__main__":
    main()
