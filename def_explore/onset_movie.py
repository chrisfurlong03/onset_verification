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
import textwrap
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
from PIL import Image

import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds

from rainfall_gif import (CHIRPS_DIR, CLIM_PKL, DATA, WORK_DIR, DPI, LEVELS, CMAP, NORM,
                          TARGET_EDGE, ONSET_FILL, load_boundaries, render_frames)
CHIRPS_PRELIM_DIR = ("/net/spaces/monsoon/operational/monsoon-onset/IMERG/data/ethiopia/"
                     "chirps_prelim")

# ── onset criterion, mirrored from IMERG/utils/ethiopia/onset_monitoring/config.py ──
WET_MM = 1.0          # per-day wet threshold (>=)
DRY_MM = 1.0          # per-day dry threshold (<)
WET_TOTAL_MM = 20.0   # cumulative threshold across the wet spell
WET_RUN = 3           # wet-day streak length
POST_DAYS = 21        # follow-up window after the wet streak
DRY_RUN = 7           # disqualifying dry-day streak length

AGG_DIR = "/net/spaces/monsoon/operational/monsoon-onset/IMERG/data/ethiopia/aggregated"
MESSAGES_CSV = os.path.join(DATA, "message_progression_update.csv")
MESSAGE_YEAR = 2026
# message wording -> colour; the onset-imminent wordings are the loud ones
MESSAGE_COLORS = {"week1": "#b3402f", "week1+week2": "#d1495b",
                  "week2+week3": "#c98b2e", "week3+week4": "#8a8f98",
                  "week4+later": "#6b7f99", "uncertain": "#9a958d"}
OBS_PRIORITY = ["chirps_final", "chirps_prelim", "mswep"]

# How each message reads as a sentence, the way it was put to farmers. The label
# on the sheet ("week1+week2") names a horizon; this is what that horizon meant.
MESSAGE_PHRASE = {"week1": "within 1 week", "week1+week2": "within 2 weeks",
                  "week2+week3": "in 2 to 3 weeks", "week3+week4": "in 3 to 4 weeks",
                  "week4+later": "in 4 weeks or later"}
MSG_WRAP = 14         # characters per line in the message strip
# How many weeks past the issue date each message's window reaches.
MESSAGE_WEEKS = {"week1": 1, "week1+week2": 2, "week2+week3": 3,
                 "week3+week4": 4, "week4+later": 5}
# Message-strip geometry, in axes fractions of the strip.
BAR_BOT, BAR_TOP, LABEL_BOT = 0.18, 0.38, 0.42
STRIP_RULE_Y = 0.16      # the row's base line, tight under the bars
MSG_INK = "#1f1f1f"      # message and onset text
SECTION_Y = 0.99         # section labels, at the top of the strip
BAR_FILL, BAR_EDGE = "#dcdcdc", "#8a8a8a"
ONSET_INK = "#b3402f"
CLIM_INK = "#6b6b6b"     # median historical onset rule
BAND_LBL_DY = 5          # shared y offset (points) for the panel's top labels
# The two band labels are one line where the climatology label is two, so top
# alignment leaves them sitting high; they drop a few points to compensate.
BAND_LBL_DY_1L = 0

LEAD_DAYS = 7         # days shown before day-0
PAD_DEG = 0.65        # half-width of the zoomed panel
FPS = 0.8             # frames/sec; each frame is on screen for 1/FPS seconds

WET_BAND = "#cfe3f2"      # wet-spell window shading
POST_BAND = "#f4e7d0"     # no-dry-spell window shading
BAR_WET = "#2b6ea8"
BAR_DRY = "#b9b3aa"
ACCUM_LINE = "#1f3d57"    # trailing WET_RUN-day accumulation
FOCUS_EDGE = "#c62828"   # the focus woreda's own outline on the zoom panel:
                         # red and heavier than the neighbouring admin lines, so
                         # the region being scored is unmistakable against them

# ── Type scale ────────────────────────────────────────────────────────────────
# One place for every size on the sheet. These frames get watched at video size,
# often scaled down, so the old 7-10 pt sizes were unreadable; everything here is
# set relative to the headline and roughly 40-50% larger than it was.
FS_TITLE  = 21    # date headline
FS_SUB    = 14    # section labels and the status block
FS_PANEL  = 14    # panel titles (Ethiopia / woreda / rainfall)
FS_AXIS   = 12    # axis labels
FS_TICK   = 12    # tick labels
FS_ANNOT  = 13    # in-plot annotations (thresholds, band labels)
FS_MSG    = 12    # forecast-message labels (now full sentences)
FS_GROUP  = 15    # brace group labels in the left gutter

# ── Frame geometry ────────────────────────────────────────────────────────────
# Panel order follows the story: what was forecast, then what fell, then where.
# Margins are set explicitly rather than left to the default 0.125/0.9 box, which
# was donating roughly a fifth of the canvas to white space.
FIGSIZE = (13.0, 9.2)     # unchanged -- keeps the GIF's shape
# Two blocks, spaced independently. The message strip belongs tight against the
# series it annotates, while the maps need clear air below the series' date axis
# or their titles collide with the tick labels. A single uniform hspace cannot do
# both, so the rows are nested.
# Maps take the space freed by merging the two heading lines. 1.45 is the largest
# share that still leaves a full-width column for the status block right of the
# colorbar: the maps are aspect-locked, so a taller map is also a wider one, and
# past this the colorbar's labels run into the text.
BLOCK_RATIOS = [2.05, 1.40]       # (messages + rainfall) : maps
FORECAST_RATIOS = [1.15, 2.00]    # messages : rainfall
# The left gutter holds the bracket group labels, so it is wider than the other
# margins -- but only just. BRACKET_ARM is short and reaches in toward the panels,
# stopping clear of the rainfall y-axis labels.
MARGINS = dict(left=0.150, right=0.978, top=0.930, bottom=0.025)
BRACKET_X = 0.096        # the vertical stroke
BRACKET_ARM = 0.034      # how far each end reaches toward the panels
BRACKET_LIFT = 0.016     # raises the facing end of each bracket off its axes box
BRACKET_CLEAR = 0.012    # minimum gap between the two brackets
MAP_GAP = 0.010          # between the two map panels
# The status block hangs off its own right edge, further out than the panels'
# margin, to sit clear of the colorbar in the space beside the maps.
# Flush with the title and the panels' right edge. Shifting the assembly left
# moved the colorbar to 0.772, which leaves room for the widest status line
# (0.182) inside this margin; before that shift it had to sit further out.
STATUS_RIGHT = 0.978
BRACKET_R_IN = 0.13      # corner radius, inches
BRACKET_LW = 3.8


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


def message_text(message, prob):
    """One message as the sentence it was sent as, wrapped for the strip.

    `uncertain` named no window, so it stays the bare word: there is no
    probability attached and nothing to say about when onset would come.
    """
    phrase = MESSAGE_PHRASE.get(message)
    if phrase is None:
        return message
    if pd.isna(prob):
        return textwrap.fill(f"onset will occur {phrase}", MSG_WRAP)
    return textwrap.fill(
        f"there's a {prob:.0f}% chance onset will occur {phrase}", MSG_WRAP)


def bracket(fig, x_line, y0, y1, label):
    """A rounded square bracket in figure coords, labelled to its left.

    Matches the reference sheet: one straight vertical stroke with a short arm at
    each end turning toward the panels. Deliberately NOT a curly brace -- there is
    no middle point, so the bracket reads as "these rows, together" without
    drawing the eye to its own midpoint.

    The corner radius is given in INCHES and converted per axis, so the corners
    come out circular instead of stretched by the figure's 13:9.2 aspect.
    """
    rx = BRACKET_R_IN / FIGSIZE[0]
    ry = BRACKET_R_IN / FIGSIZE[1]
    x_tip = x_line + BRACKET_ARM

    def corner(y_end, sign):
        """Quarter turn from the vertical stroke out into the arm at `y_end`."""
        t = np.linspace(0.0, 1.0, 12)[:, None]
        p0 = np.array([x_line, y_end - sign * ry])
        p1 = np.array([x_line, y_end])            # the corner itself
        p2 = np.array([x_line + rx, y_end])
        pts = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
        return pts[:, 0], pts[:, 1]

    tx, ty = corner(y1, 1.0)
    bx, by = corner(y0, -1.0)
    xs = np.concatenate([[x_tip], tx[::-1], bx, [x_tip]])
    ys = np.concatenate([[y1], ty[::-1], by, [y0]])
    fig.add_artist(Line2D(xs, ys, transform=fig.transFigure, color="#1f1f1f",
                          linewidth=BRACKET_LW, solid_capstyle="round",
                          solid_joinstyle="round", zorder=5))
    fig.text(x_line - 0.012, 0.5 * (y0 + y1), label, fontsize=FS_GROUP,
             color="#1f1f1f", ha="right", va="center", linespacing=1.35, zorder=5)


def message_span(issue, message, issues):
    """(start, end) of the bar for one message, or None if it named no window.

    A message's own window is `7 * weeks` days long, so the windows overlap
    heavily -- `week1+week2` covers a fortnight while the next round lands a week
    later. Drawn raw, seven of them would stack on one row. Each bar is therefore
    clipped at the moment the next round superseded it, which is both readable
    (bars abut instead of overlapping) and the more useful reading: what advice
    was actually standing on any given date.
    """
    weeks = MESSAGE_WEEKS.get(message)
    if weeks is None:
        return None
    end = issue + pd.Timedelta(days=7 * weeks)
    nxt = min((d for d in issues if d > issue), default=None)
    return issue, (min(end, nxt) if nxt is not None else end)


def draw_messages(ax, msgs, days, day0, today):
    """Top strip: each message as a bar over the stretch it was the standing advice.

    The bar carries a heavy rule at its issue date and is hatched while it is the
    message in force on this frame's date, so the hatch walks along the row as the
    animation plays. `uncertain` named no window, so it keeps a plain marker.
    """
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlim(days[0] - pd.Timedelta(hours=12), days[-1] + pd.Timedelta(hours=12))
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(labelbottom=False, length=0)
    ax.axhline(STRIP_RULE_Y, color="#d5d1cb", linewidth=1.0, zorder=1)

    # The onset date, labelled. Stops at the top of the bars rather than running
    # the full height, so it reads as marking them rather than dividing the row.
    ax.plot([day0, day0], [BAR_BOT - 0.03, BAR_TOP + 0.03], color=ONSET_INK,
            linewidth=1.8, linestyle=":", zorder=6)
    ax.text(day0, STRIP_RULE_Y - 0.045, "onset", fontsize=FS_ANNOT, color=MSG_INK,
            ha="center", va="top", zorder=6)

    # Section labels, inside the bracketed row: the row's own name flush left, the
    # running count of what had been sent by this frame flush right.
    ax.text(days[0], SECTION_Y, "Messages", fontsize=FS_SUB, color="#6b6b6b",
            ha="left", va="top", zorder=3)
    # Only rounds that named a window are counted: `uncertain` forecast nothing, so
    # including it would overstate how much actionable guidance went out.
    named = msgs[msgs["message"].isin(MESSAGE_WEEKS)] if not msgs.empty else msgs
    if not named.empty:
        sent = int((named["issue"] <= today).sum())
        ax.text(days[-1], SECTION_Y, f"{sent}/{len(named)} forecast messages issued",
                fontsize=FS_SUB, color="#6b6b6b", ha="right", va="top", zorder=3)

    if msgs.empty:
        ax.text(days[0], 0.5, "no forecast messages issued before the window closed",
                fontsize=FS_MSG, color="#9a958d", va="center", ha="left")
        return

    issues = list(msgs["issue"])
    for _, m in msgs.iterrows():
        issued = m["issue"] <= today
        alpha = 1.0 if issued else 0.20
        span = message_span(m["issue"], m["message"], issues)
        # A round that named a window gets the sheet's ink; one that named nothing
        # is written in its own marker's grey, so the label and the mark below it
        # read as the same, quieter, statement.
        label_ink = MSG_INK
        if span is None:
            # No window named: a marker at the issue date is all there is to draw.
            color = MESSAGE_COLORS.get(m["message"], "#6b6b6b")
            label_ink = color
            ax.plot([m["issue"], m["issue"]], [BAR_BOT, BAR_TOP], color=color,
                    linewidth=1.8, alpha=alpha, solid_capstyle="butt", zorder=3)
            ax.plot(m["issue"], BAR_TOP, marker="v", markersize=6, color=color,
                    alpha=alpha, zorder=3)
        else:
            lo, hi = span
            in_force = issued and lo <= today < hi
            ax.axvspan(lo, hi, ymin=BAR_BOT, ymax=BAR_TOP, facecolor=BAR_FILL,
                       edgecolor=BAR_EDGE, linewidth=0.8, alpha=alpha,
                       hatch="///" if in_force else None, zorder=2)
            # Heavy rule at the issue date, overhanging the bar top and bottom.
            ax.plot([lo, lo], [BAR_BOT - 0.03, BAR_TOP + 0.03], color="#1f1f1f",
                    linewidth=4.0, alpha=alpha, solid_capstyle="butt", zorder=4)
        ax.text(m["issue"], LABEL_BOT, message_text(m["message"], m["prob"]),
                fontsize=FS_MSG, color=label_ink, alpha=alpha, ha="center",
                va="bottom", linespacing=1.30, zorder=3)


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
        # Nothing to report yet -- the criterion has not started. How far off onset
        # is already reads on the third header line, so this stays empty rather
        # than saying it twice.
        return "", "#6b6b6b"
    if state["failed"]:
        return f"dry spell of {state['max_dry']} days - criterion broken", "#b3402f"
    if state["wet_days_seen"] < WET_RUN:
        # Broken here rather than wrapped at layout time: this is the one status
        # long enough to overrun the column beside the colorbar.
        return (f"wet spell\n{state['wet_total']:.1f} / {WET_TOTAL_MM:.0f} mm so far",
                "#6b6b6b")
    if not state["wet_ok"]:
        return f"wet spell {state['wet_total']:.1f} mm - not met", "#b3402f"
    if state["post_days_seen"] < POST_DAYS:
        return (f"wet spell met ({state['wet_total']:.1f} mm), "
                f"day {state['post_days_seen']}/{POST_DAYS} of follow-up, "
                f"longest dry run {state['max_dry']}"), "#2f6f4e"
    return f"onset confirmed - longest dry run {state['max_dry']}/{DRY_RUN}", "#2f6f4e"


def clim_onset(name, year=MESSAGE_YEAR, pctl=0.5):
    """Climatological ENACTS onset for one woreda, mapped onto `year`.

    One row per season in the store; the dates are mapped month/day onto a common
    year rather than gone via day-of-year, so a leap season cannot shift them by a
    day. Returns None when the woreda is absent or has no dated seasons -- the
    caller simply draws no line.

    NOTE the store is keyed by woreda NAME, and the names are not unique enough to
    be careless with: it holds both "Sebeta" and "Sebeta Hawas", whose medians
    differ by a day. The adm3_name off the target shapefile is the right key.
    """
    if not os.path.exists(CLIM_PKL):
        return None
    d = pd.read_pickle(CLIM_PKL)
    sub = d[d["id"] == name]
    dates = pd.to_datetime(sub["mr_onset_date"], errors="coerce").dropna()
    if dates.empty:
        return None
    mapped = pd.to_datetime({"year": year, "month": dates.dt.month,
                             "day": dates.dt.day})
    return mapped.quantile(pctl)


def draw_series(ax, series, days, day0, today, clim=None):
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
    # Lifted a few points clear of its rule, which sits at 1 mm right on top of the
    # daily bars. Offset in points rather than data units so it does not move when
    # the y-limit changes from frame to frame.
    ax.annotate(f" wet/dry threshold {WET_MM:g} mm", xy=(days[0], WET_MM),
                xytext=(0, 6), textcoords="offset points", fontsize=FS_ANNOT,
                color="#3a3a3a", va="bottom", ha="left", zorder=5)
    ax.axhline(WET_TOTAL_MM, color=ACCUM_LINE, linewidth=0.9, linestyle=":", zorder=4)
    ax.text(days[0], WET_TOTAL_MM, f" {WET_RUN}-day total {WET_TOTAL_MM:g} mm",
            fontsize=FS_ANNOT, color=ACCUM_LINE, va="bottom", ha="left", zorder=5)
    ax.axvline(today, color="#b3402f", linewidth=1.4, zorder=6)

    peak = np.nanmax(np.concatenate([vals.to_numpy(), accum.to_numpy()]))
    top = max(float(peak) * 1.20, WET_TOTAL_MM * 1.22)
    ax.set_ylim(0, top)
    ax.set_xlim(days[0] - half, days[-1] + half)
    lbl = 0.965 * top
    # Where onset usually falls, against where it fell this year. Dashed rather
    # than dotted so it cannot be mistaken for the 2026 onset rule, and labelled
    # leftwards into the empty part of the panel.
    if clim is not None and days[0] <= clim <= days[-1]:
        ax.axvline(clim, color=CLIM_INK, linewidth=1.8, linestyle=(0, (6, 3)),
                   zorder=4)
        ax.annotate("median historical\nonset (ENACTS)", xy=(clim, lbl),
                    xytext=(-7, BAND_LBL_DY), textcoords="offset points",
                    fontsize=FS_ANNOT, color=CLIM_INK, ha="right", va="top",
                    linespacing=1.25, zorder=5)
    ax.annotate(f"{WET_RUN}-day wet spell", xy=(day0 - half, lbl),
                xytext=(-5, BAND_LBL_DY_1L), textcoords="offset points",
                fontsize=FS_ANNOT, color="#2c5f86", ha="right", va="top",
                zorder=5)
    ax.annotate(f"no {DRY_RUN}-day dry spell within {POST_DAYS} days",
                xy=(post_start + pd.Timedelta(days=(POST_DAYS - 1) / 2), lbl),
                xytext=(0, BAND_LBL_DY_1L), textcoords="offset points",
                fontsize=FS_ANNOT, color="#8a6d3b", ha="center", va="top",
                zorder=5)

    ax.set_ylabel("Rainfall (mm)", fontsize=FS_AXIS, color="#5a5a5a")
    ax.tick_params(labelsize=FS_TICK, colors="#5a5a5a", length=2)
    step = max(1, round(len(days) / 11))
    ax.set_xticks(list(days[::step]))
    ax.set_xticklabels([f"{d:%d %b}" for d in days[::step]])
    ax.axvline(day0, color=ONSET_INK, linewidth=1.8, linestyle=":", zorder=4)
    for s in ax.spines.values():
        s.set_color("#d5d1cb")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# Context the workers inherit across the fork -- see rainfall_gif.render_frames().
_CTX = {}


def _render_frame(today):
    """Render, save and describe one frame. Runs in a worker process."""
    series, day0, msgs = _CTX["series"], _CTX["day0"], _CTX["msgs"]
    plot_days, frame_dir = _CTX["plot_days"], _CTX["frame_dir"]
    pcode, name, bbox = _CTX["pcode"], _CTX["name"], _CTX["bbox"]
    eth, eth_simple = _CTX["eth"], _CTX["eth_simple"]
    eth_outline = _CTX["eth_outline"]
    tgt, tgt_simple = _CTX["tgt"], _CTX["tgt_simple"]
    tgt_outline = _CTX["tgt_outline"]
    focus, focus_pt = _CTX["focus"], _CTX["focus_pt"]
    read_national, nat_ext = _CTX["read_national"], _CTX["nat_ext"]
    annotation = _CTX["annotation"]

    state = criterion_state(series, day0, today)
    note, note_color = verdict(state, today, day0)

    fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
    outer = fig.add_gridspec(2, 1, height_ratios=BLOCK_RATIOS, hspace=0.16,
                             **MARGINS)
    fore = outer[0].subgridspec(2, 1, height_ratios=FORECAST_RATIOS, hspace=0.07)
    maps = outer[1].subgridspec(1, 2, wspace=0.01)
    ax_msg = fig.add_subplot(fore[0])
    ax_ts = fig.add_subplot(fore[1], sharex=ax_msg)
    ax_nat = fig.add_subplot(maps[0])
    ax_zoom = fig.add_subplot(maps[1])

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
    ax_nat.set_title("Ethiopia", fontsize=FS_PANEL, color="#3a3a3a", loc="left",
                     pad=6)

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
    focus.boundary.plot(ax=ax_zoom, color=FOCUS_EDGE, linewidth=3.4, zorder=6)
    ax_zoom.set_xlim(bbox[0], bbox[2])
    ax_zoom.set_ylim(bbox[1], bbox[3])
    ax_zoom.set_title(name, fontsize=FS_PANEL, color="#3a3a3a",
                      loc="left", pad=6)

    for a in (ax_nat, ax_zoom):
        a.set_aspect("equal")
        # Coordinates are not what these panels are for -- the shapes and the
        # rainfall are -- and dropping them lets the maps fill their boxes.
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_color("#d5d1cb")

    cbar = fig.colorbar(im, ax=ax_zoom, orientation="vertical", fraction=0.036,
                        pad=0.02, ticks=LEVELS, extend="max")
    cbar.set_label("Rainfall (mm day⁻¹)", fontsize=FS_AXIS, color="#5a5a5a")
    cbar.ax.tick_params(labelsize=FS_TICK - 1, colors="#5a5a5a", length=2)
    cbar.outline.set_edgecolor("#d5d1cb")

    # ── messages + time series ────────────────────────────────────────────────
    draw_messages(ax_msg, msgs, plot_days, day0, today)
    draw_series(ax_ts, series, plot_days, day0, today, _CTX["clim"])
    today_mm = series.get(today, np.nan)
    today_txt = "no data" if pd.isna(today_mm) else f"{today_mm:.1f} mm"
    ax_ts.set_title(f"woreda-mean rainfall - {today:%d %b}: {today_txt}",
                    fontsize=FS_PANEL, color="#3a3a3a", loc="left", pad=3)
    # ── titles ────────────────────────────────────────────────────────────────
    offset = (today - day0).days
    date_line = f"{today:%d %B %Y}"
    if annotation:
        date_line += f" \u00b7 {annotation}"
    ident_line = f"{name} (Onset {day0:%d %B} with CHIRPS v3 {kind})"
    # One heading line rather than two. --swap-headings decides which half leads:
    # the woreda by default, the date first for a sheet read as an animation.
    head = (f"{date_line} - {ident_line}" if _CTX["swap_headings"]
            else f"{ident_line} - {date_line}")
    left, right, top = MARGINS["left"], MARGINS["right"], MARGINS["top"]
    # Pinned just above the strip rather than to the top of the canvas, so it sits
    # close to the section it introduces.
    fig.text(right, top + 0.018, head, fontsize=FS_TITLE, weight="semibold",
             color="#1f1f1f", ha="right", va="bottom")

    # ── group brackets ──────────────────────────────────────────────────────────
    # One bracket over the forecast strip, one over everything observed. Taken from
    # the axes boxes so they track any change to the row ratios.
    upper_bot = ax_msg.get_position().y0 + BRACKET_LIFT
    bracket(fig, BRACKET_X, upper_bot, ax_msg.get_position().y1,
            "AI-based\nforecast")
    # Top taken above the rainfall axes so the bracket takes in that panel's title
    # rather than starting under it -- but clamped to stay clear of the bracket
    # above, whose bottom it would otherwise cross by a hair at these row ratios.
    lower_top = min(ax_ts.get_position().y1 + BRACKET_LIFT * 2,
                    upper_bot - BRACKET_CLEAR)
    bracket(fig, BRACKET_X, MARGINS["bottom"], lower_top,
            "What\nactually\noccurred")

    # Where this frame stands, in the clear space under the line plot: the day
    # relative to onset, then the criterion reading. The reading is broken at its
    # commas and dashes -- the phrases are independent, and stacked they stay
    # legible in a column instead of running the full width of the sheet.
    if offset == 0:
        rel = "onset day"
    else:
        n = abs(offset)
        rel = f"{n} day{'' if n == 1 else 's'} {'before' if offset < 0 else 'after'} onset"
    y_stat = ax_ts.get_position().y0 - 0.030
    fig.text(STATUS_RIGHT, y_stat, rel, fontsize=FS_SUB, color="#6b6b6b",
             weight="bold" if offset == 0 else "normal",
             ha="right", va="top", zorder=5)
    if note:
        fig.text(STATUS_RIGHT, y_stat - 0.034,
                 note.replace(", ", "\n").replace(" - ", "\n"),
                 fontsize=FS_SUB, color=note_color, ha="right", va="top",
                 linespacing=1.40, zorder=5)

    # Aspect-equal panels only shrink inside their cells once the figure has been
    # laid out, so the maps are placed against their DRAWN sizes rather than their
    # cells: national flush to the left margin, the woreda panel butted against it,
    # the colorbar against that. Setting each box to the size it already occupies
    # leaves apply_aspect nothing further to do, so the placement is stable.
    fig.canvas.draw()
    pn = ax_nat.get_position()
    ax_nat.set_position([MARGINS["left"], pn.y0, pn.width, pn.height])
    pz = ax_zoom.get_position()
    ax_zoom.set_position([MARGINS["left"] + pn.width + MAP_GAP, pz.y0,
                          pz.width, pz.height])
    pz, pc = ax_zoom.get_position(), cbar.ax.get_position()
    cbar.ax.set_position([pz.x1 + 0.008, pz.y0, pc.width, pz.height])

    out = os.path.join(frame_dir, f"frame_{today:%Y%m%d}.png")
    # NOT bbox_inches="tight": that crops to the drawn content, and the widest
    # element is now the heading, whose width changes with the month name -- June
    # renders wider than July, so frames came out at two different sizes mid-run.
    # A GIF pins the first frame's canvas and an MP4 refuses to vary, so the crop
    # has to be independent of what is on the frame. Fixed canvas it is.
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out, f"{today:%Y-%m-%d} ({offset:+3d} d)  {today_txt:>8s}  {note}"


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
    ap.add_argument("--swap-headings", action="store_true",
                    help="lead on the woreda line and drop the date to the "
                         "subtitle, instead of the other way round")
    ap.add_argument("-j", "--jobs", type=int, default=None, metavar="N",
                    help="frames rendered in parallel (default: one per CPU; 1 runs "
                         "serially, which is what to use when debugging a frame)")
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
    # A round issued after onset was not forecasting it -- the event had already
    # happened -- so the strip stops at day 0, and the "n/m issued" count with it.
    msgs = msgs[msgs["issue"] <= day0].reset_index(drop=True)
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

    # The two heading orders are separate deliverables, so they get separate
    # frame directories and file stems rather than overwriting each other.
    suffix = "_swapped" if args.swap_headings else ""
    frame_dir = os.path.join(WORK_DIR, f"movie_{pcode}{suffix}")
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

    # Everything a frame needs, parked where a forked worker can reach it.
    _CTX.update(series=series, day0=day0, msgs=msgs, plot_days=plot_days,
                frame_dir=frame_dir, pcode=pcode, name=name, bbox=bbox,
                eth=eth, eth_simple=eth_simple, eth_outline=eth_outline,
                tgt=tgt, tgt_simple=tgt_simple, tgt_outline=tgt_outline,
                focus=focus, focus_pt=focus_pt,
                read_national=read_national, nat_ext=nat_ext,
                annotation=args.annotation, swap_headings=args.swap_headings,
                clim=clim_onset(name))
    frames = render_frames(_render_frame, days, args.jobs)

    stem = os.path.join(
        WORK_DIR, f"onset_movie_{pcode}_{name.replace(' ', '_')}{suffix}")
    imgs = [Image.open(f).convert("P", palette=Image.ADAPTIVE, colors=256)
            for f in frames]
    per = int(round(1000 / args.fps))
    # Every frame gets the same beat; only the last is held, before the loop
    # restarts.
    durations = [per] * len(imgs)
    durations[-1] = per * 3
    imgs[0].save(f"{stem}.gif", save_all=True, append_images=imgs[1:],
                 duration=durations, loop=0, disposal=2)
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
