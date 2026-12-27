"""
plot_message_progression.py
---------------------------
Onset verification plot for one woreda — three panels on one shared x axis:

  1. messages   the messages issued for the woreda as horizontal bars spanning the
                window each one covers, one row per issue date, shaded by the
                probability attached to the message. By default only the
                onset-imminent messages (`week1`, `week1+week2`) get a bar and the
                rest get a muted text label; --all-messages draws them all. Issue
                dates whose message was dropped (blank on the sheet) leave an empty
                row.
  2. rainfall   observed CHIRPS daily rainfall and its trailing 3-day accumulation.
                Observations only — no AIFS forecast, no MSWEP, no IMERG.
  3. climatology the ENACTS onset climatology for the woreda as a box-and-whisker
                (box = IQR, whiskers = p10-p90, tick = median), with one dot per
                season below it.

This season's CHIRPS onset date is drawn as a dotted vertical line across all three
panels, with a shaded padding band around it, so the messages, the rainfall that
drove them, and the historical spread all read against the same date.

The padding is per-woreda and asymmetric. It lives in `onset_padding.csv`, derived
from the `days_to_add_min` / `days_to_add_max` offsets on the onset sheet: a
negative min pads to the left, the max pads to the right, and the window always
runs from 0 to the max. A woreda whose offsets are unknown gets the onset line with
no band.

Run `--help` for the command line, or see USAGE.md. The input paths are the
constants below — a different machine points those at its own copies.

Use the onset conda env, which carries geopandas:
    /home/cfurlong/.conda/envs/ethobs/bin/python plot_message_progression.py --help
"""
import argparse
import sys
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle

REPO_UTILS = Path("/net/monsoon/operational/monsoon-onset/IMERG/utils")
sys.path.insert(0, str(REPO_UTILS))

from ethiopia.onset_monitoring.config import (  # noqa: E402
    CLIM_ONSET_PCTL_EARLY, CLIM_ONSET_PCTL_LATE, DPI, PLOT_COLORS, REF_ACCUM_MM,
    REF_DAILY_MM, ROLLING_DAYS, plot_obs_days,
)
from ethiopia.onset_monitoring.plots import common  # noqa: E402

# ── Inputs / outputs ───────────────────────────────────────────────────────────
REPO = Path(__file__).resolve().parent

# Inputs are READ-ONLY and come only from cfurlong's data directory -- the same
# canonical vintage stats_final/message_scoring.py scores against. Nothing is ever
# written back there.
DATA          = Path("/home/cfurlong/ethiopia/data")
MESSAGE_CSV   = DATA / "onset_info" / "message_progression_update.csv"

# Outputs live in this repo, anchored on the repo rather than the cwd so the PNG
# lands in the same place wherever the script is invoked from.
OUT_DIR       = REPO / "output"
# Derived, not upstream: onset_padding.csv is built from the sheet's own
# days_to_add_min/max, so it is a repo artefact and is kept out of OUT_DIR to
# avoid a generated input sitting among the plots.
PADDING_CSV   = REPO / "onset_padding.csv"
MESSAGE_YEAR  = 2026          # the sheet's issue-date headers carry no year

# The onset features table (this season's onset date) is written into the run's
# dated output directory, not the managed cache.
RUN_OUTPUT_ROOT = Path("/net/monsoon/operational/monsoon-onset/IMERG/output/ethiopia")

# ENACTS onset climatology, keyed by woreda name (`id`), one row per season. The
# 'imd_' filename is legacy — this is the ENACTS source (same mapping as
# plot_onset_distribution.py).
# One source only. The shared-mount file of the same name is a different vintage
# (see the note in stats_final/message_scoring.py), so falling back to it would
# quietly draw a climatology that disagrees with the scored tables.
ENACTS_CLIM_PKL = [DATA / "imd_clim_mok_date_wide.pkl"]

# ── Message panel ──────────────────────────────────────────────────────────────
# The window each message covers, as (start, end, open_ended) day offsets from the
# issue date. `week1` means days 1-7 after issue, `week2+week3` days 8-21, and so
# on. `week4+later` has no closing edge, so it is drawn to a nominal 35 days with an
# arrow marking that it runs on. `uncertain` names no window and never gets a bar.
MESSAGE_WINDOW = {
    "week1":       (0, 7, False),
    "week1+week2": (0, 14, False),
    "week2+week3": (7, 21, False),
    "week3+week4": (14, 28, False),
    "week4+later": (21, 35, True),
}
MESSAGE_SHORT = {"week1": "W1", "week1+week2": "W1+W2", "week2+week3": "W2+W3",
                 "week3+week4": "W3+W4", "week4+later": "W4+"}

# Drawn by default: the onset-imminent messages. --all-messages widens this to every
# message in MESSAGE_WINDOW; the rest keep their muted text label either way.
IMMINENT_MESSAGES = ("week1", "week1+week2")

# Probability is a magnitude, so it gets one sequential hue, light -> dark. The ends
# of the ramp are trimmed: the palest steps wash out against white, the darkest
# swallow the label.
PROB_CMAP = plt.get_cmap("Blues")
PROB_LO, PROB_HI = 60.0, 100.0     # colour-scale limits (sheet values run 65-95)
_RAMP_LO, _RAMP_HI = 0.28, 0.90    # usable slice of the ramp
BAR_HEIGHT = 0.62

# ── Ink ────────────────────────────────────────────────────────────────────────
MUTED_INK   = "0.55"
ENACTS_INK  = "#eb6834"   # matches plot_onset_distribution.py
ONSET_INK   = PLOT_COLORS["chirps"]["line"]   # the onset is a CHIRPS-derived date

# ── Panel geometry (inches) ────────────────────────────────────────────────────
# Fixed margins rather than tight_layout, which sizes each panel to its own labels
# and so can leave the three on different x extents — the one thing this plot must
# not do, since reading across them is the whole point.
MSG_ROW_IN, TS_IN, CLIM_IN = 0.30, 4.0, 0.85
TOP_PAD_IN, BOT_PAD_IN, GAP_IN = 0.85, 0.80, 0.30
FIG_W, MARGIN_L, MARGIN_R = 13.0, 0.062, 0.995


def _prob_color(prob):
    frac = float(np.clip((prob - PROB_LO) / (PROB_HI - PROB_LO), 0, 1))
    return PROB_CMAP(_RAMP_LO + frac * (_RAMP_HI - _RAMP_LO)), frac


# ── Data ───────────────────────────────────────────────────────────────────────
def load_messages(pcode, path=MESSAGE_CSV, year=MESSAGE_YEAR):
    """Return [(issue_date, message, probability)] for one woreda, in issue order.

    The sheet holds two blocks against the same issue-date headers — messages first,
    then probabilities — so pandas suffixes the second block's headers with '.1'.
    The issue-date columns are found by parsing the headers as dates and stopping at
    the first that is not one, which is what separates the two blocks whether the
    columns between them are blank or named.

    A blank message cell is a *dropped* message: that issue date gets no bar and no
    label, even where a probability is still recorded against it.
    """
    df = pd.read_csv(path, dtype=str)
    row = df[df["woreda_pcode"] == pcode]
    if row.empty:
        raise SystemExit(f"{pcode} not found in {path}")
    row = row.iloc[0]

    cols = list(df.columns)
    heads = []
    for c in cols[cols.index("woreda_name") + 1:]:
        try:
            pd.Timestamp(f"{c}-{year}")
        except ValueError:
            break
        heads.append(c)

    out = []
    for h in heads:
        msg, prob = row.get(h), row.get(f"{h}.1")
        out.append((pd.Timestamp(f"{h}-{year}"),
                    None if pd.isna(msg) else str(msg).strip(),
                    None if pd.isna(prob) else float(prob)))
    return sorted(out, key=lambda r: r[0])


def latest_run(on_or_before=None):
    """Date of the newest onset run that has a features table, at or before a date.

    The pipeline does not necessarily run on the day this script does, so the plot
    anchors to the most recent run rather than to the calendar — that keeps the
    'today' marker, the onset date and the plotted observation window consistent
    with each other.
    """
    runs = []
    for d in RUN_OUTPUT_ROOT.iterdir():
        if not (d / "woreda_onset_features.csv").exists():
            continue
        try:
            runs.append(pd.Timestamp(d.name))
        except ValueError:
            continue
    if on_or_before is not None:
        runs = [r for r in runs if r <= pd.Timestamp(on_or_before)]
    if not runs:
        raise SystemExit(f"no onset run with a features table under {RUN_OUTPUT_ROOT}")
    return max(runs)


def load_features(run):
    """That run's onset features table (source of the season's CHIRPS onset date)."""
    return pd.read_csv(RUN_OUTPUT_ROOT / f"{run:%Y%m%d}" / "woreda_onset_features.csv")


def onset_date(features, pcode):
    """This season's CHIRPS onset date for one woreda, or None if it has not onset."""
    row = features[features["adm3_pcode"] == pcode]
    if row.empty or pd.isna(row.iloc[0].get("onset_date")):
        return None
    return pd.Timestamp(row.iloc[0]["onset_date"])


def onset_padding(pcode, path=PADDING_CSV):
    """(left, right) padding in days around the onset date, or None if unknown.

    The two sides are independent — see the header note on how they come off the
    sheet's min/max offsets. A blank row means "not known for this woreda" and is
    deliberately not defaulted to some other woreda's value; (0, 0) is a real
    answer meaning "no padding", which is what a min beyond 14 days resolves to.
    """
    if not Path(path).exists():
        return None
    pad = pd.read_csv(path)
    row = pad[pad["adm3_pcode"] == pcode]
    if row.empty or row.iloc[0][["pad_left_days", "pad_right_days"]].isna().any():
        return None
    return float(row.iloc[0]["pad_left_days"]), float(row.iloc[0]["pad_right_days"])


def enacts_onsets(name, year=MESSAGE_YEAR):
    """ENACTS onset dates for one woreda, every season, mapped onto `year`.

    Mapping month/day onto a common year (rather than going via day-of-year) keeps
    leap seasons from shifting a day relative to the rest.
    """
    path = next((p for p in ENACTS_CLIM_PKL if p.exists()), None)
    if path is None:
        return None, None
    df = pd.read_pickle(path)
    sub = df[df["id"] == name].dropna(subset=["mr_onset_date"])
    if sub.empty:
        return None, None
    dates = pd.to_datetime(sub["mr_onset_date"])
    mapped = pd.to_datetime(
        {"year": year, "month": dates.dt.month, "day": dates.dt.day})
    return mapped.sort_values().reset_index(drop=True), (
        int(dates.dt.year.min()), int(dates.dt.year.max()))


def load_chirps(pcode):
    """CHIRPS daily series for one woreda: final, with prelim under it."""
    return common.merge_prefer(
        common.series_map(common.load_store("chirps_final")),
        common.series_map(common.load_store("chirps_prelim")),
    ).get(pcode)


def onset_window_end(onset, padding):
    """Last day of the onset window: the onset date plus its right-hand padding."""
    if onset is None:
        return None
    return onset + pd.Timedelta(days=padding[1] if padding else 0)


def apply_stop_round(messages, spec, window_end):
    """Trim the issue rounds to `spec`, returning the rounds to plot.

    `spec` is one of:
      "onset"  drop every round issued after the end of the onset window (default).
               A woreda with no onset date keeps every round, since there is no
               window to stop at.
      "all"    keep every round on the sheet.
      N        keep the first N rounds (1-based).
      a date   keep rounds issued on or before it, as a round label off the sheet
               ("14-Jul") or an ISO date ("2026-07-14").

    May return an empty list — for a woreda whose onset landed on or before the
    first issue round, every round is issued after the onset window. The panel says
    so rather than falling back to a round the rule excluded.
    """
    if spec is None or str(spec).lower() == "all":
        return messages

    spec = str(spec)
    if spec.lower() == "onset":
        if window_end is None:
            return messages
        cut = window_end
    elif spec.isdigit():
        return messages[:max(int(spec), 1)]
    else:
        for text in (spec, f"{spec}-{MESSAGE_YEAR}"):
            try:
                cut = pd.Timestamp(text)
                break
            except ValueError:
                continue
        else:
            raise SystemExit(f"--stop-round: cannot read {spec!r} as a round or date")

    return [m for m in messages if m[0] <= cut]


# ── Panels ─────────────────────────────────────────────────────────────────────
def draw_message_panel(ax, messages, today=None, windows=None):
    """Stacked message bars — one row per issue date, earliest at the top.

    `windows` selects which messages get a bar, as a {message: (start, end, open)}
    subset of MESSAGE_WINDOW; anything outside it falls back to a text label.
    """
    windows = MESSAGE_WINDOW if windows is None else windows
    n = len(messages)
    if n == 0:
        ax.set_ylim(-0.5, 0.5)
        ax.set_yticks([])
        ax.set_ylabel("Issued", fontsize=8)
        ax.tick_params(axis="x", which="both", labelbottom=False, length=0)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("0.8")
        ax.text(0.5, 0.5, "every issue round falls after the onset window "
                          "— use --stop-round all to see them",
                transform=ax.transAxes, ha="center", va="center", fontsize=8,
                color=MUTED_INK, style="italic")
        if today is not None:
            ax.axvline(pd.Timestamp(today), color="0.35", ls="--", lw=1.4, zorder=1)
        return
    for i, (issue, msg, prob) in enumerate(messages):
        x0 = mdates.date2num(issue.to_pydatetime())
        ax.axvline(x0, color="0.85", ls=":", lw=0.8, zorder=1)

        if msg not in windows:
            if msg:
                ax.text(x0 + 0.6, i, msg, va="center", ha="left", fontsize=6.5,
                        color=MUTED_INK, style="italic", zorder=3)
            continue

        start, end, open_ended = windows[msg]
        color, frac = _prob_color(prob if prob is not None else PROB_LO)
        ax.barh(i, end - start, left=x0 + start, height=BAR_HEIGHT, color=color,
                edgecolor="white", lw=0.8, zorder=2)
        label = MESSAGE_SHORT[msg] + (f"  {prob:.0f}%" if prob is not None else "")
        ax.text(x0 + (start + end) / 2, i, label, va="center", ha="center",
                fontsize=6.5, color=("white" if frac > 0.55 else "0.15"), zorder=4)
        if open_ended:
            ax.plot(x0 + end + 1.2, i, marker=">", ms=4, color=color, zorder=4,
                    clip_on=False)

    if today is not None:
        ax.axvline(pd.Timestamp(today), color="0.35", ls="--", lw=1.4, zorder=1)

    ax.set_ylim(n - 0.5, -0.5)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{d:%d %b}" for d, _, _ in messages], fontsize=7)
    ax.set_ylabel("Issued", fontsize=8)
    ax.tick_params(axis="x", which="both", labelbottom=False, length=0)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("0.8")


def draw_timeseries(ax, chirps, today, roll=ROLLING_DAYS):
    """Observed CHIRPS only: daily bars plus the trailing accumulation line."""
    today = pd.Timestamp(today)
    start = today - pd.Timedelta(days=plot_obs_days(today.date()) - 1)
    if chirps is None or chirps.empty:
        raise SystemExit("no CHIRPS data for this woreda")

    c = PLOT_COLORS["chirps"]
    daily = chirps[chirps.index >= start]
    # Accumulation is computed on the full series then clipped, so the window's
    # first days still draw on the days just before it.
    accum = common.rolling_accum(chirps, roll)
    accum = accum[accum.index >= start]

    ax.bar(mdates.date2num(daily.index.to_pydatetime()), daily.values, width=0.8,
           color=c["bar"], label=c["label"], zorder=2)
    ax.plot(accum.index, accum.values, color=c["line"], lw=1.8, marker="o", ms=2.5,
            zorder=4, label=f"{c['label']} {roll}-day accum.")

    ax.axvline(today, color="0.35", ls="--", lw=1.4, zorder=5, label="run day")
    ax.axhline(REF_DAILY_MM, color="0.5", ls=":", lw=1.0, zorder=1,
               label=f"{REF_DAILY_MM:g} mm daily")
    ax.axhline(REF_ACCUM_MM, color="0.5", ls="-.", lw=1.0, zorder=1,
               label=f"{REF_ACCUM_MM:g} mm accum.")

    ymax = max(float(np.nanmax(daily.values)),
               float(np.nanmax(accum.values)) if accum.notna().any() else 0.0)
    ax.set_xlim(mdates.date2num(start.to_pydatetime()) - 0.6,
                mdates.date2num(today.to_pydatetime()) + 0.6)
    ax.set_ylim(0, (ymax or 1.0) * 1.1)
    ax.set_ylabel("Rainfall (mm)")
    ax.grid(axis="y", ls=":", alpha=0.4)


def draw_clim_panel(ax, onsets, years, pctl_lo=CLIM_ONSET_PCTL_EARLY,
                    pctl_hi=CLIM_ONSET_PCTL_LATE):
    """ENACTS onset climatology as a box-and-whisker, with one dot per season.

    Box spans the IQR, whiskers the p{lo}-p{hi} range (the same percentiles the
    pipeline calls the early/late climatological onset), tick at the median. The
    season dots keep the full historical range visible, which the box alone hides.
    """
    ax.set_ylim(-1.0, 0.75)
    ax.set_yticks([])
    ax.set_ylabel("ENACTS\nonset clim.", fontsize=8)
    ax.tick_params(axis="x", which="both", labelbottom=False, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("0.8")

    if onsets is None or len(onsets) < 3:
        ax.text(0.5, 0.0, "no ENACTS onset climatology for this woreda",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=8, color=MUTED_INK, style="italic")
        return

    x = mdates.date2num(onsets.dt.to_pydatetime())
    lo, q1, med, q3, hi = np.percentile(x, [pctl_lo, 25, 50, 75, pctl_hi])
    y, h = 0.15, 0.42

    ax.plot([lo, hi], [y, y], color=ENACTS_INK, lw=1.2, zorder=2)
    for cap in (lo, hi):
        ax.plot([cap, cap], [y - h / 3, y + h / 3], color=ENACTS_INK, lw=1.2,
                zorder=2)
    ax.add_patch(Rectangle((q1, y - h / 2), q3 - q1, h, facecolor=ENACTS_INK,
                           alpha=0.22, edgecolor=ENACTS_INK, lw=1.2, zorder=3))
    ax.plot([med, med], [y - h / 2, y + h / 2], color=ENACTS_INK, lw=2.2, zorder=4)
    ax.plot(x, np.full(len(x), -0.55), "o", ms=3.4, mfc=ENACTS_INK, mec="white",
            mew=0.6, alpha=0.65, zorder=3)



def mark_onset(ax, onset, padding):
    """This season's CHIRPS onset date, with its padding band, on one panel."""
    if onset is None:
        return
    if padding and any(padding):
        left, right = padding
        ax.axvspan(onset - pd.Timedelta(days=left), onset + pd.Timedelta(days=right),
                   color=ONSET_INK, alpha=0.10, lw=0, zorder=0)
    ax.axvline(onset, color=ONSET_INK, ls=":", lw=1.8, zorder=6)





# ── Figure ─────────────────────────────────────────────────────────────────────
def build(pcode, today=None, out_dir=OUT_DIR, stop_round="onset",
          all_messages=False, onset_window=True):
    """Render one woreda's plot and return the path written.

    pcode          woreda admin code (adm3 pcode), required.
    stop_round     see apply_stop_round; "onset" (default) stops after the end of
                   the onset window.
    all_messages   draw a bar for every message type, not just the imminent ones.
    onset_window   draw the onset date and its padding band (default True). The
                   stop-round rule still uses the onset window either way — it
                   decides which rounds are relevant, not what is drawn.
    """
    today = pd.Timestamp(today) if today else latest_run(date.today())
    features = load_features(today)
    name = common.woreda_names().get(pcode, pcode)
    onset = onset_date(features, pcode)
    padding = onset_padding(pcode)
    onsets, years = enacts_onsets(name)

    messages = apply_stop_round(load_messages(pcode), stop_round,
                                onset_window_end(onset, padding))
    windows = (MESSAGE_WINDOW if all_messages
               else {k: MESSAGE_WINDOW[k] for k in IMMINENT_MESSAGES})

    msg_h = MSG_ROW_IN * max(len(messages), 2)   # floor leaves room for the note
    panels = [msg_h, TS_IN, CLIM_IN]
    fig_h = sum(panels) + 2 * GAP_IN + TOP_PAD_IN + BOT_PAD_IN
    fig = plt.figure(figsize=(FIG_W, fig_h))
    gs = fig.add_gridspec(3, 1, height_ratios=panels)
    ax_ts = fig.add_subplot(gs[1])          # owns the x limits the others share
    ax_msg = fig.add_subplot(gs[0], sharex=ax_ts)
    ax_clim = fig.add_subplot(gs[2], sharex=ax_ts)

    draw_timeseries(ax_ts, load_chirps(pcode), today)
    draw_message_panel(ax_msg, messages, today=today, windows=windows)
    draw_clim_panel(ax_clim, onsets, years)
    if onset_window:
        for ax in (ax_msg, ax_ts, ax_clim):
            mark_onset(ax, onset, padding)

    # Date axis lives on the bottom panel now that it is the lowest one.
    ax_clim.tick_params(axis="x", which="major", labelbottom=True, labelsize=8,
                        length=3)
    ax_clim.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax_clim.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax_clim.xaxis.set_minor_locator(mdates.DayLocator())
    ax_clim.tick_params(axis="x", which="minor", length=2)
    plt.setp(ax_clim.get_xticklabels(), rotation=45, ha="right",
             rotation_mode="anchor")
    ax_ts.tick_params(axis="x", which="both", labelbottom=False)

    handles, labels = ax_ts.get_legend_handles_labels()
    if onset is not None and onset_window:
        handles.append(plt.Line2D([], [], color=ONSET_INK, ls=":", lw=1.8))
        labels.append(f"2026 CHIRPS onset ({onset:%d %b})")
        if padding and any(padding):
            left, right = padding
            handles.append(Patch(facecolor=ONSET_INK, alpha=0.10))
            span = f"−{left:g}" if left else "0"
            labels.append(f"onset padding ({span} to +{right:g} d)")
    ax_ts.legend(handles, labels, loc="upper left", fontsize=7.5, ncol=3,
                 framealpha=0.9)

    fig.suptitle(f"{name}  ({pcode}) — onset messages vs. observed CHIRPS rainfall "
                 f"(run {today:%d %b %Y})", fontsize=11, y=1 - 0.22 / fig_h)
    if not onset_window:
        pass
    elif onset is None:
        fig.text(0.5, 1 - 0.60 / fig_h, "no 2026 CHIRPS onset date for this woreda",
                 ha="center", va="top", fontsize=8.5, color=MUTED_INK)
    elif padding is None:
        fig.text(0.5, 1 - 0.60 / fig_h,
                 "padding not known for this woreda — onset date shown without a "
                 "band", ha="center", va="top", fontsize=8.5, color=MUTED_INK)
    elif not any(padding):
        fig.text(0.5, 1 - 0.60 / fig_h,
                 "no padding for this woreda (offsets beyond the 14-day window)",
                 ha="center", va="top", fontsize=8.5, color=MUTED_INK)

    fig.subplots_adjust(left=MARGIN_L, right=MARGIN_R,
                        top=1 - TOP_PAD_IN / fig_h, bottom=BOT_PAD_IN / fig_h,
                        hspace=GAP_IN / (sum(panels) / len(panels)))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{common.slug(name)}_{pcode}_messages.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


# ── Command line ───────────────────────────────────────────────────────────────
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="plot_message_progression.py",
        description="Onset verification plot for one woreda: messages issued, "
                    "observed CHIRPS rainfall, and the ENACTS onset climatology.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Input paths are constants at the top of the script.")
    p.add_argument("woreda_pos", nargs="?", metavar="ADM_CODE",
                   help=argparse.SUPPRESS)          # positional form of --woreda
    p.add_argument("-w", "--woreda", metavar="ADM_CODE", default=None,
                   help="woreda admin code (adm3 pcode), e.g. ET040503. Required; "
                        "may also be given as a bare positional argument.")
    p.add_argument("--stop-round", metavar="ROUND", default="onset",
                   help="last issue round to plot: 'onset' (default — stop after "
                        "the end of the onset window), 'all', a count of rounds "
                        "(e.g. 5), or a round label / date (e.g. 14-Jul, "
                        "2026-07-14)")
    p.add_argument("--all-messages", action="store_true",
                   help="draw a bar for every message type (week2+week3, "
                        "week3+week4, week4+later as well); default is week1 and "
                        "week1+week2 only")
    p.add_argument("--no-onset-window", action="store_true",
                   help="hide the onset date line and its padding band; default is "
                        "to show them")
    p.add_argument("-o", "--out-dir", metavar="DIR", default=OUT_DIR,
                   help=f"where to write the PNG (default: {OUT_DIR})")
    a = p.parse_args(argv)
    a.pcode = a.woreda or a.woreda_pos
    if not a.pcode:
        p.error("a woreda admin code is required (-w ET040503, or as a positional)")
    return a


def main(argv=None):
    a = parse_args(argv)
    print(build(a.pcode, out_dir=a.out_dir, stop_round=a.stop_round,
                all_messages=a.all_messages,
                onset_window=not a.no_onset_window))


if __name__ == "__main__":
    main()
