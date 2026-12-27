#!/usr/bin/env python
"""
message_scoring.py
------------------
Standalone scoring of the Ethiopia 2026 onset messages against a padded onset
window. Self-contained: no imports from the exploratory `stats/` package.

Produces
    table1_contingency.csv        hits / false alarms / misses, with denominators
    table2_miss_breakdown.csv     why each missed woreda was missed
    table3_by_label.csv           per-message-label contingency
    msg_false_alarm_forest.png    how far off the false alarms were

Scope
    * All ten forecast rounds: the seven that were disseminated plus the
      reconstructed 12/19/26-May rounds. The May messages were NEVER SENT -- they
      are blend output replayed through the operational selection rule -- so these
      numbers describe what the system could have delivered from 12 May, not what
      farmers received.
    * `week4+later` is excluded everywhere. It is the only open-ended label, so
      overlap with a late onset is close to automatic; including it inflates every
      rate. Its bin ("later") is dropped with it, otherwise no message could name
      bin 5 and it would contribute nothing but misses.

Run
    /home/cfurlong/.conda/envs/op_test/bin/python message_scoring.py
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── Configuration ─────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
REPO = HERE.parent

# ── Inputs: READ-ONLY, and only ever from cfurlong's data directory ───────────
# This is the canonical vintage the published tables were computed from: the two
# pickles together give the documented 178 clipped woredas and a true p75 reaching
# +122. Copies of the same filenames sit on the shared mount, but they are a
# DIFFERENT vintage (102 and +87.5), and mixing one source with the other gives
# neither (117 or 142). So both pickles are read from this one directory and are
# never substituted individually. Nothing here is ever written to.
DATA = Path("/home/cfurlong/ethiopia/data")
SHEET = DATA / "onset_info" / "message_progression_update.csv"
# Historical onset dates, used only to recover the UNCAPPED product-offset
# quantiles for --clipped true (the sheet's own days_to_add_max is pre-capped).
ENACTS_PKL = DATA / "imd_clim_mok_date_wide.pkl"
CHIRPS_PKL = DATA / "chirps_clim_mok_date_wide.pkl"

# ── Outputs: always inside this repo, never beside the inputs ─────────────────
# Anchored on the repo rather than the cwd, so the scope directories land in the
# same place no matter where the script is invoked from.
OUTDIR = REPO / "output" / "stats_final"

# Column label in the sheet -> forecast init actually used.
SENT_ROUNDS = {"1-Jun": "2026-06-01", "9-Jun": "2026-06-09", "16-Jun": "2026-06-15",
               "23-Jun": "2026-06-23", "30-Jun": "2026-06-30", "7-Jul": "2026-07-07",
               "14-Jul": "2026-07-14"}
# Rounds that produced blend output but were never disseminated. Stored in the
# sheet as `{round}_msg` / `{round}_prob` by add_may_rounds.py.
UNSENT_ROUNDS = {"12-May": "2026-05-12", "19-May": "2026-05-19", "26-May": "2026-05-26"}

# Which weekly bins each message names. Bin k covers init+7(k-1)+1 .. init+7k.
LABEL_BINS = {"week1": [1], "week1+week2": [1, 2], "week2+week3": [2, 3],
              "week3+week4": [3, 4], "week4+later": [4, 5], "uncertain": []}
LABELS = ["week1", "week1+week2", "week2+week3", "week3+week4"]
BINS = [1, 2, 3, 4]          # bounded horizon; bin 5 ("later") is excluded
PAD_CAP = 14                 # clip the per-woreda onset padding to +/- this
DROP_LABELS = ["week4+later"]


# ── Core geometry ─────────────────────────────────────────────────────────────
def bin_span(init, k):
    """Inclusive date span of weekly bin k, relative to a forecast init."""
    return (init + pd.Timedelta(days=7 * (k - 1) + 1),
            init + pd.Timedelta(days=7 * k))


def message_span(init, bins):
    """Date span covered by the bins a message names."""
    lo = min(bin_span(init, k)[0] for k in bins)
    hi = max(bin_span(init, k)[1] for k in bins)
    return lo, hi


def true_offsets(enacts=ENACTS_PKL, chirps=CHIRPS_PKL):
    """
    Per-woreda p25/p75 of (ENACTS - CHIRPS) onset, UNCAPPED.

    The sheet's `days_to_add_min`/`_max` are these same quantiles but with the
    upper end already truncated at +14 (193 of 315 woredas sit exactly there,
    while the true p75 reaches +122). Recovering them is the only way to ask
    "would this window have exceeded the cap if the cap did not exist".
    """
    en = pd.read_pickle(enacts)[["id", "year", "mr_onset_date"]]
    ch = pd.read_pickle(chirps)[["id", "year", "mr_onset_date"]]
    en.columns = ["id", "year", "enacts"]
    ch.columns = ["id", "year", "chirps"]
    m = en.merge(ch, on=["id", "year"], how="inner")
    for c in ("enacts", "chirps"):
        m[c] = pd.to_datetime(m[c], errors="coerce")
    m = m.dropna(subset=["enacts", "chirps"])
    m["delta"] = (m.enacts - m.chirps).dt.days
    q = m.groupby("id").delta.quantile([0.25, 0.75]).unstack()
    q.columns = ["true_p25", "true_p75"]
    return q.reset_index().rename(columns={"id": "woreda_name"})


def load_messages(sheet=SHEET, clipped="degenerate"):
    """
    One row per (woreda, round), with the truth window attached.

    The truth window is the CHIRPS onset date padded by that woreda's own
    p25/p75 of the historical (ENACTS - CHIRPS) onset difference, capped at 14
    days and anchored so the window always contains the CHIRPS onset date. It is
    EPISTEMIC: onset happened on one date, and the width is how far the two
    rainfall products disagree about which.
    """
    d = pd.read_csv(sheet)
    meta_cols = ["woreda_pcode", "woreda_name", "days_to_add_min", "days_to_add_max",
                 "chirps_observed", "stop_round"]
    meta = d[meta_cols].copy()

    frames = []
    # Sent rounds sit in fixed positions: labels in columns 2:9, confidences 11:18.
    msg = d.iloc[:, 2:9].copy(); msg.columns = list(SENT_ROUNDS)
    conf = d.iloc[:, 11:18].copy(); conf.columns = list(SENT_ROUNDS)
    for r in SENT_ROUNDS:
        f = meta.copy()
        f["round"], f["label"] = r, msg[r].to_numpy()
        f["confidence"] = pd.to_numeric(conf[r], errors="coerce").to_numpy()
        f["sent"] = True
        frames.append(f)
    for r in UNSENT_ROUNDS:
        # The message column is `{r}_msg` in message_progression_update.csv but a
        # bare `{r}` in the _v2 sheet. Skipping it silently would collapse every
        # `--may include` scope onto the `exclude` numbers, so accept either name.
        msg_col = next((c for c in (f"{r}_msg", r) if c in d.columns), None)
        if msg_col is None or f"{r}_prob" not in d.columns:
            continue
        f = meta.copy()
        f["round"], f["label"] = r, d[msg_col].to_numpy()
        f["confidence"] = pd.to_numeric(d[f"{r}_prob"], errors="coerce").to_numpy()
        f["sent"] = False
        frames.append(f)
    long = pd.concat(frames, ignore_index=True)

    inits = {**SENT_ROUNDS, **UNSENT_ROUNDS}
    long["init"] = pd.to_datetime(long["round"].map(inits))
    # `stop_round` is 1-indexed into the seven sent rounds (minimum 4). Unsent
    # rounds precede all of them and take 0, -1, -2, so they are never truncated.
    order = {r: i + 1 for i, r in enumerate(SENT_ROUNDS)}
    order.update({r: i - len(UNSENT_ROUNDS) + 1 for i, r in enumerate(UNSENT_ROUNDS)})
    long["round_no"] = long["round"].map(order)
    stop = pd.to_numeric(long["stop_round"], errors="coerce")
    long["stopped"] = stop.notna() & (long["round_no"] >= stop)

    onset = pd.to_datetime(long["chirps_observed"], errors="coerce")
    raw_lo = pd.to_numeric(long["days_to_add_min"], errors="coerce")
    raw_hi = pd.to_numeric(long["days_to_add_max"], errors="coerce")
    long["onset"] = onset
    # ANCHORED ON DAY 0: the window always contains the CHIRPS onset date. Only a
    # NEGATIVE lower offset moves the start earlier; a positive one is ignored,
    # so the window never opens after the date it is anchored to. The upper end
    # is floored at 0 for the same reason.
    long["win_lo"] = onset + pd.to_timedelta(raw_lo.clip(-PAD_CAP, 0), unit="D")
    long["win_hi"] = onset + pd.to_timedelta(raw_hi.clip(0, PAD_CAP), unit="D")

    # Woredas whose raw LOWER offset already reaches the cap: the product
    # disagreement is entirely beyond +14, so the lower quantile carries no usable
    # information. Anchoring pulls their start back to day 0 rather than letting
    # the window collapse to a single day at +14, which is what plain clipping
    # did. The `--clipped` policy decides whether to keep them on that anchor or
    # drop them.
    long["lower_offset_capped"] = raw_lo.notna() & (raw_lo >= PAD_CAP)

    # `excluded_woreda` marks whichever clipping policy is in force.
    if clipped == "keep":
        long["excluded_woreda"] = False
    elif clipped == "degenerate":
        long["excluded_woreda"] = long["lower_offset_capped"]
    elif clipped == "true":
        t = true_offsets()
        long = long.merge(t, on="woreda_name", how="left")
        long["excluded_woreda"] = (
            (long["true_p25"].abs() > PAD_CAP) | (long["true_p75"].abs() > PAD_CAP)
        ).fillna(False) | long["lower_offset_capped"]
    else:
        raise ValueError(f"unknown clipped policy {clipped!r}")

    long = long[long["label"].notna()].copy()
    return long


def apply_filters(long):
    """
    Drop stopped rounds, woredas that never onset, woredas whose window is a
    clipping artefact, and messages issued after the window closed.
    """
    long = long[~long["stopped"]]
    long = long[long["win_lo"].notna() & long["win_hi"].notna()]
    long = long[~long["excluded_woreda"]]          # clipping policy, see load_messages
    # A message issued after the window closed is about an event that already
    # happened; it is not a forecast.
    long = long[long["init"] <= long["win_hi"]]
    return long[~long["label"].isin(DROP_LABELS)].copy()


def score_messages(long):
    """
    Per-message outcome.

        hit          the span the message named overlaps the onset window
        false_alarm  it does not -- an alarm raised for the wrong time
        uncertain    no period was named, so neither

    `err_days` is the signed gap to the window: 0 on a hit, positive when onset
    came later than the message said, negative when earlier.
    """
    out, err = [], []
    for r in long.itertuples():
        named = sorted(set(LABEL_BINS.get(r.label, [])) & set(BINS))
        if not named:
            out.append("uncertain"); err.append(np.nan); continue
        lo, hi = message_span(r.init, named)
        if (lo <= r.win_hi) and (hi >= r.win_lo):
            out.append("hit"); err.append(0)
        else:
            out.append("false_alarm")
            err.append((r.win_lo - hi).days if hi < r.win_lo else -(lo - r.win_hi).days)
    return long.assign(outcome=out, err_days=err)


def cap_in_window(scored, policy="cap"):
    """
    Limit how much credit a woreda can earn from messages issued once its onset
    window has already opened.

    A message initialised after `win_lo` is competing with an event that may
    already have happened -- the window is open, so an overlap is cheap. Under
    `cap` (default) at most ONE such message can score a hit per woreda, the
    earliest; any further in-window hits are discarded. Messages initialised
    before `win_lo` are untouched, and in-window FALSE ALARMS are always kept.

    That asymmetry is deliberate but worth naming: capping hits and not false
    alarms biases the rates down slightly. Scoring the whole in-window block as a
    single outcome instead moves containment by under 0.005, so the choice is not
    load-bearing.
    """
    scored = scored.copy()
    scored["in_window"] = scored["init"] > scored["win_lo"]
    if policy == "all":
        scored["discarded"] = False
        return scored

    drop = []
    for _, g in scored.groupby("woreda_pcode", sort=False):
        hits = g.index[g["in_window"] & (g["outcome"] == "hit")]
        if len(hits) > 1:
            order = g.loc[hits].sort_values("init").index
            drop.extend(order[1:])          # keep the earliest, discard the rest
    scored["discarded"] = scored.index.isin(drop)
    return scored


def score_woredas(scored):
    """
    Per-woreda outcome. A miss only exists at this level: it takes every round
    failing to produce one.

        touched         at least one message named a period overlapping the window
        miss_no_window  no bounded window was ever named. NOTE this is not the
                        same as silence: `week4+later` is dropped before scoring,
                        so a woreda told "onset in three weeks or more" in every
                        round lands here too. In the default scope 89 of the 93
                        are that case and only 4 were genuinely `uncertain`-only.
        miss_wrong      a bounded window was named, but none ever overlapped
        not_coverable   the window never fell inside any round's 4-week horizon,
                        so no message could have named it
    """
    rows = []
    for pcode, g in scored.groupby("woreda_pcode"):
        coverable = False
        for r in g.itertuples():
            h_lo = bin_span(r.init, min(BINS))[0]
            h_hi = bin_span(r.init, max(BINS))[1]
            if (h_lo <= r.win_hi) and (h_hi >= r.win_lo):
                coverable = True
                break
        committed = g[g["outcome"] != "uncertain"]
        touched = (committed["outcome"] == "hit").any()
        rows.append({
            "woreda_pcode": pcode, "woreda_name": g["woreda_name"].iloc[0],
            "coverable": coverable,
            "outcome": ("not_coverable" if not coverable else
                        "touched" if touched else
                        "miss_no_window" if len(committed) == 0 else "miss_wrong"),
            "n_committed": len(committed),
        })
    return pd.DataFrame(rows)


# ── Tables ────────────────────────────────────────────────────────────────────
def table1(scored, woredas):
    """Hits and false alarms per message; misses per woreda."""
    com = scored[scored["outcome"] != "uncertain"]
    cov = woredas[woredas["coverable"]]
    hits = int((com["outcome"] == "hit").sum())
    fa = int((com["outcome"] == "false_alarm").sum())
    misses = int(cov["outcome"].str.startswith("miss").sum())
    return pd.DataFrame([
        {"metric": "Hits", "count": hits, "out_of": hits + fa, "unit": "messages",
         "rate": hits / (hits + fa)},
        {"metric": "False alarms", "count": fa, "out_of": hits + fa, "unit": "messages",
         "rate": fa / (hits + fa)},
        {"metric": "Misses", "count": misses, "out_of": len(cov), "unit": "woredas",
         "rate": misses / len(cov)},
    ])


def table2(woredas):
    """Why each missed woreda was missed."""
    cov = woredas[woredas["coverable"]]
    misses = int(cov["outcome"].str.startswith("miss").sum())
    return pd.DataFrame([
        {"reason": "no bounded window ever named "
                   "(`uncertain` or `week4+later` only)",
         "count": int((cov["outcome"] == "miss_no_window").sum()), "out_of": misses,
         "unit": "woredas"},
        {"reason": "named a bounded window, never right",
         "count": int((cov["outcome"] == "miss_wrong").sum()), "out_of": misses,
         "unit": "woredas"},
    ])


def table3(scored, woredas):
    """
    Per-label contingency.

    CSI needs a miss count, which is woreda-level and cannot be partitioned
    cleanly by label (a woreda receives different labels in different rounds).
    Here it counts woredas that received at least one message with this label and
    were never touched by ANY message, so woredas appear in several rows and the
    column does not sum.
    """
    com = scored[scored["outcome"] != "uncertain"]
    cov = set(woredas.loc[woredas["coverable"], "woreda_pcode"])
    missed = set(woredas.loc[woredas["outcome"].str.startswith("miss"), "woreda_pcode"])
    rows = []
    for lab in LABELS:
        g = com[com["label"] == lab]
        if not len(g):
            continue
        h = int((g["outcome"] == "hit").sum())
        f = int((g["outcome"] == "false_alarm").sum())
        m = len((set(g["woreda_pcode"]) & cov) & missed)
        rows.append({"label": lab, "n_msgs": len(g), "hits": h, "false_alarms": f,
                     "containment": h / (h + f), "FAR": f / (h + f),
                     "CSI": h / (h + f + m)})
    return pd.DataFrame(rows)


# ── Figure ────────────────────────────────────────────────────────────────────
def forest_plot(scored, path):
    """
    How far off the false alarms were, per label.

    Dot is the median signed error, the heavy bar its 90% bootstrap interval, the
    light bar the interquartile spread -- how well the median is pinned down
    versus how varied the failures actually were.
    """
    fa = scored[scored["outcome"] == "false_alarm"]
    labs = [l for l in LABELS if l in set(fa["label"])]
    rng = np.random.default_rng(20260819)

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    y = np.arange(len(labs))[::-1]
    ax.axvline(0, color="0.2", lw=1.3, zorder=2)
    for yi, lab in zip(y, labs):
        v = fa.loc[fa["label"] == lab, "err_days"].to_numpy(float)
        med = float(np.median(v))
        colr = "#c0392b" if med > 0 else "#2f6f9e"
        boot = np.median(rng.choice(v, (4000, len(v)), replace=True), axis=1)
        lo, hi = np.percentile(boot, [5, 95])
        q1, q3 = np.percentile(v, [25, 75])
        ax.plot([q1, q3], [yi, yi], color=colr, lw=3.5, alpha=0.28,
                solid_capstyle="butt", zorder=3)
        ax.plot([lo, hi], [yi, yi], color=colr, lw=2.6, solid_capstyle="butt", zorder=4)
        ax.plot([med], [yi], "o", color=colr, ms=10, mec="white", mew=1.6, zorder=5)
        ax.annotate(f"{med:+.0f} d", (hi, yi), xytext=(9, 0), textcoords="offset points",
                    va="center", fontsize=9.5, color="0.2")

    ax.set_yticks(y, [f"{l}\n{int((fa['label'] == l).sum())} false alarms" for l in labs],
                  fontsize=9)
    ax.set_xlabel("Signed gap between the named window and the onset window (days)\n"
                  "$\\leftarrow$ onset EARLIER than the message said       "
                  "onset LATER than the message said $\\rightarrow$")
    ax.set_title("How wrong were the false alarms?", loc="left",
                 fontsize=12, weight="bold", pad=16)
    ax.annotate("dot = median   heavy bar = 90% bootstrap CI of the median   "
                "light bar = interquartile range",
                (0, 1.015), xycoords="axes fraction", fontsize=8, color="0.45")
    ax.grid(axis="x", color="0.93", lw=0.7); ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.margins(x=0.1)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--may", choices=["include", "exclude"], default="include",
                    help="include the reconstructed 12/19/26-May rounds (never "
                         "disseminated) alongside the seven sent rounds")
    ap.add_argument("--in-window", dest="in_window", choices=["cap", "all"],
                    default="cap",
                    help="messages initialised after the onset window opens. "
                         "cap: at most one may score a hit per woreda, the "
                         "earliest (default). all: count every one")
    ap.add_argument("--clipped", choices=["keep", "degenerate", "true"],
                    default="degenerate",
                    help="which woredas to drop for padding that hits the +/-14 "
                         "cap. keep: none, they anchor at day 0. degenerate: drop "
                         "those whose raw LOWER offset reaches the cap (4 woredas). "
                         "true: drop any whose UNCAPPED offsets exceed the cap on "
                         "either side (178 woredas)")
    args = ap.parse_args()

    tag = f"may-{args.may}_clipped-{args.clipped}_inwindow-{args.in_window}"
    outdir = OUTDIR / tag
    outdir.mkdir(parents=True, exist_ok=True)

    long = load_messages(clipped=args.clipped)
    if args.may == "exclude":
        long = long[long["sent"]]
    scored = cap_in_window(score_messages(apply_filters(long)), args.in_window)
    n_drop = int(scored["discarded"].sum())
    scored = scored[~scored["discarded"]]
    woredas = score_woredas(scored)
    print(f"scope: may={args.may}  clipped={args.clipped}  "
          f"in-window={args.in_window}  ->  {outdir.name}")
    print(f"  in-window hits discarded: {n_drop}")
    print(f"  woredas excluded by clipping policy: "
          f"{long.loc[long['excluded_woreda'], 'woreda_pcode'].nunique()}")

    t1, t2, t3 = table1(scored, woredas), table2(woredas), table3(scored, woredas)
    for name, t in [("table1_contingency", t1), ("table2_miss_breakdown", t2),
                    ("table3_by_label", t3)]:
        t.to_csv(outdir / f"{name}.csv", index=False)
        print(f"\n=== {name} ===")
        print(t.round(3).to_string(index=False))
    scored.to_csv(outdir / "message_detail.csv", index=False)
    woredas.to_csv(outdir / "woreda_detail.csv", index=False)

    forest_plot(scored, outdir / "msg_false_alarm_forest.png")
    print(f"\nwrote {outdir}")


if __name__ == "__main__":
    main()
