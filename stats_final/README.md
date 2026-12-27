# Message scoring — Ethiopia 2026 onset

Standalone code for the message-verification tables and the false-alarm figure.
One file, no imports from the exploratory `stats/` package.

```
uv run python message_scoring.py [--may include|exclude] \
                                 [--clipped keep|degenerate|true] \
                                 [--in-window cap|all]
```

Writes to `output/stats_final/may-{...}_clipped-{...}_inwindow-{...}/`: `table1_contingency.csv`,
`table2_miss_breakdown.csv`, `table3_by_label.csv`,
`msg_false_alarm_forest.png`, plus per-message and per-woreda detail. Each scope
gets its own directory, so runs do not overwrite each other.

### `--may` (default `include`)

Whether to score the reconstructed 12/19/26-May rounds alongside the seven that
were disseminated. `exclude` gives what farmers actually received; `include`
gives what the system could have delivered from 12 May.

### `--in-window` (default `cap`)

A message initialised after the onset window has already opened (`init > win_lo`)
is competing with an event that may already have happened, so an overlap is
cheap. Under `cap`, at most **one** such message may score a hit per woreda — the
earliest — and any further in-window hits are discarded. `all` counts every one.

Messages initialised before the window opens are never affected, and in-window
**false alarms are always kept**. That asymmetry is deliberate but biases the
rates down slightly; scoring the whole in-window block as a single outcome
instead moves containment by under 0.005.

The cap discards 14–15 hits in the default and `keep` scopes, and only 1–2 under
`--clipped true`, where the widest windows have already been removed.

### `--clipped` (default `degenerate`)

Which woredas to drop because their padding hits the ±14 cap.

| value | drops | rationale |
|---|---|---|
| `keep` | 0 | no exclusion; the 4 below are scored on their day-0 anchor |
| `degenerate` | 4 | those whose raw **lower** offset reaches the cap |
| `true` | 178 | any woreda whose **uncapped** offsets exceed ±14 on either side |

The `degenerate` name is historical: before day-0 anchoring those 4 windows
collapsed to a single day. They no longer do — the anchor pulls the start back to
day 0 — but the lower quantile still carries no usable information for them,
since the disagreement lies entirely beyond +14. The internal flag is
`lower_offset_capped`.

The gap between `degenerate` and `true` matters. The sheet's own
`days_to_add_max` is *already* truncated at +14 — 193 of 315 woredas sit exactly
there — so judging by the sheet finds only 4 clipped woredas. Recomputing the
quantiles from the raw ENACTS/CHIRPS onset series (`true_offsets()`) finds that
**178 woredas** have a true p75 beyond +14, reaching as far as +122. `true` is
the honest answer to "would this window have exceeded the cap if the cap did not
exist"; it is also a much smaller sample.

---

## Scope — read this before quoting any number

**By default the May rounds are included, and they were never sent.** The
12/19/26-May messages are blend output replayed through the operational selection
rule, not messages farmers received, so the default numbers describe what the
system *could* have delivered from 12 May. Pass `--may exclude` for what was
actually disseminated.

**`week4+later` is excluded everywhere, and that is 40% of the messages.** It is
the only open-ended window, so overlapping a late onset is nearly automatic — it
scored 0.93 containment against 0.72 for the best bounded label. Its bin
(`later`) is dropped with it: if the bin stayed scoreable while no message could
name it, it would contribute nothing but misses. In the default scope this
discards **813 of 2,046** messages, and **8 woredas disappear from the tables
entirely** because every message they received was `week4+later`.

The consequence to keep in mind when reading Table 2: a woreda counted under
"no bounded window ever named" was usually **not** silent. Of the 93 in the
default scope, **89 received at least one `week4+later` message** and only **4**
were genuinely `uncertain`-only. The category means "never given an actionable
window", not "never told anything".

---

## 1. Truth is a window, not a date

Onset happened on one date. We do not know which — CHIRPS and ENACTS disagree,
sometimes by weeks — so truth is an interval.

```python
onset  = pd.to_datetime(long["chirps_observed"])
raw_lo = pd.to_numeric(long["days_to_add_min"])   # PAD_CAP = 14
raw_hi = pd.to_numeric(long["days_to_add_max"])
long["win_lo"] = onset + pd.to_timedelta(raw_lo.clip(-PAD_CAP, 0), unit="D")
long["win_hi"] = onset + pd.to_timedelta(raw_hi.clip(0, PAD_CAP), unit="D")
```

`days_to_add_min` / `_max` are the per-woreda p25 and p75 of the historical
(ENACTS − CHIRPS) onset difference.

**The window is anchored on day 0** — it always contains the CHIRPS onset date.
Only a *negative* lower offset moves the start earlier; a positive one is
ignored, and the upper end is floored at 0. Without that anchor, the 56 woredas
whose p25 is positive would get windows opening *after* the date they are
anchored to, and the 4 whose p25 exceeds the cap would collapse to a single day
at +14 — the tightest truth in the dataset, for the woredas whose products
disagree the most. Anchored, every window contains day 0 and widths run 2–23
days (median 15).


## 2. A message names a span of dates

Bin `k` covers `init+7(k-1)+1 … init+7k`. A message names one or two bins, and
its span runs from the start of the first to the end of the last.

```python
LABEL_BINS = {"week1": [1], "week1+week2": [1, 2], "week2+week3": [2, 3],
              "week3+week4": [3, 4], "week4+later": [4, 5], "uncertain": []}

def bin_span(init, k):
    return (init + pd.Timedelta(days=7 * (k - 1) + 1),
            init + pd.Timedelta(days=7 * k))
```

Bins are **not** rounds. All four bins belong to a single message; a woreda
contributes one independent outcome per round.

## 3. Filters, in order

```python
long = long[~long["stopped"]]                                # stop_round and after
long = long[long["win_lo"].notna() & long["win_hi"].notna()]  # woreda ever onset
long = long[~long["excluded_woreda"]]                        # --clipped policy
long = long[long["init"] <= long["win_hi"]]                  # before window closed
long = long[~long["label"].isin(["week4+later"])]
```

`stop_round` is 1-indexed into the seven sent rounds (minimum 4), so the May
rounds are numbered 0, −1, −2 and can never be truncated by it.

The third filter is the load-bearing one: a message issued after the window
closed is about an event that already happened, not a forecast.

## 4. Per message: hit or false alarm

```python
lo, hi = message_span(r.init, named)
if (lo <= r.win_hi) and (hi >= r.win_lo):
    outcome = "hit"
else:
    outcome = "false_alarm"
    err = (r.win_lo - hi).days if hi < r.win_lo else -(lo - r.win_hi).days
```

`uncertain` names nothing, so it is neither a hit nor a false alarm — it is
excluded from these rates and surfaces instead as a cause of misses.

`err_days` is signed: **positive means onset came later than the message said.**

## 5. Per woreda: miss

A miss cannot exist at message level — it takes every round failing to produce
one. So it is computed per woreda:

```python
committed = g[g["outcome"] != "uncertain"]
touched   = (committed["outcome"] == "hit").any()

outcome = ("not_coverable" if not coverable else
           "touched"       if touched        else
           "miss_no_window" if len(committed) == 0 else "miss_wrong")
```

`coverable` asks whether the window ever fell inside a round's four-week horizon.
Woredas that were never coverable are excluded from the miss denominator — no
message could have named them.

**Scope must match between hits and misses.** Both are computed on the same
bounded message set. Mixing them (hits bounded, misses on all labels) counts a
woreda whose only committed message was `week4+later` as served, and understates
the miss rate by about 50 woredas.

## 6. Metrics

```
containment = hits / (hits + false alarms)          [message level]
FAR         = false alarms / (hits + false alarms)  [message level]
MR          = misses / coverable woredas            [woreda level]
```



In `table3`, CSI needs a per-label miss count, which does not partition cleanly
(a woreda receives different labels in different rounds). It counts woredas that
received at least one message with that label and were never touched by any
message, so **woredas appear in several rows and the column does not sum**.

---

