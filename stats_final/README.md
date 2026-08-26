# Message scoring — Ethiopia 2026 onset

Standalone code for the message-verification tables and the false-alarm figure.
One file, no imports from the exploratory `stats/` package.

```
python message_scoring.py [--may include|exclude] \
                          [--clipped keep|degenerate|true] \
                          [--in-window cap|all]
```

Writes to `output/may-{...}_clipped-{...}_inwindow-{...}/`: `table1_contingency.csv`,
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

## Results

Default scope (`--may include --clipped degenerate --in-window cap`).
The default **includes the three May rounds, which were never sent** — pass
`--may exclude` for what farmers actually received.

| | count | out of | unit |
|---|---|---|---|
| Hits | 256 | 389 | messages |
| False alarms | 133 | 389 | messages |
| Misses | 119 | 282 | woredas |

containment 0.658 · FAR 0.342 · MR 0.422

| miss reason | count | of 119 |
|---|---|---|
| no bounded window ever named (`uncertain` or `week4+later` only) | 93 | 78% |
| named a bounded window, never right | 26 | 22% |

| label | n msgs | hits | false alarms | containment | FAR | CSI |
|---|---|---|---|---|---|---|
| `week1` | 90 | 54 | 36 | 0.600 | 0.400 | 0.574 |
| `week1+week2` | 249 | 179 | 70 | 0.719 | 0.281 | 0.673 |
| `week2+week3` | 42 | 20 | 22 | 0.476 | 0.524 | 0.392 |
| `week3+week4` | 8 | 3 | 5 | 0.375 | 0.625 | 0.333 |

### Across all twelve scopes

| may | clipped | in-window | hits | containment | FA | misses | MR |
|---|---|---|---|---|---|---|---|
| include | keep | cap | 257/391 | 0.657 | 134 | 119/283 | 0.420 |
| include | keep | all | 275/409 | 0.672 | 134 | 119/283 | 0.420 |
| **include** | **degenerate** | **cap** | **256/389** | **0.658** | **133** | **119/282** | **0.422** |
| include | degenerate | all | 274/407 | 0.673 | 133 | 119/282 | 0.422 |
| include | true | cap | 138/197 | 0.701 | 59 | 49/135 | 0.363 |
| include | true | all | 140/199 | 0.704 | 59 | 49/135 | 0.363 |
| exclude | keep | cap | 203/315 | 0.644 | 112 | 129/254 | 0.508 |
| exclude | keep | all | 220/332 | 0.663 | 112 | 129/254 | 0.508 |
| exclude | degenerate | cap | 202/313 | 0.645 | 111 | 129/253 | 0.510 |
| exclude | degenerate | all | 219/330 | 0.664 | 111 | 129/253 | 0.510 |
| exclude | true | cap | 90/130 | 0.692 | 40 | 57/107 | 0.533 |
| exclude | true | all | 91/131 | 0.695 | 40 | 57/107 | 0.533 |

**The in-window cap costs ~0.015 containment and nothing else.** It discards 18
hits in the default scope, 17 with `--may exclude`, and only 2 under
`--clipped true` where the widest windows are already gone. Miss counts never
move: a woreda with two in-window hits still has one after capping, so it stays
"touched".

**The May rounds buy coverage, not accuracy.** Containment shifts by about 0.01
between `exclude` and `include`; MR falls from 0.510 to 0.422.

**`--clipped true` flatters every rate** — containment 0.701, MR 0.363 — because
the 178 excluded woredas are exactly those where the rainfall products disagree
most and the truth labels are least reliable. That is a restriction to a clean
subsample, not better performance, and it costs half the messages. It is also not
monotonic: under `--may exclude` it *raises* MR (0.510 → 0.533), so do not read
the column as uniformly cleaner.

**Most missed woredas were never given an actionable window, but were not
silent.** 93 of 119 in the default scope, and 89 of those 93 received a
`week4+later` message that this analysis discards. Where the system genuinely did
stay silent, separate work found that was the correct call — forcing those
messages to commit scores below a chance baseline.

**The false alarms are near-misses at short lead.** Median error is +3 days for
`week1` and +6 for `week1+week2`, against named windows of 7 and 14 days. Around
90% had onset arrive *after* the named window: consistently early, not randomly
wrong.

**`week3+week4` is n=8** — and it was the label most sensitive to day-0
anchoring, moving from 1 hit to 3. Treat it as a flag, not a finding.
