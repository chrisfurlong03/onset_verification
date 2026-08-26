# Message scoring — Ethiopia 2026 onset

Standalone code for the message-verification tables and the false-alarm figure.
One file, no imports from the exploratory `stats/` package.

```
python message_scoring.py [--may include|exclude] [--clipped keep|degenerate|true]
```

Writes to `output/may-{...}_clipped-{...}/`: `table1_contingency.csv`,
`table2_miss_breakdown.csv`, `table3_by_label.csv`,
`msg_false_alarm_forest.png`, plus per-message and per-woreda detail. Each scope
gets its own directory, so runs do not overwrite each other.

### `--may` (default `include`)

Whether to score the reconstructed 12/19/26-May rounds alongside the seven that
were disseminated. `exclude` gives what farmers actually received; `include`
gives what the system could have delivered from 12 May.

### `--clipped` (default `degenerate`)

Which woredas to drop because their padding hits the ±14 cap.

| value | drops | rationale |
|---|---|---|
| `keep` | 0 | no exclusion; collapsed windows are scored as-is |
| `degenerate` | 4 | only windows that clip to a single day |
| `true` | 178 | any woreda whose **uncapped** offsets exceed ±14 on either side |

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

**`week4+later` is excluded everywhere.** It is the only open-ended label, so
overlapping a late onset is nearly automatic — it scored 0.93 containment against
0.72 for the best bounded label. Its bin (`later`) is dropped with it: if the bin
stayed scoreable while no message could name it, it would contribute nothing but
misses.

---

## 1. Truth is a window, not a date

Onset happened on one date. We do not know which — CHIRPS and ENACTS disagree,
sometimes by weeks — so truth is an interval.

```python
onset = pd.to_datetime(long["chirps_observed"])
lo = pd.to_numeric(long["days_to_add_min"]).clip(-PAD_CAP, PAD_CAP)   # PAD_CAP = 14
hi = pd.to_numeric(long["days_to_add_max"]).clip(-PAD_CAP, PAD_CAP)
long["win_lo"] = onset + pd.to_timedelta(lo, unit="D")
long["win_hi"] = onset + pd.to_timedelta(hi, unit="D")
```

`days_to_add_min` / `_max` are the per-woreda p25 and p75 of the historical
(ENACTS − CHIRPS) onset difference.

**The window is epistemic, not physical.** Its width is uncertainty about the
*observation*, not a span during which onset occurred. That is why an unnamed bin
the window happens to touch is **not** counted against the message — doing so
would charge the forecast for our own measurement error, and would make woredas
with worse rainfall data look like worse forecasts.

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
           "miss_silence"  if len(committed) == 0 else "miss_wrong")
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
CSI         = hits / (hits + false alarms + misses) [mixed]
```

CSI mixes units by construction — numerator counts messages, denominator counts
messages *and* woredas — so it is not comparable to a textbook CSI. Its
denominator is the full set of ways the season could go wrong.

In `table3`, CSI needs a per-label miss count, which does not partition cleanly
(a woreda receives different labels in different rounds). It counts woredas that
received at least one message with that label and were never touched by any
message, so **woredas appear in several rows and the column does not sum**.

---

## Results

With default scope (`--may include --clipped degenerate`):

| | count | out of | unit |
|---|---|---|---|
| Hits | 270 | 407 | messages |
| False alarms | 137 | 407 | messages |
| Misses | 121 | 282 | woredas |

containment 0.663 · FAR 0.337 · MR 0.429 · CSI 0.512

