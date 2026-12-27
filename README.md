# plot_message_progression.py

Onset verification plot for one woreda. Three panels on a shared date axis:

| Panel | Shows |
|---|---|
| **Messages** | Every issue round as a row, earliest at the top. A message is drawn as a bar spanning the window it covers (`week1` = days 1–7 after issue, `week1+week2` = days 1–14), shaded by the probability recorded against it. |
| **Rainfall** | Observed CHIRPS daily totals and the trailing 3-day accumulation, with the 1 mm daily and 20 mm accumulation reference lines. Observations only — no forecast. |
| **Climatology** | ENACTS onset for that woreda as a box-and-whisker (box = IQR, whiskers = p10–p90, tick = median), one dot per season below it. |

This season's CHIRPS onset date runs across all three panels as a dotted vertical
line with its padding band, so the messages, the rainfall behind them, and the
historical spread all read against the same date.

## Running it

Dependencies are managed with [uv](https://docs.astral.sh/uv/). `uv run` creates the
environment from `uv.lock` on first use:

```bash
uv run python plot_message_progression.py -w ET040503
```

The environment also covers `stats_final/message_scoring.py` and
`def_explore/onset_movie.py`, plus the packages the shared `onset_monitoring` code
imports (`scipy`, `xarray`). `onset_movie.py` additionally needs `rainfall_gif.py`,
which is not in this repo, and the `ffmpeg` binary for its optional mp4 output.

The woreda admin code is required. It can also be given positionally:

```bash
uv run python plot_message_progression.py ET040503
```

The PNG is written to `--out-dir` as `<Woreda_Name>_<PCODE>_messages.png`.

## Options

| Option | Default | Effect |
|---|---|---|
| `-w`, `--woreda ADM_CODE` | **required** | Woreda adm3 pcode, e.g. `ET040503`. |
| `--stop-round ROUND` | `onset` | Last issue round to plot — see below. |
| `--all-messages` | off | Draw a bar for every message type, not just the imminent ones. |
| `--no-onset-window` | off | Hide the onset date line and its padding band. |
| `-o`, `--out-dir DIR` | `~/ethiopia/onset_verification` | Where to write the PNG. |

### `--stop-round`

| Value | Meaning |
|---|---|
| `onset` *(default)* | Drop rounds issued after the end of the onset window (onset date + right padding). A woreda with no onset date keeps every round. |
| `all` | Keep every round on the sheet. |
| a number, e.g. `5` | Keep the first N rounds. |
| a round label or date, e.g. `14-Jul`, `2026-07-14` | Keep rounds issued on or before it. |

For 52 of the 345 woredas the onset landed on or before the first issue round, so
the default drops everything and the panel says so. Use `--stop-round all` to see
those rounds anyway.

The rule uses the onset window even when `--no-onset-window` hides it — it decides
which rounds are *relevant*, not what is drawn. Combine the two to plot the same
rounds without the marker.

### `--all-messages`

By default only `week1` and `week1+week2` get bars; every other message gets a
muted text label at its issue date. With the flag:

| Message | Window drawn (days after issue) |
|---|---|
| `week1` | 1–7 |
| `week1+week2` | 1–14 |
| `week2+week3` | 8–21 |
| `week3+week4` | 15–28 |
| `week4+later` | from 22, open-ended — drawn to 35 days with a `▶` marking that it runs on |
| `uncertain` | no window, so it stays a text label |

A blank message cell on the sheet is a **dropped** message: no bar, no label, and
the row stays empty even where a probability is still recorded against it.

## Examples

```bash
# default view
uv run python plot_message_progression.py -w ET040503

# every round and every message type
uv run python plot_message_progression.py -w ET040503 --stop-round all --all-messages

# messages only, no onset marker, first four rounds
uv run python plot_message_progression.py -w ET040503 --no-onset-window --stop-round 4

# stop at a named round, write elsewhere
uv run python plot_message_progression.py -w ET040503 --stop-round 23-Jun -o /tmp/plots
```

## Inputs

Paths are constants at the top of the script — point them at local copies to run
elsewhere.

| Constant | Holds |
|---|---|
| `MESSAGE_CSV` | The message progression sheet: pcode, name, one column per issue round for messages, then the same rounds again for probabilities. |
| `PADDING_CSV` | `onset_padding.csv` — per-woreda `pad_left_days` / `pad_right_days`, derived from the sheet's `days_to_add_min` / `days_to_add_max`. |
| `ENACTS_CLIM_PKL` | ENACTS onset climatology, one row per woreda-season (the `imd_` filename is legacy). First path that exists wins. |
| `RUN_OUTPUT_ROOT` | Onset pipeline output. The newest dated run with a `woreda_onset_features.csv` supplies this season's onset date and anchors the "run day" marker. |
| `REPO_UTILS` | `monsoon-onset/IMERG/utils`, for the shared `onset_monitoring` package that loads the CHIRPS store and woreda names. |

## Notes on the padding

`onset_padding.csv` is built from the sheet's offsets: a negative `days_to_add_min`
pads to the left, `days_to_add_max` pads to the right, and the window always runs
from 0 to the max. A `days_to_add_min` greater than 14 means no padding either side.
A woreda with no offsets on the sheet gets the onset line with no band, and the plot
says the padding is unknown.
