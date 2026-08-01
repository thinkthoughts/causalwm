# Supplementary package — "From Causal Factor Investing to Causal Factor Discovery"

The paper's champion world-model encoder as one self-contained file, plus the
evaluation harness that reproduces every headline number.  The encoder is **151
human-readable feature programs — zero learned weights** (six seeded
random-feature buffers only): `phi = ChampionEncoder151()(x)` maps a 52-week x
50-channel window to 472 closed-form features, and the same file builds those
channels from raw weekly OHLCV.  *AlphaWM151 is the Qlib-facing name of
ChampionEncoder151's feature set.*

| File | What it is |
|---|---|
| `encoder_151.py` | The method: OHLCV -> 50-channel bank -> phi(472). All 151 programs are named, documented Python functions; `PROGRAMS` is the registry; CLI gives a zero-data tour. |
| `experiments.py` | The paper's experiments A–E (in-market CPCV, zero-shot, refit transfer, exposure ablation, top-k core selection) on user-supplied panels; self-grades against `results/`. |
| `qlib_handler.py` | `AlphaWM151` (`DataHandlerLP`) — the features as a drop-in Alpha158 sibling for Microsoft Qlib. |
| `workflow_config_lightgbm_AlphaWM151.yaml` | Runnable Qlib benchmark config (LightGBM on AlphaWM151). |
| `results/*.json` | Reference outputs — the exact numbers reported in the paper. |

## Quickstart (no data needed — 60 seconds)

```bash
# everything below is seeded and generated in-file: nothing is downloaded
python encoder_151.py                                # end-to-end demo: OHLCV -> channels -> phi
python encoder_151.py --list-programs                # browse all 151 discovered mechanisms
python encoder_151.py --show ret_weighted_reversal   # print one program's formula, verbatim
python experiments.py --synthetic                    # null check: random walk in -> IC ~ 0 out
```

Dependencies: `torch numpy pandas` (encoder), plus `scikit-learn scipy` for
`experiments.py`; `qlib` only for the handler/yaml.  CPU is fine — there is no
training anywhere; every number is re-execution, not re-fitting.

## Run it on your own panels

```bash
python experiments.py --discovery my_market_weekly.parquet \
    [--etf-discovery my_etf_closes.parquet] \
    [--transfer other_market_weekly.parquet --etf-transfer other_etf_closes.parquet]
```

Input contract (nothing is downloaded; you supply the files):

- `--discovery` / `--transfer` — weekly stock OHLCV panel, parquet or csv,
  **long format**: one row per stock-week, columns
  `symbol, timestamp, open, high, low, close, volume` (numeric OHLCV;
  timestamps on a common weekly grid, any consistent weekday anchor; rows may
  be unsorted).  **Universe restriction, stated loudly:** only symbols with
  complete OHLC over the entire span are kept (full-history universe, constant
  cross-section) — a point-in-time panel with membership churn is silently
  reduced to its full-span names (a warning reports the kept count).
  Minimum history: 53 weeks for one feature row, +2 more for a forward target.
- `--etf-discovery` / `--etf-transfer` — *optional* weekly close panel for the
  exposure channels: first column (or index) named `date`, then one column per
  ticker in `encoder_151.ETF_TICKERS`.  Missing tickers -> the dependent
  channels are zeros (warned).  **Core-only needs nothing but your OHLCV; the
  exposure overlay is optional** — and per the paper, core-only is the *best*
  transfer configuration (+0.0385 vs +0.0281), not a degraded mode.
- Sector labels are **not needed**: sector channels pick each stock's sector
  instrument by trailing 52-week correlation against the sector ETF closes.

Whenever a computed headline lands within 5e-4 of the shipped reference output
the script prints `MATCHES PAPER (results/<file>)`.  In library use, note that
`encode_ohlcv(standardize=True)` exists only to reproduce the engine's
full-bank dump — `experiments.py` z-scores per CPCV fold; never standardize
twice.

## The 151 mechanisms

`encoder_151.PROGRAMS` is the browsing entry point: one `ProgramSpec` per
program (name, function, column count, genome id, family, core flag), in
output order.  Every program docstring begins
`output[i] (genome output_N) | family |` — grep either index to jump from a
paper figure or a phi column to the code.  `--list-programs` prints the
catalog; `--show NAME` prints a program's source verbatim.

The mechanism core is the **first 111 programs (phi columns 0..356)** — the
paper's accept-order core-only mask (`N_CORE_PROGRAMS`, `CORE_COLS`); the
remaining 40 programs are the exposure-era overlay.  (With no ETF panel,
columns 0..358 are numerically valid — `output[111]` reads only the gap
channel — but the canonical core mask remains 0..356.)

## Qlib users

`qlib_handler.AlphaWM151` serves the features through the standard
`DataHandlerLP` interface, Alpha158-style: same constructor shape, weekly rows
(Friday-stamped, causal), native label `LABEL0 = logret[t+1] + logret[t+2]`.
Defaults to the 357-column mechanism core (`core_only=True`; no qlib store has
the ETF panel).  Feature columns carry program names
(`ret_weighted_reversal_0`, ...), so feature-importance tables read as
mechanisms; `FEATURE_META` maps columns back to programs.  Features are served
RAW — normalize with fit-ranged processors (see the yaml), never with the
encoder's full-sample `standardize`.  Run:

```bash
PYTHONPATH=. qrun workflow_config_lightgbm_AlphaWM151.yaml
```

Note the name counts *programs* (151), and the frame has **472 feature
columns** (357 in core-only mode).

## Benchmark in Qlib's pipeline

The transferred mechanism core was benchmarked inside Qlib's own pipeline
against Alpha158 and Alpha360 — CSI300 (public `cn_data` store), identical
harness, same universe and splits for every feature set, linear readout
(ridge + sign-1/N), test period 2023-25.  This is exactly the experiment the
`AlphaWM151` handler + workflow yaml let a Qlib user re-run.

| rank IC (test 2023-25) | 1-day | 1-week | 2-week | 2-week ICIR |
|---|---|---|---|---|
| Alpha158 (158 cols) | -0.001 | +0.011 | +0.020 | 0.14 |
| Alpha360 (360 cols) | -0.009 | -0.009 | -0.000 | -0.00 |
| **World-model core (357 cols, transferred)** | **+0.009** | **+0.018** | **+0.020** | **0.18** |

Per-year 2-week ridge rank-IC: the core leads Alpha158 in 3 of 5 years
(2021-25).  Full grid (including per-set row counts):
`results/qlib_compare_151core.json`.  The paper cites this grid as
supplementary material.

## Headline numbers (results/)

- Discovery market (S&P 500 role) in-market: ridge **+0.0348** (28/28 paths
  positive, worst +0.0032); sign-filtered equal weight +0.0415 —
  `rerun_core_strict28_w151.json`
- Transfer refit (CSI 300 role): full champion +0.0281; **core-only +0.0385**
  (exposure overlay dropped at refit); overlay alone +0.0023 —
  `ablate_etf_cols_w151.json`
- In-fold top-40 mechanism-core selection at refit: **+0.0469** (28/28, worst
  +0.0009) — `transfer_core_select_coreonly_w151.json`

Protocol: 52-week windows; 2-week horizon; Gaussianized cross-sectional rank
target; combinatorially purged CPCV (8 groups choose 2 = 28 paths, 3-week
embargo both sides); ridge over lambda in 10^-4..10^4 (9 points) as the only
fitted object, refit per market.

## Provenance & determinism

This module is the verified port of the evolved genome: checked against the
discovery engine's feature dump on all 220,428 bank rows of the discovery
market — max |delta| 6.1e-5 after per-column standardization (verification
harness internal, not shipped).  `python encoder_151.py --selftest` reruns a
seeded checksum of the forward pass.  All numerics are CPU float32 with fixed
seeds; expect cross-version/BLAS drift below ~1e-4 per standardized feature.
The channel constructions are strictly past-only (expanding demeans, trailing
windows, contemporaneous cross-sectional ranks); the idiosyncratic-return
channel (`peerc`) uses the strict variant in which even preprocessing
statistics are expanding, never full-sample.

## Path to upstream (Qlib PR follow-ups)

Planned for a real `microsoft/qlib` contribution, deliberately out of scope
here: `qlib/contrib/data/alphawm151.py` placement; a numpy port removing the
torch dependency; `TestAutoData`-based tests with
`pytest.importorskip("torch")`; an `examples/benchmarks` entry with CSI300
results on the public `cn_data` store (new experimental work — the paper's
CPCV numbers above are *not* qlib benchmark numbers); per-window
dynamic-universe support; docs and lint.
