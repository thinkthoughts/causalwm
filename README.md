# causalwm — supplementary package for *From Causal Factor Investing to Causal Factor Discovery*

**Paper:** [`paper.pdf`](paper.pdf) (anonymized submission version).

**Interactive cockpit:** <https://kayuksel.github.io/causalwm/cockpit.html> — opens directly in a
browser, nothing to install. (Locally: clone or download the repo and open `cockpit.html`; it is a
single self-contained file with no server, network, or build step. Note that clicking `cockpit.html`
*on github.com* shows the source rather than the app, because GitHub serves raw HTML as plain text —
use the link above.) Everything in it is driven by the discovered model: the family causal graph and
its cross-market refit, per-stock screening and attribution, `do`-style stress replays, knockouts,
latent rollouts, and the readable program listing.

The paper's champion world-model encoder as an installable package, plus the
evaluation harness that reproduces every headline number.  The encoder is **151
human-readable feature programs — zero learned weights** (six seeded
random-feature buffers only): `phi = ChampionEncoder151()(x)` maps a 52-week x
50-channel window to 472 closed-form features, and the same file builds those
channels from raw weekly OHLCV.  Nothing is downloaded, nothing is trained;
every number is re-execution, not re-fitting.

*`CausalWM357` is the Qlib-facing name of the transferable **mechanism core** —
the first 111 programs, phi columns 0..356, 357 columns.*

## Install

```bash
pip install -e .                                    # from a clone
pip install git+https://github.com/kayuksel/causalwm # straight from the repo
```

Requires Python >= 3.9 and `numpy pandas torch` (CPU is fine — there is no
training anywhere).  Extras: `.[qlib]` for the data handler, `.[experiments]`
for `experiments.py` (scikit-learn, scipy, pyarrow).

The repo also still works as a plain script folder — `python experiments.py ...`
and `python causalwm/encoder.py` run without installing anything, as long as
the dependencies are importable.

## Quickstart (no data needed — 60 seconds)

```python
from causalwm import ChampionEncoder151
out = ChampionEncoder151().encode_ohlcv(weekly_ohlcv_long_df)   # -> out["phi"]: (B, 472)
```

```bash
# everything below is seeded and generated in-file: nothing is downloaded
python -m causalwm                                # end-to-end demo: OHLCV -> channels -> phi
python -m causalwm --list-programs                # browse all 151 discovered mechanisms
python -m causalwm --show ret_weighted_reversal   # print one program's formula, verbatim
python -m causalwm --selftest                     # seeded numeric checksum of forward()
python experiments.py --synthetic                         # null check: random walk in -> IC ~ 0 out
```

## Layout

| Path | What it is |
|---|---|
| `causalwm/encoder.py` | The method: OHLCV -> 50-channel bank -> phi(472). All 151 programs are named, documented Python functions; `PROGRAMS` is the registry; the CLI gives a zero-data tour. |
| `causalwm/qlib_handler.py` | `CausalWM357` (`DataHandlerLP`) — the mechanism core as a drop-in Alpha158 sibling for Microsoft Qlib, plus `compute_weekly_features()` (usable without qlib). |
| `causalwm/__init__.py` | Public API: the encoder, `FEATURE_NAMES` / `CORE_FEATURE_NAMES` / `FEATURE_META`, `__version__`. |
| `experiments.py` | The paper's experiments A–E (in-market CPCV, zero-shot, refit transfer, exposure ablation, top-k core selection) on user-supplied panels; self-grades against `results/`. |
| `workflow_config_lightgbm_CausalWM357.yaml` | Runnable Qlib benchmark config (LightGBM on `CausalWM357`). |
| `qlib_pr/` | A ready-to-submit `microsoft/qlib` pull-request kit: the handler as it would land upstream, its tests, the `examples/benchmarks` config, the PR body and step-by-step submission notes. |
| `results/*.json` | Reference outputs — the exact numbers reported in the paper. |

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
  ticker in `causalwm.ETF_TICKERS`.  Missing tickers -> the dependent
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

`causalwm.PROGRAMS` is the browsing entry point: one `ProgramSpec` per
program (name, function, column count, genome id, family, core flag), in
output order.  Every program docstring begins
`output[i] (genome output_N) | family |` — grep either index to jump from a
paper figure or a phi column to the code.  `--list-programs` prints the
catalog; `--show NAME` prints a program's source verbatim.
`causalwm.FEATURE_META` maps any phi column name back to
`(column index, program index, genome id, family, is_core)`.

The mechanism core is the **first 111 programs (phi columns 0..356)** — the
paper's accept-order core-only mask (`N_CORE_PROGRAMS`, `CORE_COLS`); the
remaining 40 programs are the exposure-era overlay.  (With no ETF panel,
columns 0..358 are numerically valid — `output[111]` reads only the gap
channel — but the canonical core mask remains 0..356.)

## Qlib users

`causalwm.qlib_handler.CausalWM357` serves the 357-column mechanism core
through the standard `DataHandlerLP` interface, Alpha158-style: same
constructor shape, same `feature`/`label` contract.

```bash
pip install -e ".[qlib]"
qrun workflow_config_lightgbm_CausalWM357.yaml
```

```python
from causalwm.qlib_handler import CausalWM357

h = CausalWM357(instruments="csi300",
                start_time="2017-01-01", end_time="2020-08-01",
                fit_start_time="2017-01-01", fit_end_time="2018-12-31")
df = h.fetch()          # weekly rows x (357 features + LABEL0)
```

**If the handler is ever merged upstream**, the same config works with

```yaml
handler:
    class: CausalWM357
    module_path: qlib.contrib.data.causalwm_handler
```

and no other change.  `qlib_pr/` holds that proposed upstream file, its tests,
an `examples/benchmarks` config and the PR body; `qlib_pr/SUBMITTING.md`
documents both outcomes.

**Data contract of the handler.** It pulls **daily** `$open/$high/$low/$close/$volume`
through Qlib's data API (over-fetching 420 calendar days before `start_time`
for the encoder's 52-week window), resamples internally to **W-FRI weekly
bars**, and serves one row per instrument-week indexed
`(week_end_datetime, instrument)`:

- **Availability lag.** The phi row computed from bars through Friday *W* is
  stamped at Friday `W + availability_lag_weeks` (default **1**), so a served
  row was fully computable a week before its own date.
  `availability_lag_weeks=0` restores the paper's protocol.  The lag counts
  weekly *bars*, so across a fully closed market week the stamp lands more
  than seven calendar days later — never fewer.
- **Label.** Default `Ref($close, -2)/Ref($close, -1) - 1` — Alpha158's
  convention read on the weekly grid.  Any `Ref($close, -a)/Ref($close, -b) - 1`
  is accepted, so the paper's two-week horizon is
  `label=(["Ref($close, -2)/$close - 1"], ["LABEL0"])`.
- **Columns** are program names (`ret_weighted_reversal_0`, ...), so a
  feature-importance table reads as mechanisms, not codes.
- **Cross-sectional.** Values depend on the loaded universe (unlike Alpha158,
  which is per-instrument), so `inst_processors` is refused; instruments
  without a gapless history over the span are dropped.
- **Raw features.** Normalize with fit-ranged processors (see the yaml), never
  with the encoder's full-sample `standardize`.
- **Optional dependency.** `compute_weekly_features()` needs only
  numpy/pandas/torch; qlib is imported lazily and only for the handler classes.

## Benchmark in Qlib's pipeline

The transferred mechanism core was benchmarked inside Qlib's own pipeline
against Alpha158 and Alpha360 — CSI300 (public `cn_data` store), identical
harness, same universe and splits for every feature set, linear readout
(ridge + sign-1/N), test period 2023-25.  This is exactly the experiment the
`CausalWM357` handler + workflow yaml let a Qlib user re-run.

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
harness internal, not shipped).  `python -m causalwm --selftest`
reruns a seeded checksum of the forward pass.  All numerics are CPU float32
with fixed seeds; expect cross-version/BLAS drift below ~1e-4 per standardized
feature.  The channel constructions are strictly past-only (expanding demeans,
trailing windows, contemporaneous cross-sectional ranks); the
idiosyncratic-return channel (`peerc`) uses the strict variant in which even
preprocessing statistics are expanding, never full-sample.

## License

MIT — see `LICENSE`.
