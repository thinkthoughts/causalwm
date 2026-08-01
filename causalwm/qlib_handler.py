# Licensed under the MIT License.
"""causalwm.qlib_handler — the CausalWM mechanism core as a Microsoft Qlib
``DataHandlerLP``, in the style of ``qlib.contrib.data.handler.Alpha158``.

``CausalWM357`` serves **357 feature columns from 111 closed-form programs**
(the mechanism core of :mod:`causalwm.encoder`; phi columns 0..356).  The name
follows the Qlib convention of naming a handler after its feature count, as in
``Alpha158`` / ``Alpha360``.  There are **no learned weights anywhere** — the
programs were discovered by an explanatory (next-state prediction) search and
are frozen closed forms, so the handler re-executes rather than re-fits, and
every column is auditable: column ``ret_weighted_reversal_0`` is produced by
the function ``ret_weighted_reversal`` in :mod:`causalwm.encoder`, printable
with ``python -m causalwm --show ret_weighted_reversal``.

Two files, one implementation
-----------------------------
This module is the in-package route (``module_path: causalwm.qlib_handler`` in
a workflow yaml).  ``qlib_pr/causalwm_handler.py`` in this repository is its
mirror as proposed for ``qlib/contrib/data/causalwm_handler.py`` upstream; the
two differ only in how they import qlib and where the feature computation is
imported from.  Keep them in sync.

What it does
------------
1. pulls **daily** OHLCV through Qlib's data API (over-fetching
   ``warmup_days`` calendar days before ``start_time`` so that phi exists at
   the period start — the encoder needs a 52-week window);
2. resamples to **weekly W-FRI bars** per instrument
   (first/max/min/last/sum) — internal resampling only; this makes no claim
   on qlib ``freq="week"`` stores;
3. runs ``causalwm.ChampionEncoder151`` over 52-week windows and keeps the
   357 core columns, one phi row per instrument-week;
4. serves a weekly frame indexed ``(week_end_datetime, instrument)`` with the
   standard ``feature`` / ``label`` column groups.

Causality and the availability lag
----------------------------------
The phi row computed from weekly bars through Friday *W* is stamped at Friday
``W + availability_lag_weeks``.  The default lag is **1 week**: the row you
see at Friday *W* was already fully computable at the close of Friday *W-1*,
so nothing in it requires same-bar data and it can be traded on at *W*'s
close.  ``availability_lag_weeks=0`` restores the paper's protocol (phi at
week *W* from data through *W*).  Either way ``feature[t]`` depends only on
raw data at or before *t* — the encoder's channel constructions are strictly
past-only (expanding demeans, trailing windows, contemporaneous
cross-sectional ranks).  The lag counts weekly *bars*: a week in which the
whole market was closed has no bar, so a lagged stamp can land more than seven
calendar days later (never fewer).

Label
-----
The default is Alpha158's convention, ``Ref($close, -2)/Ref($close, -1) - 1``,
evaluated **on the weekly grid**: buy at next week's close, sell the week
after.  Any ``Ref($close, -a)/Ref($close, -b) - 1`` (or ``$close`` in place of
``Ref($close, 0)``) is accepted, so the paper's native two-week horizon is
``label=(["Ref($close, -2)/$close - 1"], ["LABEL0"])``.  Other expressions are
rejected with a clear message rather than silently mis-evaluated — this loader
does not run Qlib's expression engine, it computes the label from the weekly
close panel it built.

Caveats — read before benchmarking
----------------------------------
* **Cross-sectional features.**  Unlike Alpha158 (per-instrument expressions),
  channel values are per-week cross-sectional Gaussianized ranks over the
  loaded universe, so a column depends on which instruments were loaded.
  ``inst_processors`` would break that contract and is refused.
* **Full-history universe.**  The encoder needs a gapless weekly history per
  instrument, so instruments that enter or leave mid-span are dropped and a
  warning reports the kept count.  Per-window dynamic-universe support is
  future work.
* **Weekly rows.**  The frame is weekly, not daily; a two-week-horizon signal.
  At the one-day horizon this feature set is weak (see PR notes/README).
* **Raw features.**  phi is served unnormalized; normalize with fit-ranged
  processors (``RobustZScoreNorm(fit_start_time=..., fit_end_time=...)``),
  never with the encoder's full-sample ``standardize`` option, which would fit
  on the test period.
* **Optional dependency.**  ``causalwm`` (and through it PyTorch, CPU is
  fine) is imported lazily, only when features are actually computed or
  feature names are requested.
"""
from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:  # qlib is needed for the handler/loader classes, NOT for the computation
    from qlib.contrib.data.handler import check_transform_proc
    from qlib.data import D
    from qlib.data.dataset.handler import DataHandlerLP
    from qlib.data.dataset.loader import DataLoader

    _HAS_QLIB = True
except ImportError:  # pragma: no cover - lets compute_weekly_features run alone
    _HAS_QLIB = False
    DataHandlerLP = object
    DataLoader = object

_DEFAULT_LEARN_PROCESSORS = [
    {"class": "DropnaLabel"},
    {"class": "CSZScoreNorm", "kwargs": {"fields_group": "label"}},
]
_DEFAULT_INFER_PROCESSORS = [
    {"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature", "clip_outlier": True}},
    {"class": "Fillna", "kwargs": {"fields_group": "feature"}},
]

#: Alpha158's label convention, evaluated on the weekly grid.
DEFAULT_LABEL: Tuple[List[str], List[str]] = (["Ref($close, -2)/Ref($close, -1) - 1"], ["LABEL0"])

_IMPORT_HINT = (
    "CausalWM357 needs the `causalwm` package (and PyTorch, CPU is fine):\n"
    "    pip install causalwm            # or: pip install git+https://github.com/kayuksel/causalwm\n"
    "The feature programs carry ZERO learned weights; torch is used only as an "
    "array library for the closed-form forward pass."
)


def _encoder_module():
    """Lazy ``causalwm`` import with an actionable error message."""
    try:
        import causalwm
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(_IMPORT_HINT) from exc
    return causalwm


def core_feature_names() -> List[str]:
    """The 357 served column names, in phi order (``f"{program}_{k}"``)."""
    return list(_encoder_module().CORE_FEATURE_NAMES)


# --------------------------------------------------------------------------- #
# pure feature computation (no qlib import needed)                            #
# --------------------------------------------------------------------------- #
_REF = r"(?:Ref\(\s*\$close\s*,\s*(-?\d+)\s*\)|(\$close))"
_LABEL_RE = re.compile(rf"^\s*{_REF}\s*/\s*{_REF}\s*-\s*1\s*$")


def _parse_close_ratio_label(expr: str) -> Tuple[int, int]:
    """``Ref($close, -a)/Ref($close, -b) - 1`` -> the two ``Ref`` shifts.

    ``$close`` is accepted as shorthand for ``Ref($close, 0)``.  Qlib's
    semantics are ``Ref(x, k)[t] == x[t - k]``, i.e. exactly ``x.shift(k)``.
    """
    m = _LABEL_RE.match(expr)
    if m is None:
        raise NotImplementedError(
            f"CausalWM357 cannot evaluate the label expression {expr!r}.  This "
            "handler builds weekly bars in Python and does not run Qlib's "
            "expression engine; supported labels have the form "
            "'Ref($close, -a)/Ref($close, -b) - 1' (with '$close' allowed for "
            "'Ref($close, 0)'), e.g. the default "
            "'Ref($close, -2)/Ref($close, -1) - 1' (Alpha158's convention, one "
            "week here) or 'Ref($close, -2)/$close - 1' (the paper's two-week "
            "horizon)."
        )
    a = 0 if m.group(2) else int(m.group(1))
    b = 0 if m.group(4) else int(m.group(3))
    return a, b


def resample_weekly_ohlcv(daily: pd.DataFrame, week_anchor: str = "W-FRI") -> pd.DataFrame:
    """Daily long OHLCV -> weekly long OHLCV (one row per symbol-week).

    ``daily`` has columns ``symbol, timestamp, open, high, low, close, volume``.
    Each weekly bar is first/max/min/last/sum over the trading days of the week
    and is stamped at the week's anchor date, so it closes at that date.
    """
    need = ["symbol", "timestamp", "open", "high", "low", "close", "volume"]
    missing = [c for c in need if c not in daily.columns]
    if missing:
        raise ValueError(f"daily OHLCV frame is missing columns {missing}")
    daily = daily.loc[:, need].copy()
    daily["timestamp"] = pd.to_datetime(daily["timestamp"])
    daily = daily.sort_values(["symbol", "timestamp"])

    out = []
    for sym, g in daily.groupby("symbol", sort=True):
        g = g.set_index("timestamp")
        r = g.resample(week_anchor)
        w = pd.DataFrame(
            {
                "open": r["open"].first(),
                "high": r["high"].max(),
                "low": r["low"].min(),
                "close": r["close"].last(),
                "volume": r["volume"].sum(),
            }
        ).dropna(subset=["close"])
        w.insert(0, "symbol", sym)
        out.append(w.reset_index().rename(columns={"index": "timestamp"}))
    if not out:
        raise ValueError("no rows in the daily OHLCV frame")
    return pd.concat(out, ignore_index=True)


def compute_weekly_features(
    daily_ohlcv: pd.DataFrame,
    *,
    label: Optional[Tuple[Sequence[str], Sequence[str]]] = DEFAULT_LABEL,
    availability_lag_weeks: int = 1,
    week_anchor: str = "W-FRI",
    core_only: bool = True,
    etf_close=None,
    batch_size: int = 16384,
    device=None,
) -> pd.DataFrame:
    """Daily long OHLCV -> the weekly Qlib frame (``feature`` / ``label`` groups).

    Returns a DataFrame indexed by ``(datetime, instrument)`` whose columns are
    a 2-level MultiIndex: ``("feature", <program column>)`` x 357 (or 472 with
    ``core_only=False`` and an ``etf_close`` panel) and ``("label", "LABEL0")``.

    The row stamped at week-end *t* holds phi computed from weekly bars ending
    at or before ``t - availability_lag_weeks`` weeks, and the label realized
    strictly after *t*.  This function needs pandas/numpy/torch — never qlib.
    """
    if availability_lag_weeks < 0:
        raise ValueError("availability_lag_weeks must be >= 0")
    enc_mod = _encoder_module()
    import torch  # noqa: F401  (imported here so the error above fires first)

    weekly = resample_weekly_ohlcv(daily_ohlcv, week_anchor=week_anchor)
    # The encoder canonicalises tickers (upper-case, '.' -> '-'); mirror that here
    # so the label panel lines up with it, and restore the caller's instrument
    # ids on the way out (a no-op for qlib ids such as SH600000).
    original = weekly["symbol"].astype(str)
    weekly["symbol"] = original.str.upper().str.replace(".", "-", regex=False)
    to_original = dict(zip(weekly["symbol"], original))
    if len(set(to_original)) != original.nunique():
        raise ValueError(
            "instrument ids collide once canonicalised (upper-case, '.' -> '-'); "
            "rename the colliding instruments before loading"
        )

    encoder = enc_mod.ChampionEncoder151().eval()
    with torch.no_grad():
        out = encoder.encode_ohlcv(
            weekly,
            etf_close=etf_close,
            standardize=False,
            batch_size=batch_size,
            device=device,
        )

    n_cols = enc_mod.CORE_COLS if core_only else enc_mod.ChampionEncoder151.PHI_DIM
    names = enc_mod.CORE_FEATURE_NAMES if core_only else enc_mod.FEATURE_NAMES
    phi = out["phi"].numpy()[:, :n_cols]
    dates = pd.DatetimeIndex(out["dates"])
    symbols = np.asarray(out["symbols"], dtype=object)
    week_idx = out["week_idx"].numpy() + availability_lag_weeks
    keep = week_idx < len(dates)                      # lag runs past the panel end

    frame = pd.DataFrame(phi[keep], columns=list(names))
    frame["datetime"] = dates[week_idx[keep]]
    frame["instrument"] = symbols[out["dataset_id"].numpy()[keep]]   # canonical ids
    frame = frame.set_index(["datetime", "instrument"]).sort_index()
    frame.columns = pd.MultiIndex.from_product([["feature"], frame.columns])

    if label is not None:
        close = weekly.pivot(index="timestamp", columns="symbol", values="close").sort_index()
        close = close.reindex(index=dates, columns=list(symbols))
        rows = close.index.get_indexer(frame.index.get_level_values("datetime"))
        cols = close.columns.get_indexer(frame.index.get_level_values("instrument"))
        if (rows < 0).any() or (cols < 0).any():  # pragma: no cover - guards a bug
            raise AssertionError("feature rows do not align with the weekly close panel")
        for expr, name in zip(list(label[0]), list(label[1])):
            a, b = _parse_close_ratio_label(expr)
            wide = (close.shift(a) / close.shift(b) - 1.0).to_numpy(dtype="float64")
            frame[("label", name)] = wide[rows, cols]

    if any(canon != orig for canon, orig in to_original.items()):
        frame.index = pd.MultiIndex.from_arrays(
            [
                frame.index.get_level_values("datetime"),
                [to_original[s] for s in frame.index.get_level_values("instrument")],
            ],
            names=["datetime", "instrument"],
        )
        frame = frame.sort_index()
    return frame


# --------------------------------------------------------------------------- #
# qlib DataLoader / DataHandler                                               #
# --------------------------------------------------------------------------- #
class CausalWM357DL(DataLoader):
    """Computes the CausalWM357 feature group in Python.

    Configured by dict (so the owning handler stays picklable) and holds no
    torch state — the encoder is constructed inside :meth:`load` and dropped.
    """

    def __init__(
        self,
        label=DEFAULT_LABEL,
        freq: str = "day",
        availability_lag_weeks: int = 1,
        week_anchor: str = "W-FRI",
        warmup_days: int = 420,
        filter_pipe=None,
        etf_data=None,
        core_only: bool = True,
    ):
        if label is not None:
            for expr in label[0]:
                _parse_close_ratio_label(expr)  # fail fast, before any data work
        self.label = label
        self.freq = freq
        self.availability_lag_weeks = availability_lag_weeks
        self.week_anchor = week_anchor
        self.warmup_days = warmup_days           # >= 52 weeks + slack of holidays
        self.filter_pipe = filter_pipe
        self.etf_data = etf_data
        self.core_only = core_only

    def load(self, instruments=None, start_time=None, end_time=None) -> pd.DataFrame:
        if self.freq != "day":
            raise ValueError(
                "CausalWM357DL reads daily bars and resamples them to weekly "
                f"internally; freq={self.freq!r} is not supported"
            )
        if isinstance(instruments, str):
            instruments = D.instruments(market=instruments, filter_pipe=self.filter_pipe)
        ext_start = (
            None
            if start_time is None
            else pd.Timestamp(start_time) - pd.Timedelta(days=self.warmup_days)
        )
        daily = D.features(
            instruments,
            ["$open", "$high", "$low", "$close", "$volume"],
            start_time=ext_start,
            end_time=end_time,
            freq="day",
        )
        daily = daily.reset_index()
        daily.columns = ["symbol", "timestamp", "open", "high", "low", "close", "volume"]
        df = compute_weekly_features(
            daily,
            label=self.label,
            availability_lag_weeks=self.availability_lag_weeks,
            week_anchor=self.week_anchor,
            core_only=self.core_only,
            etf_close=_read_etf_data(self.etf_data),
        )
        return df.loc[pd.IndexSlice[slice(start_time, end_time), :], :]


def _read_etf_data(etf_data):
    if etf_data is None or isinstance(etf_data, pd.DataFrame):
        return etf_data
    path = str(etf_data)
    df = pd.read_csv(path) if path.lower().endswith(".csv") else pd.read_parquet(path)
    if "date" in df.columns:
        df = df.set_index("date")
    df.index = pd.to_datetime(df.index)
    return df


class CausalWM357(DataHandlerLP):
    """357 weight-free, closed-form world-model features (111 programs).

    Drop-in sibling of ``Alpha158``: same constructor shape, same
    ``feature``/``label`` contract, weekly (W-FRI) rows.  See the module
    docstring for the causal availability lag, the label convention and the
    cross-sectional caveats.
    """

    N_PROGRAMS = 111
    N_FEATURES = 357

    def __init__(
        self,
        instruments="csi300",
        start_time=None,
        end_time=None,
        freq="day",
        infer_processors=_DEFAULT_INFER_PROCESSORS,
        learn_processors=_DEFAULT_LEARN_PROCESSORS,
        fit_start_time=None,
        fit_end_time=None,
        process_type=DataHandlerLP.PTYPE_A if _HAS_QLIB else "append",
        filter_pipe=None,
        inst_processors=None,
        availability_lag_weeks=1,
        week_anchor="W-FRI",
        warmup_days=420,
        core_only=True,
        etf_data=None,
        **kwargs,
    ):
        if not _HAS_QLIB:  # pragma: no cover - only when qlib is absent
            raise ImportError(
                "CausalWM357 requires qlib (pip install pyqlib); the feature "
                "computation alone is available as "
                "causalwm.qlib_handler.compute_weekly_features()"
            )
        if inst_processors:
            raise NotImplementedError(
                "CausalWM357 features are cross-sectional over the loaded "
                "universe, so per-instrument processors would change their "
                "meaning; leave inst_processors empty"
            )
        infer_processors = check_transform_proc(infer_processors, fit_start_time, fit_end_time)
        learn_processors = check_transform_proc(learn_processors, fit_start_time, fit_end_time)

        data_loader = {
            "class": "CausalWM357DL",
            "module_path": __name__,
            "kwargs": {
                "label": kwargs.pop("label", self.get_label_config()),
                "freq": freq,
                "availability_lag_weeks": availability_lag_weeks,
                "week_anchor": week_anchor,
                "warmup_days": warmup_days,
                "filter_pipe": filter_pipe,
                "etf_data": etf_data,
                "core_only": core_only,
            },
        }
        super().__init__(
            instruments=instruments,
            start_time=start_time,
            end_time=end_time,
            data_loader=data_loader,
            infer_processors=infer_processors,
            learn_processors=learn_processors,
            process_type=process_type,
            **kwargs,
        )

    @staticmethod
    def get_feature_config() -> List[str]:
        """The served column names (the analogue of ``Alpha158DL``'s config)."""
        return core_feature_names()

    def get_label_config(self):
        return DEFAULT_LABEL
