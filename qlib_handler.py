# Licensed under the MIT License.
"""AlphaWM151 — the 151-program world-model champion features as a Qlib data handler,
in the style of ``qlib.contrib.data.handler.Alpha158`` / ``Alpha360``.

AlphaWM151 is the Qlib-facing name of ``encoder_151.ChampionEncoder151``'s
feature set: 151 evolved, human-readable feature programs -> **472 feature
columns** (the name counts programs, not columns — this is not a shape bug).
Column names are the program names (e.g. ``ret_weighted_reversal_0``), so a
qlib experiment's feature-importance table reads as mechanisms, not codes;
``FEATURE_META`` maps every column back to (program index, genome id, family,
core flag), and ``python encoder_151.py --show <program>`` prints the formula.

Why not the expression DSL: the features include per-week cross-sectional
Gaussianized ranks over the loaded universe and closed-form torch programs on
52-week windows — not expressible in Alpha158's operator language.  The
handler therefore computes features in Python via a custom ``DataLoader``:

  1. pull daily OHLCV through Qlib's data API (over-fetching 380 calendar days
     before ``start_time`` so features exist at the period start);
  2. resample to WEEKLY bars per instrument (W-FRI: first/max/min/last/sum) —
     internal resampling; no claim on qlib ``freq="week"`` stores;
  3. ``encoder_151.build_channels`` + 52-week windows + batched
     ``ChampionEncoder151.forward`` -> one phi row per instrument-week;
  4. serve the WEEKLY frame indexed ``(week_end_datetime, instrument)``; the
     phi row stamped Friday W uses data through Friday W only (causal);
  5. label: ``LABEL0 = logret[t+1] + logret[t+2]`` on the weekly grid — the
     paper's native 2-week-ahead target.  NOTE this differs from Alpha158's
     daily skip-a-period ``Ref($close,-2)/Ref($close,-1)-1`` convention;
     custom qlib label expressions are a planned follow-up for the upstream PR.

NEVER pass phi through full-sample standardization here (the encoder's
``standardize=True`` is a full-bank convenience for the paper's ridge readout;
in a train/valid/test workflow that is fitting on the test period).  This
handler serves RAW phi; normalize with fit-ranged processors, e.g.
``RobustZScoreNorm(fit_start_time=..., fit_end_time=..., clip_outlier=True)``.

Caveats (read before benchmarking):
  * Features are CROSS-SECTIONAL: values depend on the loaded instrument
    universe (unlike Alpha158, which is per-instrument).  ``inst_processors``
    is accepted for signature parity but must stay empty.
  * The encoder needs a gapless weekly history per instrument, so the loader
    evaluates a survivorship-restricted (full-history) universe over the
    requested span; instruments that enter/leave mid-span are dropped.
    Per-window dynamic-universe support is upstream-PR work.
  * ``core_only=True`` (default) serves the paper's 357-column mechanism core
    (the first 111 programs) — no qlib store carries the ETF/VIX instrument
    panel the 115 exposure-era columns need.  Pass weekly ETF closes via
    ``etf_data`` (path or DataFrame, columns from ``encoder_151.ETF_TICKERS``)
    and ``core_only=False`` for the full 472.
  * Dependencies: pandas/numpy (always), torch only when features are actually
    computed (lazy import; the encoder is weight-free — torch is used as an
    array library, CPU is fine).
"""
import numpy as np
import pandas as pd

try:  # qlib is required for the handler/loader classes, NOT for _compute_weekly_features
    from qlib.contrib.data.handler import check_transform_proc
    from qlib.data import D
    from qlib.data.dataset.handler import DataHandlerLP
    from qlib.data.dataset.loader import DataLoader
    _HAS_QLIB = True
except ImportError:  # pragma: no cover - allows using the computation without qlib
    _HAS_QLIB = False
    DataHandlerLP = object
    DataLoader = object

_DEFAULT_LEARN_PROCESSORS = [
    {"class": "DropnaLabel"},
    {"class": "CSZScoreNorm", "kwargs": {"fields_group": "label"}},
]

_NATIVE_LABEL = (["LOGRET_FWD_2W"], ["LABEL0"])  # computed by the loader, not a qlib expr

# ---- lazy registry-derived constants --------------------------------------- #
# encoder_151 imports torch at module level, and torch is a lazy dependency of
# this handler (spec: importable without torch).  FEATURE_NAMES,
# CORE_FEATURE_NAMES, FEATURE_META, N_CORE_PROGRAMS and CORE_COLS are therefore
# served on first attribute access (PEP 562); touching them without torch
# installed raises the same actionable error as computing features would.
_lazy_cache = {}


def _registry():
    if not _lazy_cache:
        _get_encoder_module()
        from encoder_151 import CORE_COLS, N_CORE_PROGRAMS, PROGRAMS
        names = tuple(f"{s.name}_{k}" for s in PROGRAMS for k in range(s.n_cols))
        core = tuple(f"{s.name}_{k}" for s in PROGRAMS if s.is_core
                     for k in range(s.n_cols))
        meta = {f"{s.name}_{k}": (i, s.genome_name, s.family, s.is_core)
                for i, s in enumerate(PROGRAMS) for k in range(s.n_cols)}
        assert len(names) == 472 and len(core) == CORE_COLS
        _lazy_cache.update(FEATURE_NAMES=names, CORE_FEATURE_NAMES=core,
                           FEATURE_META=meta, N_CORE_PROGRAMS=N_CORE_PROGRAMS,
                           CORE_COLS=CORE_COLS)
    return _lazy_cache


def __getattr__(name):  # PEP 562 lazy module attributes
    if name in ("FEATURE_NAMES", "CORE_FEATURE_NAMES", "FEATURE_META",
                "N_CORE_PROGRAMS", "CORE_COLS"):
        return _registry()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _get_encoder_module():
    """Lazy torch/encoder import with an actionable error message."""
    try:
        import torch  # noqa: F401
        import encoder_151
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "AlphaWM151 needs PyTorch (CPU is fine): pip install torch. "
            "The encoder is weight-free; torch is used only as an array library."
        ) from e
    return encoder_151


def _get_encoder():
    return _get_encoder_module().ChampionEncoder151().eval()


# --------------------------------------------------------------------------- #
# pure feature computation (no qlib dependency)                               #
# --------------------------------------------------------------------------- #
def _resample_weekly_ohlcv(daily: pd.DataFrame) -> pd.DataFrame:
    """Daily long OHLCV (symbol/timestamp/open/high/low/close/volume) ->
    weekly W-FRI long OHLCV, one row per symbol-week with any trading data."""
    daily = daily.copy()
    daily["timestamp"] = pd.to_datetime(daily["timestamp"])

    def wk(g):
        g = g.set_index("timestamp").sort_index()
        w = pd.DataFrame({
            "open": g["open"].resample("W-FRI").first(),
            "high": g["high"].resample("W-FRI").max(),
            "low": g["low"].resample("W-FRI").min(),
            "close": g["close"].resample("W-FRI").last(),
            "volume": g["volume"].resample("W-FRI").sum(),
        })
        return w.dropna(subset=["close"])

    out = daily.groupby("symbol", group_keys=True).apply(wk).reset_index()
    return out.rename(columns={out.columns[1]: "timestamp"})


def _compute_weekly_features(daily_ohlcv: pd.DataFrame, etf_close=None,
                             core_only: bool = True) -> pd.DataFrame:
    """Daily long OHLCV -> weekly (datetime, instrument)-indexed DataFrame with
    the phi feature columns plus LABEL0 (2-week-ahead forward log-return).

    The row stamped at Friday W carries phi computed from data through Friday W
    (causal) and the label realized over the two FOLLOWING weeks."""
    import torch

    enc = _get_encoder()
    weekly = _resample_weekly_ohlcv(daily_ohlcv)
    with torch.no_grad():
        out = enc.encode_ohlcv(weekly, etf_close=etf_close, standardize=False)
    phi = out["phi"].numpy()
    ds = out["dataset_id"].numpy()
    wkend = out["week_idx"].numpy()
    lr = out["logret"]                                # (N, T-1)
    Tw1 = lr.shape[1]
    label = np.full(len(ds), np.nan)
    ok = wkend + 2 < Tw1
    label[ok] = lr[ds[ok], wkend[ok] + 1] + lr[ds[ok], wkend[ok] + 2]

    reg = _registry()
    names = reg["CORE_FEATURE_NAMES"] if core_only else reg["FEATURE_NAMES"]
    cols = phi[:, :reg["CORE_COLS"]] if core_only else phi
    df = pd.DataFrame(cols, columns=list(names))
    df["LABEL0"] = label
    df["datetime"] = pd.DatetimeIndex(out["dates"])[wkend]
    df["instrument"] = np.asarray(out["symbols"], dtype=object)[ds]
    return df.set_index(["datetime", "instrument"]).sort_index()


def _read_etf_data(etf_data):
    if etf_data is None or isinstance(etf_data, pd.DataFrame):
        return etf_data
    path = str(etf_data)
    df = pd.read_csv(path) if path.lower().endswith(".csv") else pd.read_parquet(path)
    if "date" in df.columns:
        df = df.set_index("date")
    df.index = pd.to_datetime(df.index)
    return df


# --------------------------------------------------------------------------- #
# qlib DataLoader / DataHandler                                               #
# --------------------------------------------------------------------------- #
class AlphaWM151DL(DataLoader):
    """Custom DataLoader: computes the AlphaWM151 feature group in Python.

    Instantiated by config dict (keeps the owning handler picklable); holds no
    torch state — the encoder lives only inside load()."""

    def __init__(self, label=None, freq="day", etf_data=None, core_only=True,
                 lookback_days=380):
        if label is not None and list(label[0]) != _NATIVE_LABEL[0]:
            raise NotImplementedError(
                "AlphaWM151 currently ships only its native weekly label "
                "LABEL0 = logret[t+1] + logret[t+2]; custom qlib label "
                "expressions are planned for the upstream PR")
        self.freq = freq
        self.etf_data = etf_data
        self.core_only = core_only
        self.lookback_days = lookback_days  # over-fetch so phi exists at start_time

    def load(self, instruments=None, start_time=None, end_time=None) -> pd.DataFrame:
        if self.freq != "day":
            raise ValueError("AlphaWM151DL pulls daily bars and resamples to weekly "
                             "internally; only freq='day' is supported")
        instr = D.instruments(market=instruments) if isinstance(instruments, str) \
            else instruments
        ext_start = (pd.Timestamp(start_time) - pd.Timedelta(days=self.lookback_days)
                     if start_time is not None else None)
        fields = ["$open", "$high", "$low", "$close", "$volume"]
        daily = D.features(instr, fields, start_time=ext_start, end_time=end_time,
                           freq="day").reset_index()
        daily.columns = ["symbol", "timestamp", "open", "high", "low", "close", "volume"]
        wkdf = _compute_weekly_features(daily, etf_close=_read_etf_data(self.etf_data),
                                        core_only=self.core_only)
        wkdf = wkdf.loc[pd.IndexSlice[start_time:end_time, :], :]
        feat = wkdf.drop(columns=["LABEL0"])
        feat.columns = pd.MultiIndex.from_product([["feature"], feat.columns])
        lab = wkdf[["LABEL0"]]
        lab.columns = pd.MultiIndex.from_product([["label"], lab.columns])
        return pd.concat([feat, lab], axis=1).sort_index()


class _LazyClassAttr:
    """Class attribute resolved on first access (keeps torch a lazy dependency)."""

    def __init__(self, fn):
        self.fn = fn

    def __get__(self, obj, owner):
        return self.fn()


class AlphaWM151(DataHandlerLP):
    """World-model champion features as a drop-in Alpha158 sibling (472 columns
    from 151 programs; 357-column mechanism core by default — see module doc)."""

    CORE_COLUMNS = _LazyClassAttr(lambda: list(_registry()["CORE_FEATURE_NAMES"]))
    N_PROGRAMS = 151
    N_CORE_PROGRAMS = _LazyClassAttr(lambda: _registry()["N_CORE_PROGRAMS"])

    def __init__(
        self,
        instruments="csi300",
        start_time=None,
        end_time=None,
        freq="day",
        infer_processors=[],
        learn_processors=_DEFAULT_LEARN_PROCESSORS,
        fit_start_time=None,
        fit_end_time=None,
        process_type=DataHandlerLP.PTYPE_A if _HAS_QLIB else "append",
        filter_pipe=None,
        inst_processors=None,
        etf_data=None,
        core_only=True,
        lookback_days=380,
        **kwargs,
    ):
        if not _HAS_QLIB:
            raise ModuleNotFoundError(
                "qlib is required for AlphaWM151; the pure feature computation is "
                "available without qlib via _compute_weekly_features()")
        if filter_pipe is not None:
            raise NotImplementedError("filter_pipe is not supported by AlphaWM151DL")
        if inst_processors:
            raise NotImplementedError(
                "AlphaWM151 features are cross-sectional over the loaded universe; "
                "per-instrument processors would break that contract — leave "
                "inst_processors empty")
        infer_processors = check_transform_proc(infer_processors, fit_start_time, fit_end_time)
        learn_processors = check_transform_proc(learn_processors, fit_start_time, fit_end_time)

        data_loader = {
            "class": "AlphaWM151DL",
            "module_path": "qlib_handler",
            "kwargs": {
                "label": kwargs.pop("label", self.get_label_config()),
                "freq": freq,
                "etf_data": etf_data,
                "core_only": core_only,
                "lookback_days": lookback_days,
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
    def get_feature_config(core_only: bool = True):
        """The served feature column names (analogue of Alpha158DL's config)."""
        reg = _registry()
        return list(reg["CORE_FEATURE_NAMES"] if core_only else reg["FEATURE_NAMES"])

    def get_label_config(self):
        # the paper's native 2-week horizon on the weekly grid (see module doc;
        # differs from Alpha158's daily Ref($close,-2)/Ref($close,-1)-1)
        return _NATIVE_LABEL
