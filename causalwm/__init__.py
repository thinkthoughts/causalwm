# Licensed under the MIT License.
"""causalwm — a weight-free, closed-form stock world-model feature encoder.

The package is the supplementary artifact of "From Causal Factor Investing to
Causal Factor Discovery": 151 discovered feature *programs* mapping a 52-week x
50-channel window of a stock panel to 472 columns, with **zero learned
weights** (six seeded random-feature buffers only).  Nothing is trained and
nothing is downloaded; every number is re-execution, not re-fitting.

Two lines of use::

    from causalwm import ChampionEncoder151
    out = ChampionEncoder151().encode_ohlcv(weekly_ohlcv_long_df)   # -> phi (B, 472)

``weekly_ohlcv_long_df`` is one row per stock-week with columns
``symbol, timestamp, open, high, low, close, volume``.  ``out["phi"]`` is a
(B, 472) float32 tensor, ``out["dataset_id"]`` / ``out["week_idx"]`` index
``out["symbols"]`` / ``out["dates"]``; the row for week *t* uses data through
week *t* only.

Layout
------
``causalwm.encoder``       the whole method in one file: OHLCV -> 50-channel
                           bank -> 151 programs -> phi(472); ``PROGRAMS`` is
                           the output-order registry, every program a named,
                           documented function.  CLI: ``python -m causalwm
                           [--list-programs|--show NAME|--selftest]``.
``causalwm.qlib_handler``  ``CausalWM357`` — the mechanism core (the first
                           ``N_CORE_PROGRAMS`` = 111 programs, phi columns
                           0..356) as a Microsoft Qlib ``DataHandlerLP``.
                           Imports qlib lazily; the pure feature computation
                           (``compute_weekly_features``) needs no qlib.

The mechanism core (first 111 programs, ``CORE_COLS`` = 357 columns) is the
transferable layer and the only part exposed to Qlib: the remaining 40
programs are an exposure overlay that needs an ETF/VIX instrument panel no
Qlib data store carries.
"""

from .encoder import (  # noqa: F401
    BANK_CHANNELS,
    CORE_COLS,
    ETF_TICKERS,
    L,
    N_CORE_PROGRAMS,
    PROGRAMS,
    ChampionEncoder151,
    ChannelBank,
    ProgramSpec,
    Windows,
    build_channels,
    make_windows,
    selftest,
    synthetic_ohlcv_panel,
)

__version__ = "0.1.0"

#: phi column names, in output order: ``f"{program_name}_{k}"``.
FEATURE_NAMES = tuple(f"{s.name}_{k}" for s in PROGRAMS for k in range(s.n_cols))
#: the mechanism-core subset of :data:`FEATURE_NAMES` (phi columns 0..356).
CORE_FEATURE_NAMES = FEATURE_NAMES[:CORE_COLS]
#: column name -> (phi column index, program index, genome id, family, is_core).
FEATURE_META = {
    name: (col, prog_i, s.genome_name, s.family, s.is_core)
    for col, (name, prog_i, s) in enumerate(
        (f"{s.name}_{k}", prog_i, s)
        for prog_i, s in enumerate(PROGRAMS)
        for k in range(s.n_cols)
    )
}

assert len(FEATURE_NAMES) == ChampionEncoder151.PHI_DIM == 472
assert len(CORE_FEATURE_NAMES) == CORE_COLS == 357
assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)

__all__ = [
    "BANK_CHANNELS",
    "CORE_COLS",
    "CORE_FEATURE_NAMES",
    "ETF_TICKERS",
    "FEATURE_META",
    "FEATURE_NAMES",
    "L",
    "N_CORE_PROGRAMS",
    "PROGRAMS",
    "ChampionEncoder151",
    "ChannelBank",
    "ProgramSpec",
    "Windows",
    "build_channels",
    "make_windows",
    "selftest",
    "synthetic_ohlcv_panel",
    "__version__",
]
