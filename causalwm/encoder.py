#!/usr/bin/env python3
"""causalwm.encoder — stand-alone PyTorch port of the 151-program stock
world-model champion encoder (hand-cleaned rewrite of the auto-generated port).

phi = ChampionEncoder151()(x)                          # channels -> features
out = ChampionEncoder151().encode_ohlcv(stock_ohlcv)   # raw OHLCV -> features

This ONE file covers the full pipeline  weekly OHLCV -> 50-channel bank -> phi.
It has no intra-package imports: it also runs as a loose script (``python
encoder.py``) exactly as it did before the package layout.

Zero-data tour (no downloads, seeded synthetic panel generated in-file):
    python -m causalwm                     # end-to-end OHLCV->channels->phi demo
    python -m causalwm --list-programs     # browse the 151 discovered programs
    python -m causalwm --show ret_weighted_reversal   # one program's source
    python -m causalwm --selftest          # seeded numeric checksum

Input contract (forward)
------------------------
x: (B, 52, 50) float32 — a channel-bank window of 52 weeks x 50 channels, in
the order of BANK_CHANNELS (built by build_channels() below):

  0=ret  1=dvol  2=range  3=flow  4=peer(unused)  5=peerc  6=retz  7=flowz
  8=gap  9=shadow  10=secres  11..49=beta/exposure channels

Output: phi of shape (B, 472) — 151 feature programs, 472 columns, in output-
program order (the PROGRAMS registry below is the single source of truth for
that order).  forward(x, standardize=True) additionally applies the engine's
final per-column standardization (mean 0 / std 1 over the batch dim), which
reproduces the engine's dumped phi when the batch is the full bank; leave it
False (the default) when a downstream harness z-scores per fold — do not
standardize twice.

Input contract (encode_ohlcv / build_channels)
----------------------------------------------
Required data:
  1. a WEEKLY stock OHLCV panel (pandas DataFrame, long format, columns
     symbol/timestamp/open/high/low/close/volume — one row per stock-week);
  2. optionally a WEEKLY close panel for the ETF/instrument tickers listed in
     ETF_TICKERS (DataFrame indexed by the same weekly dates, one column per
     ticker) — needed only for the exposure channels 10..49;
  3. NO sector labels: the sector channels (secres/secmom/gsecres/gsecmom) do
     not use a ticker->sector mapping — each stock's sector instrument is
     re-selected every week as the trailing-52w best-correlated sector ETF.

Core vs exposure overlay: the mechanism core = the FIRST N_CORE_PROGRAMS=111
programs (phi columns 0..356, CORE_COLS=357) — the paper's accept-order
core-only mask, the boundary every shipped result uses.  With etf_close=None
the 10 base channels are built, channels 10..49 are all-zero, and phi columns
0..358 are numerically valid (output[111], gap_sign_streaks, reads only the
gap channel) — but the canonical core mask remains columns 0..356.  The
remaining overlay columns are constant/degenerate without ETF data and should
be dropped downstream; per the paper, core-only is the BEST transfer
configuration, not a degraded mode.

ZERO learned weights: the 6 registered buffers are fixed seeded random-feature
projections; every feature program is a deterministic closed-form function.

NUMERICS ARE FROZEN
-------------------
This module is the verified port of the evolved genome: it was checked against
the discovery engine's feature dump on all 220,428 channel-bank rows of the
paper's discovery market — max |delta| 6.1e-5 after per-column standardization
(verification harness internal, not shipped; selftest() reruns a seeded
checksum).  Every eps (1e-3/1e-4/1e-6/1e-8/1e-12), clamp, decay constant,
window length, quantile level, seed and op ORDER below is part of the model.
Do not "simplify the math"; renaming and sharing bit-identical subexpressions
is the only allowed transformation.

Every program docstring begins "output[i] (genome output_N) | family |" —
grep either index to jump from a paper figure or a phi column to the code.

Table of contents (grep the banner text)
----------------------------------------
  "channel indices"            CH_* constants for the input bank
  "numerics vocabulary"        shared helper motifs (ewma_sum, corr, ...)
  "stats node"                 the 12-stat summary of weekly returns
  "channel table"              named channel views / shared subexpressions
  "CORE PROGRAMS"              output[0..110] — the mechanism core
  "EXPOSURE-ERA PROGRAMS"      output[111..150] — the exposure overlay
  "PROGRAM REGISTRY"           PROGRAMS: the output-order source of truth
  "ChampionEncoder151"         the nn.Module (forward / encode_ohlcv)
  "OHLCV -> CHANNEL-BANK"      build_channels / make_windows front-end
  "synthetic demo & CLI"       zero-data entry points
"""
from __future__ import annotations

import functools
import inspect
import math
import warnings
from typing import Callable, Dict, List, NamedTuple, Tuple, TypedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

Tensor = torch.Tensor

# --------------------------------------------------------------------------- #
# shared constants (single source of truth; experiments.py / qlib_handler.py  #
# import these — never re-derive them)                                        #
# --------------------------------------------------------------------------- #
L = 52                 # window length in weeks — frozen, part of the model
N_CORE_PROGRAMS = 111  # accept-order boundary: programs [0..110] = mechanism core
CORE_COLS = 357        # phi columns [0..356] = core; [357..471] = exposure-era

# --------------------------------------------------------------------------- #
# channel indices in the input bank x: (B, 52, 50)                            #
# --------------------------------------------------------------------------- #
CH_RET, CH_DVOL, CH_RANGE, CH_FLOW = 0, 1, 2, 3
CH_PEER, CH_PEERC, CH_RETZ, CH_FLOWZ = 4, 5, 6, 7          # CH_PEER is unused
CH_GAP, CH_SHADOW, CH_SECRES = 8, 9, 10                    # 11..49 = exposures


# --------------------------------------------------------------------------- #
# cached constant tensors (hoisted out of the per-call bodies; device-safe).  #
# Each is built with the EXACT expression the genome used (CPU default        #
# device), then moved — .to() is value-exact for fp32.                        #
# --------------------------------------------------------------------------- #

@functools.lru_cache(maxsize=None)
def decay_weights(lam: float, n: int, device: torch.device = torch.device("cpu")) -> Tensor:
    """EWMA weights lam**(n-1) ... lam**0 (most recent week gets weight 1).

    Exact genome construction — fp32 scalar ** fp32 arange; do not change the
    dtype path or switch to Python-float powers."""
    return torch.pow(torch.tensor(lam), torch.arange(n - 1, -1, -1, dtype=torch.float32)).to(device)


@functools.lru_cache(maxsize=None)
def _sine_filter_bank(device: torch.device) -> Tensor:
    """The 6x1x18 fixed sinusoid (DCT-II-like) conv filter bank of output[76]."""
    return torch.sin((torch.arange(18.0)[None, None, :] + 0.5)
                     * (torch.arange(6.0)[:, None, None] + 1.0) * math.pi / 18.0).to(device)


@functools.lru_cache(maxsize=None)
def _analytic_signal_mask(n: int, device: torch.device) -> Tensor:
    """Hilbert/analytic-signal frequency mask [1, 2, ..., 2, 1, 0, ..., 0] of output[7]."""
    k = torch.arange(n, dtype=torch.float32)
    return torch.where(k == 0, 1.0,
                       torch.where(k < n / 2, 2.0,
                                   torch.where(k == n // 2, 1.0, 0.0))).to(device)


# --------------------------------------------------------------------------- #
# numerics vocabulary — shared motifs of the evolved programs.                #
# A helper exists only where >=3 call sites share the IDENTICAL expression    #
# (including eps placement); near-duplicates stay inlined at their site with  #
# a comment saying why.                                                       #
# --------------------------------------------------------------------------- #

def ewma_sum(x: Tensor, lam: float, n: int) -> Tensor:
    """Un-normalized exponentially decayed sum over the last n weeks."""
    return (x[:, -n:] * decay_weights(lam, n, x.device)).sum(1)


def ewma_vol(x: Tensor, lam: float, n: int) -> Tensor:
    """EWMA volatility: decayed sum of squares of the FULL-window-demeaned
    series, sliced to the last n weeks (demean-then-slice order is frozen)."""
    return ((x - x.mean(1, keepdim=True)).pow(2)[:, -n:]
            * decay_weights(lam, n, x.device)).sum(1).clamp(min=0).sqrt()


def ewma_pair(x: Tensor) -> Tensor:
    """The genome's standard (slow, fast) EWMA pair: (0.88, 26w) and (0.7, 13w)."""
    return torch.stack([ewma_sum(x, 0.88, 26), ewma_sum(x, 0.7, 13)], dim=1)


def signed_sqrt(x: Tensor) -> Tensor:
    """sign(x) * sqrt(|x|)."""
    return torch.sign(x) * x.abs().sqrt()


def neg_signed_sqrt(x: Tensor) -> Tensor:
    """sign(-x) * sqrt(|x|) — the genome's 'crash-covariance' compressor."""
    return torch.sign(-x) * x.abs().sqrt()


def ac1(a: Tensor) -> Tensor:
    """Genome '@ac1': lag-1 autocorrelation, SUM-normalized by the lagged
    energy (distinct from ac1_meannorm below — do not merge)."""
    return (a[:, 1:] * a[:, :-1]).sum(1) / ((a[:, :-1] ** 2).sum(1) + 1e-8)


def ac1_meannorm(c: Tensor) -> Tensor:
    """Lag-1 serial product, MEAN-normalized by the full second moment."""
    return (c[:, 1:] * c[:, :-1]).mean(1) / (c.pow(2).mean(1) + 1e-8)


def dm(a: Tensor) -> Tensor:
    """Genome '@dm': demean along the time axis."""
    return a - a.mean(1, keepdim=True)


def corr(x: Tensor, y: Tensor) -> Tensor:
    """Genome '@corr': Pearson correlation over the window with per-factor eps
    (x.std+1e-8)*(y.std+1e-8).  output[107] keeps its own variant with the eps
    OUTSIDE the product — see abs_comovement_gap_shadow."""
    return (((x - x.mean(1, keepdim=True)) * (y - y.mean(1, keepdim=True))).mean(1)
            / ((x.std(1) + 1e-8) * (y.std(1) + 1e-8)))


def triple_serial(c: Tensor) -> Tensor:
    """Skew-like normalized mean of c_t * c_{t-1} * c_{t-2}."""
    return (c[:, 2:] * c[:, 1:-1] * c[:, :-2]).mean(1) / (c.pow(2).mean(1).pow(1.5) + 1e-8)


def quad_serial(c: Tensor) -> Tensor:
    """Kurtosis-like normalized mean of the lag-0..3 quadruple product."""
    return (c[:, 3:] * c[:, 2:-1] * c[:, 1:-2] * c[:, :-3]).mean(1) / (c.pow(2).mean(1).pow(2) + 1e-8)


def skip_triple_serial(c: Tensor) -> Tensor:
    """Triple product at lags 0/2/4."""
    return (c[:, 4:] * c[:, 2:-2] * c[:, :-4]).mean(1) / (c.pow(2).mean(1).pow(1.5) + 1e-8)


def vol_asym_serial(c: Tensor) -> Tensor:
    """Leverage-style asymmetry: E[c_t^2 c_{t-1} - c_{t-1}^2 c_t], skew-normalized."""
    return ((c[:, 1:].pow(2) * c[:, :-1]) - (c[:, :-1].pow(2) * c[:, 1:])).mean(1) \
        / (c.pow(2).mean(1).pow(1.5) + 1e-8)


def down_serial_cov(x: Tensor, n: int) -> Tensor:
    """NEGATED signed-sqrt (sign(-cov)*sqrt|cov|) of cov(x_t, x_{t+1} | x_t < 0)
    over the last n weeks, count-normalized with eps 1e-8 INSIDE the denominator."""
    prev, nxt = x[:, -n:-1], x[:, -(n - 1):]
    down = (prev < 0).float()
    cov = ((prev - prev.mean(1, keepdim=True)) * (nxt - nxt.mean(1, keepdim=True))
           * down).sum(1) / (1e-8 + down.sum(1))
    return neg_signed_sqrt(cov)


def down_serial_cov_vs_market(b: Tensor, ret: Tensor) -> Tensor:
    """output[129]'s variant of down_serial_cov: 26w serial covariance of an
    exposure channel, masked by MARKET-return down-weeks, plain .mean(1)
    (no count normalizer) — kept separate from down_serial_cov on purpose."""
    prev, nxt = b[:, -26:-1], b[:, -25:]
    cov = ((prev - prev.mean(1, keepdim=True)) * (nxt - nxt.mean(1, keepdim=True))
           * (ret[:, -25:] < 0).float()).mean(1)
    return neg_signed_sqrt(cov)


def power_spectrum(x: Tensor) -> Tensor:
    """Power spectrum |rfft(x - mean)|^2, DC bin dropped: (B, T//2)."""
    return (torch.fft.rfft(x - x.mean(1, keepdim=True), dim=1).abs()[:, 1:]) ** 2


def lowfreq_share(p: Tensor) -> Tensor:
    """Share of total power in the lowest retained frequency bin."""
    return p[:, 0] / (p.sum(1) + 1e-8)


def spectral_cdf_fracs(p: Tensor) -> Tensor:
    """Fraction of frequency bins below 85% / 50% of cumulative power: (B, 2)."""
    cp = p.cumsum(1) / (p.sum(1, keepdim=True) + 1e-8)
    return torch.stack([(cp < 0.85).float().mean(1), (cp < 0.5).float().mean(1)], dim=1)


def hhi(v: Tensor) -> Tensor:
    """Herfindahl concentration of softmax(v) over the window."""
    p = torch.softmax(v, dim=1)
    return (p * p).sum(1)


def rescaled_range(x: Tensor) -> Tensor:
    """R/S (Hurst) statistic of a window."""
    cs = (x - x.mean(1, keepdim=True)).cumsum(1)
    return (cs.amax(1) - cs.amin(1)) / (x.std(1) * math.sqrt(x.shape[1]) + 1e-8)


def trend_r2(cs: Tensor) -> Tensor:
    """R^2 of a linear time trend fitted to a cumulative path cs: (B, T)."""
    t = torch.arange(float(cs.shape[1]), device=cs.device)
    tc = t - t.mean()
    return ((cs - cs.mean(1, keepdim=True)) * tc).mean(1).pow(2) \
        / ((cs.var(1) + 1e-8) * tc.pow(2).mean())


def masked_skew(x: Tensor, m: Tensor) -> Tensor:
    """Skewness of x under 0/1 weights m (mask-weighted moments, eps 1e-8)."""
    xm = x - (x * m).sum(1, keepdim=True) / (m.sum(1, keepdim=True) + 1e-8)
    return ((xm.pow(3) * m).sum(1) / (m.sum(1) + 1e-8)) \
        / (((xm.pow(2) * m).sum(1) / (m.sum(1) + 1e-8)).pow(1.5) + 1e-8)


def dilated_crf(x: Tensor, kernels: Tensor, dilation: int) -> Tensor:
    """Fixed random conv bank (16 kernels, len 9) with 'same'-style padding
    d*(k//2): (B, 16, T)."""
    return F.conv1d(x.unsqueeze(1), kernels,
                    padding=dilation * (kernels.shape[2] // 2), dilation=dilation)


def level_trend_vol(b: Tensor, lag: int) -> Tensor:
    """The exposure-channel workhorse: [last level, change over lag, std over lag]."""
    return torch.stack([b[:, -1], b[:, -1] - b[:, -lag], b[:, -lag:].std(1)], dim=1)


# --------------------------------------------------------------------------- #
# remaining genome '@' callables (already tidy in the genome; kept verbatim)  #
# --------------------------------------------------------------------------- #

def wrev(a: Tensor) -> Tensor:
    """Genome '@wrev': geometrically weighted recent reversal."""
    return a[:, -1] + 0.5 * a[:, -2] + 0.25 * a[:, -3]


def acvolslope(x: Tensor) -> Tensor:
    """Genome '@acvolslope': [lag-1 product mean, 13w std, 8w-vs-26w mean slope]."""
    return torch.stack([(x[:, 1:] * x[:, :-1]).mean(1),
                        x[:, -13:].std(1),
                        x[:, -8:].mean(1) - x[:, -26:].mean(1)], dim=1)


def volac(x: Tensor) -> Tensor:
    """Genome '@volac': [26w std, lag-1 product mean]."""
    return torch.stack([x[:, -26:].std(1), (x[:, 1:] * x[:, :-1]).mean(1)], dim=1)


def momrev3(x: Tensor, A: int) -> Tensor:
    """Genome '@momrev3': [4w mean, 13w-vs-(A..13)w momentum, 2-week reversal]."""
    return torch.stack([x[:, -4:].mean(1),
                        x[:, -13:].mean(1) - x[:, -A:-13].mean(1),
                        x[:, -1] + 0.5 * x[:, -2]], dim=1)


def gapmom(gp: Tensor, A: int) -> Tensor:
    """Genome '@gapmom': [4w mean, negative lag-1 product, 13w-vs-(A..13)w momentum]."""
    return torch.stack([gp[:, -4:].mean(1),
                        -(gp[:, 1:] * gp[:, :-1]).mean(1),
                        gp[:, -13:].mean(1) - gp[:, -A:-13].mean(1)], dim=1)


def rgvol(rg: Tensor, A: int) -> Tensor:
    """Genome '@rgvol': [13w-vs-(A..13)w std slope, 8w/26w std ratio]."""
    return torch.stack([rg[:, -13:].std(1) - rg[:, -A:-13].std(1),
                        (rg[:, -8:].std(1) + 1e-8) / (rg[:, -26:].std(1) + 1e-8)], dim=1)


def upvol(w: Tensor, A: int) -> Tensor:
    """Genome '@upvol': [up-vs-down RMS ratio, up RMS over the last A weeks]."""
    return torch.stack([w.clamp(min=0).pow(2).mean(1).sqrt()
                        / (w.clamp(max=0).pow(2).mean(1).sqrt() + 1e-8),
                        w[:, -A:].clamp(min=0).pow(2).mean(1).sqrt()], dim=1)


def cumargpos(c: Tensor, N: float) -> Tensor:
    """Genome '@cumargpos': recency of the cumulative-path argmax/argmin."""
    return torch.stack([(N - c.argmax(1).float()) / N,
                        (N - c.argmin(1).float()) / N], dim=1)


# --------------------------------------------------------------------------- #
# stats node — 12 summary statistics of the weekly-return channel             #
# --------------------------------------------------------------------------- #

def stats(w: Tensor) -> Tensor:
    """(B, 12): mean, std, skew, excess kurtosis, q25, q50, q75, IQR,
    normalized lag-1 autocorr, mean |weekly change|, min, max."""
    m = w.mean(1)
    s = w.std(1).clamp(min=1e-8)
    c = w - w.mean(1, keepdim=True)
    skew = (c ** 3).mean(1) / (s ** 3 + 1e-8)
    kurt = (c ** 4).mean(1) / (s ** 4 + 1e-8) - 3.0
    q25 = torch.quantile(w, 0.25, dim=1)
    q50 = torch.quantile(w, 0.5, dim=1)
    q75 = torch.quantile(w, 0.75, dim=1)
    acorr = (c[:, :-1] * c[:, 1:]).sum(1) \
        / ((c[:, :-1] ** 2).sum(1).sqrt() * (c[:, 1:] ** 2).sum(1).sqrt() + 1e-8)
    roughness = (w[:, 1:] - w[:, :-1]).abs().mean(1)
    return torch.stack([m, s, skew, kurt, q25, q50, q75, q75 - q25,
                        acorr, roughness, w.amin(1), w.amax(1)], dim=1)


# --------------------------------------------------------------------------- #
# channel table: named views + shared derived tensors, each computed ONCE per #
# forward (this doubles as the cross-program subexpression cache).  Keys are  #
# the namespace names that program parameters resolve against.                #
# --------------------------------------------------------------------------- #

_CHANNELS: Dict[str, Callable[[Tensor], Tensor]] = {
    # raw views ("w" is the verify-script-visible name of the return channel)
    "w":       lambda x: x[:, :, CH_RET],
    "dvol":    lambda x: x[:, :, CH_DVOL],
    "rng":     lambda x: x[:, :, CH_RANGE],
    "flow":    lambda x: x[:, :, CH_FLOW],
    "peerc":   lambda x: x[:, :, CH_PEERC],
    "retz":    lambda x: x[:, :, CH_RETZ],
    "flowz":   lambda x: x[:, :, CH_FLOWZ],
    "gap":     lambda x: x[:, :, CH_GAP],
    "shadow":  lambda x: x[:, :, CH_SHADOW],
    "secres":  lambda x: x[:, :, CH_SECRES],
    "bank":    lambda x: x,  # full bank, for the exposure-channel programs
    # shared derived tensors (bit-identical dedup of repeated subexpressions)
    "ret_dm":  lambda x: dm(x[:, :, CH_RET]),                 # demeaned returns
    "gap_dm":  lambda x: dm(x[:, :, CH_GAP]),                 # demeaned gaps
    "ret_cs":  lambda x: x[:, :, CH_RET].cumsum(1),           # 52w return path
    "ret_cs26": lambda x: x[:, :, CH_RET][:, -26:].cumsum(1),  # 26w return path
    "ret_amp": lambda x: torch.fft.rfft(x[:, :, CH_RET], dim=1).abs()[:, 1:],  # raw amplitude spectrum
    "ret_pow": lambda x: power_spectrum(x[:, :, CH_RET]),     # demeaned power spectrum
    "gap_pow": lambda x: power_spectrum(x[:, :, CH_GAP]),
}

# program-parameter name -> namespace key (parameters otherwise match ns keys)
_ARG_TO_NS = {"ret": "w", "bufs": "globals"}


# =========================================================================== #
# CORE PROGRAMS (output[0..110])                                              #
# One named function per evolved program.  Docstring format:                  #
#   output[i] (genome output_N) | family | plain reading                      #
# =========================================================================== #

# --------------------- distribution stats / random features ---------------- #

def return_summary_stats(stats: Tensor) -> Tensor:
    """output[0] (genome output_0) | distribution stats | the 12-col stats node."""
    return stats


def stats_random_relu_projection(stats: Tensor, bufs: Dict[str, Tensor]) -> Tensor:
    """output[1] (genome output_1) | distribution stats | fixed random ReLU
    projection of the stats vector: 12 units, each a u-weighted sum of 6
    hidden ReLU features."""
    h = torch.relu(torch.einsum('nm,kdm->nkd', stats, bufs["srf_W"]) + bufs["srf_b"].unsqueeze(0))
    return (h * bufs["srf_u"].unsqueeze(0)).sum(2)


# ------------------------------ autocorrelation ---------------------------- #

def ret_autocorr_lag1_lag2(ret_dm: Tensor) -> Tensor:
    """output[2] (genome output_2) | autocorrelation | sum-normalized lag-1 and
    lag-2 autocorrelation of demeaned returns."""
    c = ret_dm
    lag2 = (c[:, :-2] * c[:, 2:]).sum(1) / ((c[:, :-2] ** 2).sum(1) + 1e-8)
    return torch.stack([ac1(c), lag2], dim=1)


# --------------------------------- spectral -------------------------------- #

def ret_spectral_centroid_entropy(ret: Tensor, ret_amp: Tensor) -> Tensor:
    """output[3] (genome output_3) | spectral | centroid and entropy of the
    normalized (raw, non-demeaned) amplitude spectrum of returns."""
    p = ret_amp / (ret_amp.sum(1, keepdim=True) + 1e-8)
    idx = torch.arange(p.shape[1], device=ret.device, dtype=torch.float32)
    centroid = (idx[None, :] * p).sum(1)
    entropy = -(p * (p + 1e-12).log()).sum(1)
    return torch.stack([centroid, entropy], dim=1)


# --------------------------- complexity / entropy -------------------------- #

def ret_sign_flip_and_up_rate(ret: Tensor) -> Tensor:
    """output[4] (genome output_4) | complexity/entropy | rate of weekly-change
    sign flips and fraction of up-moves."""
    dw = ret[:, 1:] - ret[:, :-1]
    return torch.stack([(dw[:, 1:] * dw[:, :-1] < 0).float().mean(1),
                        (dw > 0).float().mean(1)], dim=1)


# ------------------------------ random features ---------------------------- #

def ret_time_gaussian_rbf_proj(ret: Tensor, bufs: Dict[str, Tensor]) -> Tensor:
    """output[5] (genome output_5) | random-features | returns projected onto 12
    seeded Gaussian time windows (normalized to unit mass)."""
    t = torch.arange(ret.shape[1], device=ret.device, dtype=torch.float32) / ret.shape[1]
    win = torch.exp(-((t[None, :] - bufs["trf_mu"][:, None]) ** 2)
                    / (2 * bufs["trf_sig"][:, None] ** 2 + 1e-8))
    return ret @ (win / (win.sum(1, keepdim=True) + 1e-8)).transpose(0, 1)


def ret_conv_rf_activation_rate(ret: Tensor, bufs: Dict[str, Tensor]) -> Tensor:
    """output[6] (genome output_6) | random-features | fraction of weeks each of
    the 16 random dilated conv filters fires positive, dilations 2 and 4."""
    o2 = dilated_crf(ret, bufs["crf_w"], dilation=2)
    o4 = dilated_crf(ret, bufs["crf_w"], dilation=4)
    return torch.cat([(o2 > 0).float().mean(2), (o4 > 0).float().mean(2)], dim=1)


# --------------------------------- spectral -------------------------------- #

def ret_envelope_stability(ret: Tensor) -> Tensor:
    """output[7] (genome output_7) | spectral | analytic-signal (Hilbert)
    envelope: coefficient of variation and normalized roughness."""
    mask = _analytic_signal_mask(ret.shape[1], ret.device)
    env = torch.fft.ifft(torch.fft.fft(ret, dim=1) * mask[None, :], dim=1).abs()
    em = env.mean(1) + 1e-8
    return torch.stack([env.std(1) / em,
                        (env[:, 1:] - env[:, :-1]).abs().mean(1) / em], dim=1)


# ------------------------------ random features ---------------------------- #

def ret_conv_rf_maxpool(ret: Tensor, bufs: Dict[str, Tensor]) -> Tensor:
    """output[8] (genome output_8) | random-features | max-pooled responses of
    the 16 random conv filters at dilations 2 and 4."""
    return torch.cat([dilated_crf(ret, bufs["crf_w"], dilation=d).amax(2)
                      for d in (2, 4)], dim=1)


# ---------------------------- up/down asymmetry ---------------------------- #

def ret_updown_extreme_asymmetry(ret: Tensor) -> Tensor:
    """output[9] (genome output_9) | up/down asymmetry | largest up / largest
    down weekly change, their log ratio, and the log up/down energy ratio."""
    dw = ret[:, 1:] - ret[:, :-1]
    up_max = dw.clamp(min=0).amax(1)
    dn_max = (-dw).clamp(min=0).amax(1)
    energy = (((dw.clamp(min=0) ** 2).sum(1) + 1e-6)
              / ((dw.clamp(max=0) ** 2).sum(1) + 1e-6)).log()
    return torch.stack([up_max, dn_max,
                        ((up_max + 1e-6) / (dn_max + 1e-6)).log(), energy], dim=1)


# --------------------------------- spectral -------------------------------- #

def ret_spectral_band_logpower(ret_amp: Tensor) -> Tensor:
    """output[10] (genome output_10) | spectral | log total normalized power in
    5 frequency bands of the raw return spectrum (26 bins split 6/6/6/6/2)."""
    p = ret_amp ** 2
    pn = p / (p.sum(1, keepdim=True) + 1e-8)
    return torch.stack([b.sum(1) for b in pn.split(6, dim=1)], dim=1).clamp(min=1e-8).log()


# ---------------------------- volatility / range --------------------------- #

def ret_permutation_entropy_roughness(ret: Tensor) -> Tensor:
    """output[11] (genome output_11) | volatility/range | ordinal-pattern
    (permutation) entropy of return triples plus first/second-difference
    roughness ratios."""
    code = (ret[:, :-2] < ret[:, 1:-1]).long() * 4 \
        + (ret[:, 1:-1] < ret[:, 2:]).long() * 2 \
        + (ret[:, :-2] < ret[:, 2:]).long()
    H = torch.stack([(code == k).float().mean(1) for k in range(8)], dim=1)
    perm_entropy = -(H * (H + 1e-12).log()).sum(1) / math.log(6.0)
    d1_var = (ret[:, 1:] - ret[:, :-1]).var(1)
    d2_var = (ret[:, 2:] - 2 * ret[:, 1:-1] + ret[:, :-2]).var(1)
    rough1 = ((d1_var + 1e-8) / (ret.var(1) + 1e-8)).sqrt()
    rough2 = ((d2_var + 1e-8) / (d1_var + 1e-8)).sqrt() / (rough1 + 1e-8)
    return torch.stack([perm_entropy, rough1, rough2], dim=1)


# ---------------------------- up/down asymmetry ---------------------------- #

def ret_curvature_stats(ret: Tensor) -> Tensor:
    """output[12] (genome output_12) | up/down asymmetry | second-difference
    magnitude stats and up/down curvature energy log-ratio."""
    c = ret[:, 2:] - 2 * ret[:, 1:-1] + ret[:, :-2]
    ca = c.abs()
    energy = (((c.clamp(min=0) ** 2).sum(1) + 1e-6)
              / ((c.clamp(max=0) ** 2).sum(1) + 1e-6)).log()
    return torch.stack([ca.mean(1), ca.amax(1), energy], dim=1)


# ------------------------------ random features ---------------------------- #

def ret_conv_rf_argmax_position(ret: Tensor, bufs: Dict[str, Tensor]) -> Tensor:
    """output[13] (genome output_13) | random-features | where in the window the
    16 random conv filters peak: mean / spread / range of argmax positions."""
    pos = dilated_crf(ret, bufs["crf_w"], dilation=2).argmax(2).float() / ret.shape[1]
    return torch.stack([pos.mean(1), pos.std(1), pos.amax(1) - pos.amin(1)], dim=1)


# ---------------------------- volatility / range --------------------------- #

def ret_ar_ridge_fit(ret: Tensor, ret_dm: Tensor) -> Tensor:
    """output[14] (genome output_14) | volatility/range | ridge-fit AR(2) and
    AR(3) on demeaned returns: log residual variance and log coef norm each."""
    c = ret_dm

    def fit(X: Tensor, y: Tensor) -> Tensor:
        beta = torch.linalg.solve(
            X.transpose(1, 2) @ X + 1e-3 * torch.eye(X.shape[2], device=ret.device),
            X.transpose(1, 2) @ y.unsqueeze(2)).squeeze(2)
        resid_logvar = ((y - (X @ beta.unsqueeze(2)).squeeze(2)).var(1) + 1e-8).log()
        coef_lognorm = (beta ** 2).sum(1).clamp(min=1e-8).log()
        return torch.stack([resid_logvar, coef_lognorm], dim=1)

    ar2 = fit(torch.stack([c[:, 1:-1], c[:, :-2]], 2), c[:, 2:])
    ar3 = fit(torch.stack([c[:, 2:-1], c[:, 1:-2], c[:, :-3]], 2), c[:, 3:])
    return torch.cat([ar2, ar3], dim=1)


# ------------------------------ drawdown / path ---------------------------- #

def ret_acf_shape(ret: Tensor, ret_dm: Tensor) -> Tensor:
    """output[15] (genome output_15) | drawdown/path | ACF-shape of returns:
    [0] lag/52 of the first local ACF minimum (falls back to 32 if none),
    [1] lag/52 of the first negative ACF value,
    [2] the ACF value at that first local minimum (acf index fm+1 = lag fm+2,
        the same lag as [0])."""
    c, L = ret_dm, ret.shape[1]
    den = (c ** 2).sum(1) + 1e-8
    acf = torch.stack([(c[:, : L - k] * c[:, k:]).sum(1) / den
                       for k in range(1, 33)], dim=1)                     # (B, 32)
    is_min = (acf[:, 1:-1] < acf[:, :-2]) & (acf[:, 1:-1] <= acf[:, 2:])  # interior minima
    has_min = is_min.any(1)
    first_min = is_min.float().argmax(1)
    lag_first_min = torch.where(
        has_min, first_min.float() + 2.0,
        torch.tensor(float(acf.shape[1]), device=ret.device)) / L
    # first-negative trick: argmax of (seen-negative flag * countdown ramp)
    ramp = torch.arange(acf.shape[1], 0, -1, device=ret.device)[None, :]
    lag_first_neg = ((acf < 0).cumsum(1).clamp(max=1) * ramp).argmax(1).float() / L
    idx = (first_min + 1).clamp(max=acf.shape[1] - 1)
    acf_after_min = acf.gather(1, idx.unsqueeze(1)).squeeze(1)
    return torch.stack([lag_first_min, lag_first_neg, acf_after_min], dim=1)


# --------------------------- concentration (HHI) --------------------------- #

def ret_kde_mode_stats(ret: Tensor, ret_dm: Tensor) -> Tensor:
    """output[16] (genome output_16) | concentration (HHI) | soft KDE mode of
    z-scored returns (bandwidth 5/9, softmax at inverse-temperature 4),
    mode-median spread, and the fraction of |z| < 0.5."""
    z = ret_dm / ret.std(1, keepdim=True).clamp(min=1e-6)
    ctr = torch.linspace(-2.5, 2.5, 10, device=ret.device)
    kde = (4.0 * ((-0.5 * ((ctr[None, None, :] - z.unsqueeze(2)) / (5.0 / 9.0)) ** 2)
                  .exp().sum(1))).softmax(1)
    mode = kde.mul(ctr[None, :]).sum(1)
    return torch.stack([mode, mode - z.median(1).values,
                        (z.abs() < 0.5).float().mean(1)], dim=1)


# --------------------------------- momentum -------------------------------- #

def ret_momentum_and_ac1(ret: Tensor) -> Tensor:
    """output[17] (genome output_18) | momentum | 4w sum, 13w-vs-prior-13w sum
    spread, and lag-1 autocorrelation of raw returns."""
    return torch.stack([ret[:, -4:].sum(1),
                        ret[:, -13:].sum(1) - ret[:, -26:-13].sum(1),
                        ac1(ret)], dim=1)


def ret_squared_dynamics(ret_dm: Tensor) -> Tensor:
    """output[18] (genome output_19) | momentum | vol clustering: lag-1 autocorr
    of squared demeaned returns, recent/old vol log-ratio, recent vol level."""
    sq = ret_dm ** 2
    return torch.stack([ac1(sq),
                        ((sq[:, -13:].mean(1) + 1e-8) / (sq[:, :13].mean(1) + 1e-8)).log(),
                        sq[:, -13:].mean(1).sqrt()], dim=1)


def ret_trailing_mean_ladder(ret: Tensor) -> Tensor:
    """output[19] (genome output_20) | momentum | trailing mean returns over
    2 / 8 / 26 / 52 weeks."""
    return torch.stack([ret[:, -2:].mean(1), ret[:, -8:].mean(1),
                        ret[:, -26:].mean(1), ret[:, -52:].mean(1)], dim=1)


# ---------------------------- volatility / range --------------------------- #

def range_level_trend(rng: Tensor) -> Tensor:
    """output[20] (genome output_21) | volatility/range | 13w range level and
    4w-vs-26w range trend."""
    return torch.stack([rng[:, -13:].mean(1),
                        rng[:, -4:].mean(1) - rng[:, -26:].mean(1)], dim=1)


# ---------------------------- liquidity / volume --------------------------- #

def dvol_momentum(dvol: Tensor) -> Tensor:
    """output[21] (genome output_22) | liquidity/volume | 4w dollar-volume level
    and 13w-vs-prior-13w spread."""
    return torch.stack([dvol[:, -4:].mean(1),
                        dvol[:, -13:].mean(1) - dvol[:, -26:-13].mean(1)], dim=1)


# ---------------------------- volatility / range --------------------------- #

def ret_range_leverage(ret: Tensor, rng: Tensor) -> Tensor:
    """output[22] (genome output_23) | volatility/range | range-weighted return
    serial product and the latest return x range interaction."""
    return torch.stack([((ret[:, 1:] * ret[:, :-1]) * rng[:, 1:]).mean(1),
                        ret[:, -1] * rng[:, -1]], dim=1)


def range_ac_level_vol(rng: Tensor) -> Tensor:
    """output[23] (genome output_24) | volatility/range | demeaned range: lag-1
    autocorrelation, 26w level, full-window std."""
    g = dm(rng)
    return torch.stack([ac1(g), g[:, -26:].mean(1), g.std(1)], dim=1)


def flow_range_products(flow: Tensor, rng: Tensor) -> Tensor:
    """output[24] (genome output_27) | volatility/range | recent flow x range
    product and range-weighted flow serial product."""
    return torch.stack([(flow[:, -4:] * rng[:, -4:]).mean(1),
                        ((flow[:, 1:] * flow[:, :-1]) * rng[:, 1:]).mean(1)], dim=1)


# ------------------------------ variance-ratio ----------------------------- #

def ret_variance_ratios(ret: Tensor) -> Tensor:
    """output[25] (genome output_28) | variance-ratio | Lo-MacKinlay style
    variance ratios at 4w and 13w aggregation."""
    var1 = ret.var(1)
    vr4 = (ret.reshape(ret.shape[0], 13, 4).sum(2).var(1) + 1e-8) / (4 * var1 + 1e-8)
    vr13 = (ret.reshape(ret.shape[0], 4, 13).sum(2).var(1) + 1e-8) / (13 * var1 + 1e-8)
    return torch.stack([vr4, vr13], dim=1)


# -------------------------------- order-flow ------------------------------- #

def flow_macd_curvature(flow: Tensor) -> Tensor:
    """output[26] (genome output_29) | order-flow | short-vs-mid flow spread and
    13w-grid flow curvature."""
    m13 = flow[:, -13:].mean(1)
    return torch.stack([flow[:, -4:].mean(1) - m13,
                        m13 - 2 * flow[:, -26:-13].mean(1) + flow[:, -39:-26].mean(1)], dim=1)


# ---------------------------- volatility / range --------------------------- #

def range_after_down_vs_up(ret: Tensor, rng: Tensor) -> Tensor:
    """output[27] (genome output_30) | volatility/range | down-masked minus
    up-masked mean of next-week range (both averaged over all 51 transitions,
    not per mask count), plus the 4w range level."""
    down = (ret[:, :-1] < 0).float()
    up = (ret[:, :-1] > 0).float()
    return torch.stack([(rng[:, 1:] * down).mean(1) - (rng[:, 1:] * up).mean(1),
                        rng[:, -4:].mean(1)], dim=1)


# --------------------------------- reversal -------------------------------- #

def ret_weighted_reversal(ret: Tensor) -> Tensor:
    """output[28] (genome output_31) | reversal | two geometrically weighted
    recent-return kernels (3-tap and 4-tap)."""
    return torch.stack([wrev(ret),
                        ret[:, -1] + 0.6 * ret[:, -2] + 0.3 * ret[:, -3] + 0.15 * ret[:, -4]],
                       dim=1)


# --------------------------- peer / idiosyncratic -------------------------- #

def peerc_reversal(peerc: Tensor) -> Tensor:
    """output[29] (genome output_33) | peer/idiosyncratic | weighted reversal and
    negated serial product of the peer-comparison channel."""
    return torch.stack([wrev(peerc), -(peerc[:, 1:] * peerc[:, :-1]).mean(1)], dim=1)


def peerc_tstat_13_26(peerc: Tensor) -> Tensor:
    """output[30] (genome output_35) | peer/idiosyncratic | 13w and 26w t-stats
    of the peer-comparison channel (eps 1e-3)."""
    return torch.stack([peerc[:, -13:].mean(1) / (peerc[:, -13:].std(1) + 1e-3),
                        peerc[:, -26:].mean(1) / (peerc[:, -26:].std(1) + 1e-3)], dim=1)


# --------------------------------- momentum -------------------------------- #

def ret_mid_horizon_means(ret: Tensor) -> Tensor:
    """output[31] (genome output_37) | momentum | mid-horizon mean returns that
    exclude the most recent weeks (45-13, 39-13, 26-4)."""
    return torch.stack([ret[:, -45:-13].mean(1), ret[:, -39:-13].mean(1),
                        ret[:, -26:-4].mean(1)], dim=1)


# ---------------------------- liquidity / volume --------------------------- #

def range_acvolslope(rng: Tensor) -> Tensor:
    """output[32] (genome output_39) | liquidity/volume | @acvolslope on range."""
    return acvolslope(rng)


def dvol_acvolslope(dvol: Tensor) -> Tensor:
    """output[33] (genome output_40) | liquidity/volume | @acvolslope on volume."""
    return acvolslope(dvol)


# ----------------------------------- gap ----------------------------------- #

def gap_reversal_snap(gap: Tensor) -> Tensor:
    """output[34] (genome output_41) | gap | 2-tap gap reversal, negated serial
    product, 13w gap level."""
    return torch.stack([gap[:, -1] + 0.5 * gap[:, -2],
                        -(gap[:, 1:] * gap[:, :-1]).mean(1),
                        gap[:, -13:].mean(1)], dim=1)


# ---------------------------------- shadow --------------------------------- #

def shadow_level_reversal(shadow: Tensor) -> Tensor:
    """output[35] (genome output_42) | shadow | 2-tap shadow reversal, 26w level,
    negated serial product."""
    return torch.stack([shadow[:, -1] + 0.5 * shadow[:, -2],
                        shadow[:, -26:].mean(1),
                        -(shadow[:, 1:] * shadow[:, :-1]).mean(1)], dim=1)


# --------------------------------- momentum -------------------------------- #

def ret_short_macd_curvature(ret: Tensor) -> Tensor:
    """output[36] (genome output_43) | momentum | short-horizon MACD spread and
    4w-grid curvature of returns."""
    return torch.stack([ret[:, -4:].mean(1) - ret[:, -12:-4].mean(1),
                        ret[:, -2:].mean(1) - 2 * ret[:, -6:-2].mean(1) + ret[:, -10:-6].mean(1)],
                       dim=1)


# -------------------------------- order-flow ------------------------------- #

def flow_dvol_corr(flow: Tensor, dvol: Tensor) -> Tensor:
    """output[37] (genome output_44) | order-flow | flow-volume correlation over
    26w and 13w."""
    return torch.stack([corr(flow[:, -26:], dvol[:, -26:]),
                        corr(flow[:, -13:], dvol[:, -13:])], dim=1)


# ------------------------------ drawdown / path ---------------------------- #

def ret_drawdown_frac_maxdd(ret_cs: Tensor) -> Tensor:
    """output[38] (genome output_45) | drawdown/path | fraction of weeks under
    water and the max drawdown of the 52w return path."""
    peak = ret_cs.cummax(1).values
    return torch.stack([(ret_cs < peak).float().mean(1),
                        (peak - ret_cs).amax(1)], dim=1)


def ret_drawdown_frac_end26(ret_cs26: Tensor) -> Tensor:
    """output[39] (genome output_46) | drawdown/path | 26w path: fraction under
    water and the CURRENT (end-of-window) drawdown."""
    peak = ret_cs26.cummax(1).values
    return torch.stack([(ret_cs26 < peak).float().mean(1),
                        (peak - ret_cs26)[:, -1]], dim=1)


def ret_drawdown_end_runup(ret_cs: Tensor) -> Tensor:
    """output[40] (genome output_47) | drawdown/path | current drawdown and total
    run-up from the path minimum, 52w."""
    return torch.stack([(ret_cs.cummax(1).values - ret_cs)[:, -1],
                        ret_cs[:, -1] - ret_cs.amin(1)], dim=1)


# -------------------------------- flowz/flow ------------------------------- #

def flowz_momrev3(flowz: Tensor) -> Tensor:
    """output[41] (genome output_48) | flowz/flow | @momrev3(26) on z-scored flow."""
    return momrev3(flowz, 26)


def flowz_volac(flowz: Tensor) -> Tensor:
    """output[42] (genome output_49) | flowz/flow | @volac on z-scored flow."""
    return volac(flowz)


# ------------------------------ drawdown / path ---------------------------- #

def ret_path_argextrema_26(ret_cs26: Tensor) -> Tensor:
    """output[43] (genome output_50) | drawdown/path | recency of the 26w path
    high and low (@cumargpos)."""
    return cumargpos(ret_cs26, 26.0)


# ---------------------------- up/down asymmetry ---------------------------- #

def ret_upvol_8(ret: Tensor) -> Tensor:
    """output[44] (genome output_52) | up/down asymmetry | @upvol, 8w recent leg."""
    return upvol(ret, 8)


def ret_upvol_26(ret: Tensor) -> Tensor:
    """output[45] (genome output_53) | up/down asymmetry | @upvol, 26w recent leg."""
    return upvol(ret, 26)


# --------------------------------- spectral -------------------------------- #

def ret_spectral_peak(ret_pow: Tensor) -> Tensor:
    """output[46] (genome output_54) | spectral | dominant-frequency position and
    peak-to-mean power ratio of the demeaned return spectrum."""
    return torch.stack([ret_pow.argmax(1).float() / ret_pow.shape[1],
                        ret_pow.amax(1) / (ret_pow.mean(1) + 1e-8)], dim=1)


# --------------------------------- lead-lag -------------------------------- #

def leadlag_ret_dvol_corr(ret: Tensor, dvol: Tensor) -> Tensor:
    """output[47] (genome output_55) | lead-lag | correlation of returns with
    2-week-lagged volume, 24w and 12w windows."""
    return torch.stack([corr(ret[:, -24:], dvol[:, -26:-2]),
                        corr(ret[:, -12:], dvol[:, -14:-2])], dim=1)


def leadlag_ret_flow_corr(ret: Tensor, flow: Tensor) -> Tensor:
    """output[48] (genome output_56) | lead-lag | correlation of returns with
    2-week-lagged flow, 24w and 12w windows."""
    return torch.stack([corr(ret[:, -24:], flow[:, -26:-2]),
                        corr(ret[:, -12:], flow[:, -14:-2])], dim=1)


# ------------------------------ drawdown / path ---------------------------- #

def ret_path_argextrema_52(ret_cs: Tensor) -> Tensor:
    """output[49] (genome output_57) | drawdown/path | recency of the 52w path
    high and low (@cumargpos)."""
    return cumargpos(ret_cs, 52.0)


# ---------------------------------- shadow --------------------------------- #

def shadow_momrev3_26(shadow: Tensor) -> Tensor:
    """output[50] (genome output_58) | shadow | @momrev3(26) on the shadow channel."""
    return momrev3(shadow, 26)


def shadow_momrev3_52(shadow: Tensor) -> Tensor:
    """output[51] (genome output_59) | shadow | @momrev3(52) on the shadow channel."""
    return momrev3(shadow, 52)


def shadow_volac(shadow: Tensor) -> Tensor:
    """output[52] (genome output_60) | shadow | @volac on the shadow channel."""
    return volac(shadow)


# ----------------------------------- gap ----------------------------------- #

def gap_gapmom_52(gap: Tensor) -> Tensor:
    """output[53] (genome output_62) | gap | @gapmom(52) on the gap channel."""
    return gapmom(gap, 52)


def gap_gapmom_39(gap: Tensor) -> Tensor:
    """output[54] (genome output_63) | gap | @gapmom(39) on the gap channel."""
    return gapmom(gap, 39)


# ---------------------------- volatility / range --------------------------- #

def range_vol_regime_26(rng: Tensor) -> Tensor:
    """output[55] (genome output_64) | volatility/range | @rgvol(26) on range."""
    return rgvol(rng, 26)


def range_vol_regime_39(rng: Tensor) -> Tensor:
    """output[56] (genome output_65) | volatility/range | @rgvol(39) on range."""
    return rgvol(rng, 39)


# ------------------------------ drawdown / path ---------------------------- #

def ret_rescaled_range(ret: Tensor) -> Tensor:
    """output[57] (genome output_66) | drawdown/path | R/S (Hurst) statistic of
    returns over 26w and 13w."""
    return torch.stack([rescaled_range(ret[:, -26:]),
                        rescaled_range(ret[:, -13:])], dim=1)


# ---------------------------- volatility / range --------------------------- #

def retz_range_corr(retz: Tensor, rng: Tensor) -> Tensor:
    """output[58] (genome output_68) | volatility/range | correlation of z-scored
    returns with range, 39w and 13w."""
    return torch.stack([corr(retz[:, -39:], rng[:, -39:]),
                        corr(retz[:, -13:], rng[:, -13:])], dim=1)


def range_regime_shift(rng: Tensor) -> Tensor:
    """output[59] (genome output_70) | volatility/range | signed-sqrt 8w-vs-39w
    range shift and 9w-grid range curvature."""
    m = rng[:, -8:].mean(1) - rng[:, -39:].mean(1)
    return torch.stack([signed_sqrt(m),
                        rng[:, -4:].mean(1) - 2 * rng[:, -13:-4].mean(1) + rng[:, -22:-13].mean(1)],
                       dim=1)


# ---------------------------- liquidity / volume --------------------------- #

def dvol_regime_shift(dvol: Tensor) -> Tensor:
    """output[60] (genome output_71) | liquidity/volume | signed-sqrt 8w-vs-39w
    volume shift and 9w-grid volume curvature."""
    m = dvol[:, -8:].mean(1) - dvol[:, -39:].mean(1)
    return torch.stack([signed_sqrt(m),
                        dvol[:, -4:].mean(1) - 2 * dvol[:, -13:-4].mean(1) + dvol[:, -22:-13].mean(1)],
                       dim=1)


# -------------------------------- order-flow ------------------------------- #

def flow_regime_shift(flow: Tensor) -> Tensor:
    """output[61] (genome output_72) | order-flow | signed-sqrt 8w-vs-39w flow
    shift and 9w-grid flow curvature."""
    m = flow[:, -8:].mean(1) - flow[:, -39:].mean(1)
    return torch.stack([signed_sqrt(m),
                        flow[:, -4:].mean(1) - 2 * flow[:, -13:-4].mean(1) + flow[:, -22:-13].mean(1)],
                       dim=1)


# ---------------------------- volatility / range --------------------------- #

def ret_variance_ratio_diffs(ret: Tensor) -> Tensor:
    """output[62] (genome output_73) | volatility/range | variance ratios of
    1/2/4-lag differences of 39w returns."""
    r = ret[:, -39:]
    d1, d2, d4 = r[:, 1:] - r[:, :-1], r[:, 2:] - r[:, :-2], r[:, 4:] - r[:, :-4]
    return torch.stack([(d1.var(1) + 1e-8) / (r.var(1) + 1e-8),
                        (d2.var(1) + 1e-8) / (d1.var(1) + 1e-8),
                        (d4.var(1) + 1e-8) / (d2.var(1) + 1e-8)], dim=1)


# ------------------------------ drawdown / path ---------------------------- #

def ret_updown_dd_balance_39(ret: Tensor) -> Tensor:
    """output[63] (genome output_74) | drawdown/path | max run-up minus max
    drawdown of the 39w path, and their ratio (eps 1e-6)."""
    cs = ret[:, -39:].cumsum(1)
    runup = (cs - cs.cummin(1).values).amax(1)
    drawdn = (cs.cummax(1).values - cs).amax(1)
    return torch.stack([runup - drawdn, (runup + 1e-6) / (drawdn + 1e-6)], dim=1)


# --------------------------------- skew/tail ------------------------------- #

def ret_skew_by_range_regime(ret: Tensor, rng: Tensor) -> Tensor:
    """output[64] (genome output_75) | skew/tail | return skewness conditional on
    high-range vs low-range weeks (median split over 39w)."""
    r39, g39 = ret[:, -39:], rng[:, -39:]
    med = g39.median(1, keepdim=True).values
    return torch.stack([masked_skew(r39, (g39 > med).float()),
                        masked_skew(r39, (g39 <= med).float())], dim=1)


# -------------------------------- order-flow ------------------------------- #

def flow_vwap_time_center(flow: Tensor) -> Tensor:
    """output[65] (genome output_77) | order-flow | time centroid of shifted 26w
    flow mass and the share of mass in the last 8 weeks."""
    v = flow[:, -26:] - flow[:, -26:].amin(1, keepdim=True) + 1e-6
    t = torch.arange(26.0, device=flow.device) / 26.0
    return torch.stack([(v * t).sum(1) / (v.sum(1) + 1e-8),
                        v[:, -8:].sum(1) / (v.sum(1) + 1e-8)], dim=1)


# ------------------------------ EWMA momentum ------------------------------ #

def ret_ewma_momentum(ret: Tensor) -> Tensor:
    """output[66] (genome output_79) | EWMA momentum | decayed return sums,
    26w lam=0.88 and 13w lam=0.80."""
    return torch.stack([ewma_sum(ret, 0.88, 26), ewma_sum(ret, 0.80, 13)], dim=1)


# ----------------------------- idio EWMA / path ---------------------------- #

def peerc_ewma_momentum(peerc: Tensor) -> Tensor:
    """output[67] (genome output_80) | idio EWMA/path | decayed peerc sums,
    26w lam=0.88 and 13w lam=0.80."""
    return torch.stack([ewma_sum(peerc, 0.88, 26), ewma_sum(peerc, 0.80, 13)], dim=1)


# ------------------------------ drawdown / path ---------------------------- #

def ret_path_quantile_position(ret_cs: Tensor) -> Tensor:
    """output[68] (genome output_81) | drawdown/path | tanh(24 * distance of the
    path end above its 43% quantile) and distance above its 92% quantile."""
    return torch.stack([torch.tanh(24.0 * (ret_cs[:, -1] - ret_cs.quantile(0.43, dim=1))),
                        ret_cs[:, -1] - ret_cs.quantile(0.92, dim=1)], dim=1)


# --------------------------- concentration (HHI) --------------------------- #

def dvol_concentration_hhi(dvol: Tensor) -> Tensor:
    """output[69] (genome output_83) | concentration (HHI) | softmax-HHI of
    volume, 13w level and 13w-vs-prior-13w change."""
    h13 = hhi(dvol[:, -13:])
    return torch.stack([h13 - hhi(dvol[:, -26:-13]), h13], dim=1)


# --------------------------------- spectral -------------------------------- #

def lowfreq_share_ret_range(ret_pow: Tensor, rng: Tensor) -> Tensor:
    """output[70] (genome output_84) | spectral | low-frequency power share of
    returns and of range."""
    return torch.stack([lowfreq_share(ret_pow),
                        lowfreq_share(power_spectrum(rng))], dim=1)


def lowfreq_share_ret_dvol(ret_pow: Tensor, dvol: Tensor) -> Tensor:
    """output[71] (genome output_85) | spectral | low-frequency power share of
    returns and of volume."""
    return torch.stack([lowfreq_share(ret_pow),
                        lowfreq_share(power_spectrum(dvol))], dim=1)


# ----------------------------- idio EWMA / path ---------------------------- #

def peerc_drawdown_runup(peerc: Tensor) -> Tensor:
    """output[72] (genome output_86) | idio EWMA/path | max drawdown and max
    run-up of the cumulative peerc path."""
    cs = peerc.cumsum(1)
    return torch.stack([(cs.cummax(1).values - cs).amax(1),
                        (cs - cs.cummin(1).values).amax(1)], dim=1)


# ------------------------------ EWMA momentum ------------------------------ #

def ret_ewma_momentum_slow(ret: Tensor) -> Tensor:
    """output[73] (genome output_87) | EWMA momentum | slow decayed return sums,
    52w lam=0.95 and 26w lam=0.92."""
    return torch.stack([ewma_sum(ret, 0.95, 52), ewma_sum(ret, 0.92, 26)], dim=1)


# --------------------------------- flow EWMA ------------------------------- #

def flow_ewma_momentum(flow: Tensor) -> Tensor:
    """output[74] (genome output_89) | flow EWMA | decayed flow sums,
    26w lam=0.88 and 13w lam=0.8."""
    return torch.stack([ewma_sum(flow, 0.88, 26), ewma_sum(flow, 0.8, 13)], dim=1)


# ------------------------------ EWMA momentum ------------------------------ #

def ret_ewma_vs_mean(ret: Tensor) -> Tensor:
    """output[75] (genome output_91) | EWMA momentum | normalized EWMA minus the
    plain trailing mean, 26w/0.88 and 13w/0.80 (Python-float normalizers are
    part of the frozen numerics)."""
    return torch.stack(
        [ewma_sum(ret, 0.88, 26) * (1 - 0.88) / (1 - 0.88 ** 26) - ret[:, -26:].mean(1),
         ewma_sum(ret, 0.8, 13) * (1 - 0.80) / (1 - 0.80 ** 13) - ret[:, -13:].mean(1)],
        dim=1)


# ------------------------------ random features ---------------------------- #

def ret_sine_conv_features(ret: Tensor) -> Tensor:
    """output[76] (genome output_92) | random-features | 6-filter sinusoid
    (DCT-II-like) conv bank: RMS of max responses on median-z-scored returns
    and mean |response| on raw returns."""
    f = _sine_filter_bank(ret.device)
    z = (ret - ret.median(1, keepdim=True).values) / (ret.std(1, keepdim=True) + 1e-8)
    return torch.stack([F.conv1d(z.unsqueeze(1), f, padding=2).amax(2).pow(2).mean(1).sqrt(),
                        F.conv1d(ret.unsqueeze(1), f, padding=2).abs().mean(2).mean(1)], dim=1)


# --------------------------------- gap EWMA -------------------------------- #

def gap_ewma_momentum(gap: Tensor) -> Tensor:
    """output[77] (genome output_93) | gap EWMA | decayed gap sums,
    26w lam=0.88 and 13w lam=0.8."""
    return torch.stack([ewma_sum(gap, 0.88, 26), ewma_sum(gap, 0.8, 13)], dim=1)


# ------------------------------ EWMA momentum ------------------------------ #

def ret_ewma_momentum_fastslow(ret: Tensor) -> Tensor:
    """output[78] (genome output_94) | EWMA momentum | very fast (8w lam=0.5) and
    slow (26w lam=0.92) decayed return sums."""
    return torch.stack([ewma_sum(ret, 0.5, 8), ewma_sum(ret, 0.92, 26)], dim=1)


# ----------------------------- idio EWMA / path ---------------------------- #

def peerc_ewma_momentum_fast(peerc: Tensor) -> Tensor:
    """output[79] (genome output_95) | idio EWMA/path | fast decayed peerc sums,
    13w lam=0.7 and 8w lam=0.6."""
    return torch.stack([ewma_sum(peerc, 0.7, 13), ewma_sum(peerc, 0.6, 8)], dim=1)


# --------------------------------- spectral -------------------------------- #

def peerc_lowfreq_share(peerc: Tensor) -> Tensor:
    """output[80] (genome output_96) | spectral | low-frequency power share of
    peerc, full window and last 26w."""
    return torch.stack([lowfreq_share(power_spectrum(peerc)),
                        lowfreq_share(power_spectrum(peerc[:, -26:]))], dim=1)


# --------------------------- concentration (HHI) --------------------------- #

def flow_concentration_hhi(flow: Tensor) -> Tensor:
    """output[81] (genome output_97) | concentration (HHI) | softmax-HHI of flow,
    13w level and 13w-vs-prior-13w change."""
    h13 = hhi(flow[:, -13:])
    return torch.stack([h13 - hhi(flow[:, -26:-13]), h13], dim=1)


# --------------------------------- gap EWMA -------------------------------- #

def gap_ewma_momentum_fastslow(gap: Tensor) -> Tensor:
    """output[82] (genome output_98) | gap EWMA | very fast (8w lam=0.5) and slow
    (52w lam=0.95) decayed gap sums."""
    return torch.stack([ewma_sum(gap, 0.5, 8), ewma_sum(gap, 0.95, 52)], dim=1)


# --------------------------------- spectral -------------------------------- #

def gap_lowfreq_share(gap: Tensor, gap_pow: Tensor) -> Tensor:
    """output[83] (genome output_99) | spectral | low-frequency power share of
    gaps, full window and last 26w."""
    return torch.stack([lowfreq_share(gap_pow),
                        lowfreq_share(power_spectrum(gap[:, -26:]))], dim=1)


# -------------------------------- shadow EWMA ------------------------------ #

def shadow_ewma_momentum_fast(shadow: Tensor) -> Tensor:
    """output[84] (genome output_100) | shadow EWMA | fast decayed shadow sums,
    13w lam=0.7 and 8w lam=0.6."""
    return torch.stack([ewma_sum(shadow, 0.7, 13), ewma_sum(shadow, 0.6, 8)], dim=1)


# --------------------------------- flow EWMA ------------------------------- #

def flow_ewma_momentum_fastslow(flow: Tensor) -> Tensor:
    """output[85] (genome output_101) | flow EWMA | very fast (8w lam=0.5) and
    slow (52w lam=0.95) decayed flow sums."""
    return torch.stack([ewma_sum(flow, 0.5, 8), ewma_sum(flow, 0.95, 52)], dim=1)


# ------------------------------ autocorrelation ---------------------------- #

def ret_autocorr_multilag(ret_dm: Tensor) -> Tensor:
    """output[86] (genome output_102) | autocorrelation | mean-normalized
    autocorrelation of demeaned returns at lags 2, 4, 8."""
    c = ret_dm
    den = c.pow(2).mean(1) + 1e-8
    return torch.stack([(c[:, 2:] * c[:, :-2]).mean(1) / den,
                        (c[:, 4:] * c[:, :-4]).mean(1) / den,
                        (c[:, 8:] * c[:, :-8]).mean(1) / den], dim=1)


# ------------------------------- gap path/dd ------------------------------- #

def gap_drawdown_runup(gap: Tensor) -> Tensor:
    """output[87] (genome output_103) | gap path/dd | max drawdown and max run-up
    of the cumulative gap path."""
    cs = gap.cumsum(1)
    return torch.stack([(cs.cummax(1).values - cs).amax(1),
                        (cs - cs.cummin(1).values).amax(1)], dim=1)


# ------------------------------ EWMA momentum ------------------------------ #

def ret_ewma_vol(ret: Tensor) -> Tensor:
    """output[88] (genome output_104) | EWMA momentum | EWMA volatility of
    returns, 26w/0.88 and 13w/0.7."""
    return torch.stack([ewma_vol(ret, 0.88, 26), ewma_vol(ret, 0.7, 13)], dim=1)


# ----------------------------------- gap ----------------------------------- #

def gap_vol_trend_26(gap: Tensor) -> Tensor:
    """output[89] (genome output_105) | gap | 26w gap vol signed against the 26w
    gap direction, plus mean |weekly gap change|."""
    return torch.stack([-gap[:, -26:].std(1) * torch.sign(gap[:, -1] - gap[:, -26]),
                        (gap[:, 1:] - gap[:, :-1]).abs().mean(1)], dim=1)


def gap_vol_trend_39(gap: Tensor) -> Tensor:
    """output[90] (genome output_106) | gap | 39w gap vol signed against the 26w
    gap direction, plus mean |weekly gap change|."""
    return torch.stack([-gap[:, -39:].std(1) * torch.sign(gap[:, -1] - gap[:, -26]),
                        (gap[:, 1:] - gap[:, :-1]).abs().mean(1)], dim=1)


# --------------------------------- gap EWMA -------------------------------- #

def leadlag_ret_gap_and_retz_ewma(ret: Tensor, gap: Tensor, retz: Tensor) -> Tensor:
    """output[91] (genome output_107) | gap EWMA | correlation of returns with
    2-week-lagged gaps (24w, 12w) plus fast EWMA sums of z-scored returns."""
    return torch.stack([corr(ret[:, -24:], gap[:, -26:-2]),
                        corr(ret[:, -12:], gap[:, -14:-2]),
                        ewma_sum(retz, 0.7, 13),
                        ewma_sum(retz, 0.6, 8)], dim=1)


# ----------------------------- idio EWMA / path ---------------------------- #

def peerc_ewma_tstat(peerc: Tensor) -> Tensor:
    """output[92] (genome output_109) | idio EWMA/path | EWMA t-stats of peerc:
    decayed sum over decayed vol (eps 1e-3), 26w/0.88 and 13w/0.7."""
    return torch.stack([ewma_sum(peerc, 0.88, 26) / (ewma_vol(peerc, 0.88, 26) + 1e-3),
                        ewma_sum(peerc, 0.7, 13) / (ewma_vol(peerc, 0.7, 13) + 1e-3)], dim=1)


def peerc_gap_ewma_vol_tstat(peerc: Tensor, gap: Tensor) -> Tensor:
    """output[93] (genome output_110) | gap EWMA | EWMA vols of peerc and EWMA
    t-stats of gaps (eps 1e-3), 26w/0.88 and 13w/0.7."""
    return torch.stack([ewma_vol(peerc, 0.88, 26),
                        ewma_vol(peerc, 0.7, 13),
                        ewma_sum(gap, 0.88, 26) / (ewma_vol(gap, 0.88, 26) + 1e-3),
                        ewma_sum(gap, 0.7, 13) / (ewma_vol(gap, 0.7, 13) + 1e-3)], dim=1)


# ----------------------------------- gap ----------------------------------- #

def triple_serial_ret_gap(ret_dm: Tensor, gap_dm: Tensor) -> Tensor:
    """output[94] (genome output_111) | gap | 3-term serial products (skew-like)
    of demeaned returns and gaps."""
    return torch.stack([triple_serial(ret_dm), triple_serial(gap_dm)], dim=1)


# --------------------------------- gap EWMA -------------------------------- #

def gap_absewma_volregime_asym(ret: Tensor, gap: Tensor, peerc: Tensor,
                               ret_dm: Tensor) -> Tensor:
    """output[95] (genome output_112) | gap EWMA | decayed |gap| sum, 13w/52w
    EWMA-vol regime ratio (eps 1e-4), and leverage-asymmetry serial products of
    returns and peerc."""
    return torch.stack([ewma_sum(gap.abs(), 0.88, 26),
                        (ewma_vol(ret, 0.7, 13) + 1e-4) / (ewma_vol(ret, 0.95, 52) + 1e-4),
                        vol_asym_serial(ret_dm),
                        vol_asym_serial(dm(peerc))], dim=1)


# ----------------------------------- gap ----------------------------------- #

def quad_serial_ret_gap(ret_dm: Tensor, gap_dm: Tensor) -> Tensor:
    """output[96] (genome output_113) | gap | 4-term serial products
    (kurtosis-like) of demeaned returns and gaps."""
    return torch.stack([quad_serial(ret_dm), quad_serial(gap_dm)], dim=1)


def ret_gap_ac_decay_and_skip(ret: Tensor, gap: Tensor,
                              ret_dm: Tensor, gap_dm: Tensor) -> Tensor:
    """output[97] (genome output_114) | gap | change in lag-1 autocorrelation
    (recent 13w minus prior 13w) for returns and gaps, plus lag-0/2/4 triple
    serial products."""
    return torch.stack([ac1_meannorm(dm(ret[:, -13:])) - ac1_meannorm(dm(ret[:, -26:-13])),
                        ac1_meannorm(dm(gap[:, -13:])) - ac1_meannorm(dm(gap[:, -26:-13])),
                        skip_triple_serial(ret_dm),
                        skip_triple_serial(gap_dm)], dim=1)


# ----------------------------- idio EWMA / path ---------------------------- #

def ewma_decay_spread_ret_peerc(ret: Tensor, peerc: Tensor) -> Tensor:
    """output[98] (genome output_115) | idio EWMA/path | slow-minus-fast decay
    spread (0.88 vs 0.7 over 26w) for returns and peerc."""
    return torch.stack([ewma_sum(ret, 0.88, 26) - ewma_sum(ret, 0.7, 26),
                        ewma_sum(peerc, 0.88, 26) - ewma_sum(peerc, 0.7, 26)], dim=1)


def peerc_range_ewma_vol_ratio(peerc: Tensor, rng: Tensor) -> Tensor:
    """output[99] (genome output_116) | idio EWMA/path | peerc-to-range EWMA vol
    ratios (eps 1e-4), 13w/0.7 and 26w/0.88."""
    return torch.stack(
        [(ewma_vol(peerc, 0.7, 13) + 1e-4) / (ewma_vol(rng, 0.7, 13) + 1e-4),
         (ewma_vol(peerc, 0.88, 26) + 1e-4) / (ewma_vol(rng, 0.88, 26) + 1e-4)], dim=1)


def trend_r2_and_triple_serials(peerc: Tensor, retz: Tensor, shadow: Tensor,
                                ret_cs26: Tensor) -> Tensor:
    """output[100] (genome output_117) | idio EWMA/path | R^2 of a linear trend
    on the 26w return and peerc paths, plus triple serial products of z-scored
    returns and shadow."""
    return torch.stack([trend_r2(ret_cs26),
                        trend_r2(peerc[:, -26:].cumsum(1)),
                        triple_serial(dm(retz)),
                        triple_serial(dm(shadow))], dim=1)


# ----------------------------------- other --------------------------------- #

def ret_signed_conditional_ac(ret_dm: Tensor) -> Tensor:
    """output[101] (genome output_118) | other | lag-1 autocorrelation computed
    separately over down-weeks and up-weeks (sum-normalized)."""
    c = ret_dm
    prod = c[:, 1:] * c[:, :-1]
    dn = (c < 0).float()[:, 1:]
    up = 1 - dn
    return torch.stack([(prod * dn).sum(1) / ((c[:, :-1].pow(2) * dn).sum(1) + 1e-8),
                        (prod * up).sum(1) / ((c[:, :-1].pow(2) * up).sum(1) + 1e-8)], dim=1)


# ----------------------------- idio EWMA / path ---------------------------- #

def signed_sqrt_ewma_ret_peerc(ret: Tensor, peerc: Tensor) -> Tensor:
    """output[102] (genome output_119) | idio EWMA/path | decayed sums (26w/0.88)
    of signed-sqrt returns and signed-sqrt peerc."""
    return torch.stack([ewma_sum(signed_sqrt(ret), 0.88, 26),
                        ewma_sum(signed_sqrt(peerc), 0.88, 26)], dim=1)


# --------------------------------- gap EWMA -------------------------------- #

def range_deflated_ret_and_gap_ssqrt_ewma(ret: Tensor, rng: Tensor, gap: Tensor) -> Tensor:
    """output[103] (genome output_121) | gap EWMA | range-deflated mean returns
    (26w, 13w) and decayed sums of signed-sqrt gaps (13w/0.7, 26w/0.88)."""
    gap_ss = signed_sqrt(gap)
    return torch.stack([(ret[:, -26:] / (1 + rng[:, -26:].abs())).mean(1),
                        (ret[:, -13:] / (1 + rng[:, -13:].abs())).mean(1),
                        ewma_sum(gap_ss, 0.7, 13),
                        ewma_sum(gap_ss, 0.88, 26)], dim=1)


# --------------------------------- flow EWMA ------------------------------- #

def signed_sqrt_ewma_flow_retz(flow: Tensor, retz: Tensor) -> Tensor:
    """output[104] (genome output_122) | flow EWMA | decayed sums (13w/0.7) of
    signed-sqrt flow and signed-sqrt z-scored returns."""
    return torch.stack([ewma_sum(signed_sqrt(flow), 0.7, 13),
                        ewma_sum(signed_sqrt(retz), 0.7, 13)], dim=1)


# ---------------------------- liquidity / volume --------------------------- #

def abs_comovement_ret_dvol(ret: Tensor, dvol: Tensor) -> Tensor:
    """output[105] (genome output_123) | liquidity/volume | correlation of
    |returns| with |volume| (26w) in levels and in weekly changes."""
    a, b = ret[:, -26:], dvol[:, -26:]
    return torch.stack([corr(a.abs(), b.abs()),
                        corr((a[:, 1:] - a[:, :-1]).abs(), (b[:, 1:] - b[:, :-1]).abs())],
                       dim=1)


# ----------------------------------- other --------------------------------- #

def ret_down_serial_cov(ret: Tensor) -> Tensor:
    """output[106] (genome output_124) | other | negated signed-sqrt
    down-conditional serial covariance of returns, 26w and 13w."""
    return torch.stack([down_serial_cov(ret, 26), down_serial_cov(ret, 13)], dim=1)


# ----------------------------------- gap ----------------------------------- #

def abs_comovement_gap_shadow(gap: Tensor, shadow: Tensor) -> Tensor:
    """output[107] (genome output_125) | gap | correlation of |gap| with |shadow|
    (26w) in levels and weekly changes.  NB: this program's Pearson variant puts
    the eps OUTSIDE the std product — kept separate from @corr on purpose."""
    def corr_e(u: Tensor, v: Tensor) -> Tensor:
        return ((u - u.mean(1, keepdim=True)) * (v - v.mean(1, keepdim=True))).mean(1) \
            / (u.std(1) * v.std(1) + 1e-8)
    a, b = gap[:, -26:], shadow[:, -26:]
    return torch.stack([corr_e(a.abs(), b.abs()),
                        corr_e((a[:, 1:] - a[:, :-1]).abs(), (b[:, 1:] - b[:, :-1]).abs())],
                       dim=1)


# ------------------------------- gap path/dd ------------------------------- #

def gap_spectral_cdf(gap_pow: Tensor) -> Tensor:
    """output[108] (genome output_126) | gap path/dd | fraction of gap spectrum
    bins below 85% / 50% cumulative power."""
    return spectral_cdf_fracs(gap_pow)


def ret_spectral_cdf_signflips_gap_downcov(ret: Tensor, ret_pow: Tensor, gap: Tensor) -> Tensor:
    """output[109] (genome output_127) | gap path/dd | return-spectrum CDF
    fractions, return sign-flip rates (26w, 13w), and down-conditional serial
    gap covariances (26w, 13w)."""
    s26, s13 = torch.sign(ret[:, -26:]), torch.sign(ret[:, -13:])
    flips_and_dcov = torch.stack([(s26[:, 1:] != s26[:, :-1]).float().mean(1),
                                  (s13[:, 1:] != s13[:, :-1]).float().mean(1),
                                  down_serial_cov(gap, 26),
                                  down_serial_cov(gap, 13)], dim=1)
    return torch.cat([spectral_cdf_fracs(ret_pow), flips_and_dcov], dim=1)


# ---------------------------------- shadow --------------------------------- #

def shadow_down_serial_cov(shadow: Tensor) -> Tensor:
    """output[110] (genome output_128) | shadow | negated signed-sqrt
    down-conditional serial covariance of shadow, 26w and 13w."""
    return torch.stack([down_serial_cov(shadow, 26), down_serial_cov(shadow, 13)], dim=1)


# =========================================================================== #
# EXPOSURE-ERA PROGRAMS (output[111..150])                                    #
# The accept-order exposure overlay (phi columns 357..471).  NOTE: the first  #
# member, gap_sign_streaks (output[111]), reads only the gap channel — it is  #
# exposure-ERA (accepted after the ETF channels arrived), not exposure-FED;   #
# programs 112..150 read the sector/beta channels 10..49.                     #
# =========================================================================== #

def gap_sign_streaks(gap: Tensor) -> Tensor:
    """output[111] (genome output_129) | gap sign-streaks | longest-weighted
    positive and negative gap-sign streak scores over 26w (cumsum-of-signs
    masked by current sign)."""
    s26 = torch.sign(gap)[:, -26:]
    return torch.stack([(s26.cumsum(1) * (s26 > 0).float()).amax(1),
                        ((-s26).cumsum(1) * (s26 < 0).float()).amax(1)], dim=1)


# --------------------------------------------------------------------------- #
# exposure-FED programs (output[112..150]): beta/exposure channels 11..49     #
# (plus sector residual, channel 10).  Almost all instances of two templates: #
# level_trend_vol and ewma_pair.                                              #
# --------------------------------------------------------------------------- #

def secres_ewma_pair(secres: Tensor) -> Tensor:
    """output[112] (genome output_130) | exposure | EWMA pair of the sector
    residual (ch 10)."""
    return ewma_pair(secres)


def secres_trailing_sums(secres: Tensor) -> Tensor:
    """output[113] (genome output_131) | exposure | 26w and 13w sums of the
    sector residual."""
    return torch.stack([secres[:, -26:].sum(1), secres[:, -13:].sum(1)], dim=1)


def expo11_level_trend_vol(bank: Tensor) -> Tensor:
    """output[114] (genome output_132) | exposure ch 11 | level / 13w trend / 13w std."""
    return level_trend_vol(bank[:, :, 11], lag=13)


def expo12_level_trend_vol(bank: Tensor) -> Tensor:
    """output[115] (genome output_133) | exposure ch 12 | level / 13w trend / 13w std."""
    return level_trend_vol(bank[:, :, 12], lag=13)


def secres_downcov_spectral(secres: Tensor) -> Tensor:
    """output[116] (genome output_134) | exposure | down-conditional serial
    covariance of the sector residual (26w, 13w) and its spectrum CDF fractions."""
    dcov = torch.stack([down_serial_cov(secres, 26), down_serial_cov(secres, 13)], dim=1)
    return torch.cat([dcov, spectral_cdf_fracs(power_spectrum(secres))], dim=1)


def expo11_12_secres_products_13(bank: Tensor, secres: Tensor) -> Tensor:
    """output[117] (genome output_135) | exposure ch 11x12 | level product and
    level x 13w-sector-residual-sum interaction."""
    b11, b12 = bank[:, :, 11], bank[:, :, 12]
    return torch.stack([b11[:, -1] * b12[:, -1],
                        b11[:, -1] * secres[:, -13:].sum(1)], dim=1)


def expo11_12_secres_products_8(bank: Tensor, secres: Tensor) -> Tensor:
    """output[118] (genome output_136) | exposure ch 11x12 | level product and
    level x 8w-sector-residual-sum interaction."""
    b11, b12 = bank[:, :, 11], bank[:, :, 12]
    return torch.stack([b11[:, -1] * b12[:, -1],
                        b11[:, -1] * secres[:, -8:].sum(1)], dim=1)


def expo11_12_mad13(bank: Tensor) -> Tensor:
    """output[119] (genome output_137) | exposure ch 11,12 | 13w mean absolute
    deviation of each channel."""
    b11, b12 = bank[:, :, 11][:, -13:], bank[:, :, 12][:, -13:]
    return torch.stack([(b11 - b11.mean(1, keepdim=True)).abs().mean(1),
                        (b12 - b12.mean(1, keepdim=True)).abs().mean(1)], dim=1)


def secres_shadow_expo_products(bank: Tensor, secres: Tensor, shadow: Tensor) -> Tensor:
    """output[120] (genome output_138) | exposure | ch-12-level x sector-residual
    interactions, residual x shadow interaction, ch-11 EWMA."""
    b11, b12 = bank[:, :, 11], bank[:, :, 12]
    sr13 = secres[:, -13:].sum(1)
    return torch.stack([b12[:, -1] * sr13,
                        b12[:, -1] * ewma_sum(secres, 0.88, 26),
                        sr13 * shadow[:, -13:].mean(1),
                        ewma_sum(b11, 0.88, 26)], dim=1)


def secres_negative_level(secres: Tensor) -> Tensor:
    """output[121] (genome output_139) | exposure | negated sector-residual level
    and 2w sum."""
    return torch.stack([-secres[:, -1], -secres[:, -2:].sum(1)], dim=1)


def expo13_level_trend_vol(bank: Tensor) -> Tensor:
    """output[122] (genome output_140) | exposure ch 13 | level / 13w trend / 13w std."""
    return level_trend_vol(bank[:, :, 13], lag=13)


def expo15_level_trend_vol(bank: Tensor) -> Tensor:
    """output[123] (genome output_141) | exposure ch 15 | level / 13w trend / 13w std."""
    return level_trend_vol(bank[:, :, 15], lag=13)


def expo20_level_mean13(bank: Tensor) -> Tensor:
    """output[124] (genome output_143) | exposure ch 20 | level and 13w mean."""
    b20 = bank[:, :, 20]
    return torch.stack([b20[:, -1], b20[:, -13:].mean(1)], dim=1)


def expo22_level_trend_vol(bank: Tensor) -> Tensor:
    """output[125] (genome output_145) | exposure ch 22 | level / 13w trend / 13w std."""
    return level_trend_vol(bank[:, :, 22], lag=13)


def expo21_23_level_trend_vol(bank: Tensor) -> Tensor:
    """output[126] (genome output_146) | exposure ch 21, 23 | level / 13w trend /
    13w std of each channel."""
    return torch.cat([level_trend_vol(bank[:, :, 21], lag=13),
                      level_trend_vol(bank[:, :, 23], lag=13)], dim=1)


def expo21_22_23_ewma26(bank: Tensor) -> Tensor:
    """output[127] (genome output_147) | exposure ch 21-23 | 26w/0.88 EWMA of each."""
    return torch.stack([ewma_sum(bank[:, :, c], 0.88, 26) for c in (21, 22, 23)], dim=1)


def expo21_22_23_ewma13(bank: Tensor) -> Tensor:
    """output[128] (genome output_148) | exposure ch 21-23 | 13w/0.7 EWMA of each."""
    return torch.stack([ewma_sum(bank[:, :, c], 0.7, 13) for c in (21, 22, 23)], dim=1)


def expo22_20_downcov_vs_market(bank: Tensor, ret: Tensor) -> Tensor:
    """output[129] (genome output_149) | exposure ch 22, 27, 20 | in column
    order: ch-22 market-down-week serial covariance (negated signed-sqrt) and
    26w std; ch-27 level and 13w mean; the same down-cov and 26w std for ch 20."""
    b22, b27, b20 = bank[:, :, 22], bank[:, :, 27], bank[:, :, 20]
    return torch.stack([down_serial_cov_vs_market(b22, ret),
                        b22[:, -26:].std(1),
                        b27[:, -1],
                        b27[:, -13:].mean(1),
                        down_serial_cov_vs_market(b20, ret),
                        b20[:, -26:].std(1)], dim=1)


def expo27_ewma_pair(bank: Tensor) -> Tensor:
    """output[130] (genome output_150) | exposure ch 27 | EWMA pair."""
    return ewma_pair(bank[:, :, 27])


def expo30_ewma_pair(bank: Tensor) -> Tensor:
    """output[131] (genome output_151) | exposure ch 30 | EWMA pair."""
    return ewma_pair(bank[:, :, 30])


def expo33_level_trend_vol(bank: Tensor) -> Tensor:
    """output[132] (genome output_152) | exposure ch 33 | level / 13w trend / 13w std."""
    return level_trend_vol(bank[:, :, 33], lag=13)


def expo33_ewma_pair(bank: Tensor) -> Tensor:
    """output[133] (genome output_153) | exposure ch 33 | EWMA pair."""
    return ewma_pair(bank[:, :, 33])


def expo34_level_trend_vol_ewma(bank: Tensor) -> Tensor:
    """output[134] (genome output_155) | exposure ch 34 | level / 13w trend /
    13w std plus the EWMA pair."""
    b34 = bank[:, :, 34]
    return torch.cat([level_trend_vol(b34, lag=13), ewma_pair(b34)], dim=1)


def expo33_trend26_vol26(bank: Tensor) -> Tensor:
    """output[135] (genome output_156) | exposure ch 33 | 26w trend and 26w std."""
    b33 = bank[:, :, 33]
    return torch.stack([b33[:, -1] - b33[:, -26], b33[:, -26:].std(1)], dim=1)


def expo35_level_trend_vol(bank: Tensor) -> Tensor:
    """output[136] (genome output_157) | exposure ch 35 | level / 13w trend / 13w std."""
    return level_trend_vol(bank[:, :, 35], lag=13)


def expo36_level_trend_vol(bank: Tensor) -> Tensor:
    """output[137] (genome output_158) | exposure ch 36 | level / 13w trend / 13w std."""
    return level_trend_vol(bank[:, :, 36], lag=13)


def expo37_level_trend_vol(bank: Tensor) -> Tensor:
    """output[138] (genome output_159) | exposure ch 37 | level / 13w trend / 13w std."""
    return level_trend_vol(bank[:, :, 37], lag=13)


def expo39_level_trend_vol(bank: Tensor) -> Tensor:
    """output[139] (genome output_160) | exposure ch 39 | level / 13w trend / 13w std."""
    return level_trend_vol(bank[:, :, 39], lag=13)


def expo35_ewma_pair(bank: Tensor) -> Tensor:
    """output[140] (genome output_161) | exposure ch 35 | EWMA pair."""
    return ewma_pair(bank[:, :, 35])


def expo37_ewma_pair(bank: Tensor) -> Tensor:
    """output[141] (genome output_162) | exposure ch 37 | EWMA pair."""
    return ewma_pair(bank[:, :, 37])


def expo39_ewma_pair(bank: Tensor) -> Tensor:
    """output[142] (genome output_163) | exposure ch 39 | EWMA pair."""
    return ewma_pair(bank[:, :, 39])


def expo38_level_trend_vol_ewma(bank: Tensor) -> Tensor:
    """output[143] (genome output_164) | exposure ch 38 | level / 13w trend /
    13w std plus the EWMA pair."""
    b38 = bank[:, :, 38]
    return torch.cat([level_trend_vol(b38, lag=13), ewma_pair(b38)], dim=1)


def expo40_level_trend_vol(bank: Tensor) -> Tensor:
    """output[144] (genome output_165) | exposure ch 40 | level / 13w trend / 13w std."""
    return level_trend_vol(bank[:, :, 40], lag=13)


def expo41_level_trend_vol(bank: Tensor) -> Tensor:
    """output[145] (genome output_166) | exposure ch 41 | level / 13w trend / 13w std."""
    return level_trend_vol(bank[:, :, 41], lag=13)


def expo42_level_trend_vol(bank: Tensor) -> Tensor:
    """output[146] (genome output_167) | exposure ch 42 | level / 13w trend / 13w std."""
    return level_trend_vol(bank[:, :, 42], lag=13)


def expo43_ewma_pair(bank: Tensor) -> Tensor:
    """output[147] (genome output_168) | exposure ch 43 | EWMA pair."""
    return ewma_pair(bank[:, :, 43])


def expo45_level_trend_vol(bank: Tensor) -> Tensor:
    """output[148] (genome output_169) | exposure ch 45 | level / 13w trend / 13w std."""
    return level_trend_vol(bank[:, :, 45], lag=13)


def expo49_level_trend_vol(bank: Tensor) -> Tensor:
    """output[149] (genome output_170) | exposure ch 49 | level / 13w trend / 13w std."""
    return level_trend_vol(bank[:, :, 49], lag=13)


def expo46_ewma_pair(bank: Tensor) -> Tensor:
    """output[150] (genome output_171) | exposure ch 46 | EWMA pair."""
    return ewma_pair(bank[:, :, 46])


# =========================================================================== #
# PROGRAM REGISTRY — the single source of truth for output order.             #
# Position in this tuple == output-program index; n_cols == column width.     #
# =========================================================================== #

class ProgramSpec(NamedTuple):
    name: str
    fn: Callable[..., Tensor]
    n_cols: int
    genome_name: str      # the program's id inside the evolved genome ("output_N")
    family: str           # mechanism family label (as used in the paper's figures)
    is_core: bool = True  # accept-order mechanism core (programs 0..110)? set below


_P = ProgramSpec
PROGRAMS: Tuple[ProgramSpec, ...] = (
    _P("return_summary_stats",                 return_summary_stats,                 12, "output_0",   "distribution stats"),
    _P("stats_random_relu_projection",         stats_random_relu_projection,         12, "output_1",   "distribution stats"),
    _P("ret_autocorr_lag1_lag2",               ret_autocorr_lag1_lag2,                2, "output_2",   "autocorrelation"),
    _P("ret_spectral_centroid_entropy",        ret_spectral_centroid_entropy,         2, "output_3",   "spectral"),
    _P("ret_sign_flip_and_up_rate",            ret_sign_flip_and_up_rate,             2, "output_4",   "complexity/entropy"),
    _P("ret_time_gaussian_rbf_proj",           ret_time_gaussian_rbf_proj,           12, "output_5",   "random-features"),
    _P("ret_conv_rf_activation_rate",          ret_conv_rf_activation_rate,          32, "output_6",   "random-features"),
    _P("ret_envelope_stability",               ret_envelope_stability,                2, "output_7",   "spectral"),
    _P("ret_conv_rf_maxpool",                  ret_conv_rf_maxpool,                  32, "output_8",   "random-features"),
    _P("ret_updown_extreme_asymmetry",         ret_updown_extreme_asymmetry,          4, "output_9",   "up/down asymmetry"),
    _P("ret_spectral_band_logpower",           ret_spectral_band_logpower,            5, "output_10",  "spectral"),
    _P("ret_permutation_entropy_roughness",    ret_permutation_entropy_roughness,     3, "output_11",  "volatility/range"),
    _P("ret_curvature_stats",                  ret_curvature_stats,                   3, "output_12",  "up/down asymmetry"),
    _P("ret_conv_rf_argmax_position",          ret_conv_rf_argmax_position,           3, "output_13",  "random-features"),
    _P("ret_ar_ridge_fit",                     ret_ar_ridge_fit,                      4, "output_14",  "volatility/range"),
    _P("ret_acf_shape",                        ret_acf_shape,                         3, "output_15",  "drawdown/path"),
    _P("ret_kde_mode_stats",                   ret_kde_mode_stats,                    3, "output_16",  "concentration (HHI)"),
    _P("ret_momentum_and_ac1",                 ret_momentum_and_ac1,                  3, "output_18",  "momentum"),
    _P("ret_squared_dynamics",                 ret_squared_dynamics,                  3, "output_19",  "momentum"),
    _P("ret_trailing_mean_ladder",             ret_trailing_mean_ladder,              4, "output_20",  "momentum"),
    _P("range_level_trend",                    range_level_trend,                     2, "output_21",  "volatility/range"),
    _P("dvol_momentum",                        dvol_momentum,                         2, "output_22",  "liquidity/volume"),
    _P("ret_range_leverage",                   ret_range_leverage,                    2, "output_23",  "volatility/range"),
    _P("range_ac_level_vol",                   range_ac_level_vol,                    3, "output_24",  "volatility/range"),
    _P("flow_range_products",                  flow_range_products,                   2, "output_27",  "volatility/range"),
    _P("ret_variance_ratios",                  ret_variance_ratios,                   2, "output_28",  "variance-ratio"),
    _P("flow_macd_curvature",                  flow_macd_curvature,                   2, "output_29",  "order-flow"),
    _P("range_after_down_vs_up",               range_after_down_vs_up,                2, "output_30",  "volatility/range"),
    _P("ret_weighted_reversal",                ret_weighted_reversal,                 2, "output_31",  "reversal"),
    _P("peerc_reversal",                       peerc_reversal,                        2, "output_33",  "peer/idiosyncratic"),
    _P("peerc_tstat_13_26",                    peerc_tstat_13_26,                     2, "output_35",  "peer/idiosyncratic"),
    _P("ret_mid_horizon_means",                ret_mid_horizon_means,                 3, "output_37",  "momentum"),
    _P("range_acvolslope",                     range_acvolslope,                      3, "output_39",  "liquidity/volume"),
    _P("dvol_acvolslope",                      dvol_acvolslope,                       3, "output_40",  "liquidity/volume"),
    _P("gap_reversal_snap",                    gap_reversal_snap,                     3, "output_41",  "gap"),
    _P("shadow_level_reversal",                shadow_level_reversal,                 3, "output_42",  "shadow"),
    _P("ret_short_macd_curvature",             ret_short_macd_curvature,              2, "output_43",  "momentum"),
    _P("flow_dvol_corr",                       flow_dvol_corr,                        2, "output_44",  "order-flow"),
    _P("ret_drawdown_frac_maxdd",              ret_drawdown_frac_maxdd,               2, "output_45",  "drawdown/path"),
    _P("ret_drawdown_frac_end26",              ret_drawdown_frac_end26,               2, "output_46",  "drawdown/path"),
    _P("ret_drawdown_end_runup",               ret_drawdown_end_runup,                2, "output_47",  "drawdown/path"),
    _P("flowz_momrev3",                        flowz_momrev3,                         3, "output_48",  "flowz/flow"),
    _P("flowz_volac",                          flowz_volac,                           2, "output_49",  "flowz/flow"),
    _P("ret_path_argextrema_26",               ret_path_argextrema_26,                2, "output_50",  "drawdown/path"),
    _P("ret_upvol_8",                          ret_upvol_8,                           2, "output_52",  "up/down asymmetry"),
    _P("ret_upvol_26",                         ret_upvol_26,                          2, "output_53",  "up/down asymmetry"),
    _P("ret_spectral_peak",                    ret_spectral_peak,                     2, "output_54",  "spectral"),
    _P("leadlag_ret_dvol_corr",                leadlag_ret_dvol_corr,                 2, "output_55",  "lead-lag"),
    _P("leadlag_ret_flow_corr",                leadlag_ret_flow_corr,                 2, "output_56",  "lead-lag"),
    _P("ret_path_argextrema_52",               ret_path_argextrema_52,                2, "output_57",  "drawdown/path"),
    _P("shadow_momrev3_26",                    shadow_momrev3_26,                     3, "output_58",  "shadow"),
    _P("shadow_momrev3_52",                    shadow_momrev3_52,                     3, "output_59",  "shadow"),
    _P("shadow_volac",                         shadow_volac,                          2, "output_60",  "shadow"),
    _P("gap_gapmom_52",                        gap_gapmom_52,                         3, "output_62",  "gap"),
    _P("gap_gapmom_39",                        gap_gapmom_39,                         3, "output_63",  "gap"),
    _P("range_vol_regime_26",                  range_vol_regime_26,                   2, "output_64",  "volatility/range"),
    _P("range_vol_regime_39",                  range_vol_regime_39,                   2, "output_65",  "volatility/range"),
    _P("ret_rescaled_range",                   ret_rescaled_range,                    2, "output_66",  "drawdown/path"),
    _P("retz_range_corr",                      retz_range_corr,                       2, "output_68",  "volatility/range"),
    _P("range_regime_shift",                   range_regime_shift,                    2, "output_70",  "volatility/range"),
    _P("dvol_regime_shift",                    dvol_regime_shift,                     2, "output_71",  "liquidity/volume"),
    _P("flow_regime_shift",                    flow_regime_shift,                     2, "output_72",  "order-flow"),
    _P("ret_variance_ratio_diffs",             ret_variance_ratio_diffs,              3, "output_73",  "volatility/range"),
    _P("ret_updown_dd_balance_39",             ret_updown_dd_balance_39,              2, "output_74",  "drawdown/path"),
    _P("ret_skew_by_range_regime",             ret_skew_by_range_regime,              2, "output_75",  "skew/tail"),
    _P("flow_vwap_time_center",                flow_vwap_time_center,                 2, "output_77",  "order-flow"),
    _P("ret_ewma_momentum",                    ret_ewma_momentum,                     2, "output_79",  "EWMA momentum"),
    _P("peerc_ewma_momentum",                  peerc_ewma_momentum,                   2, "output_80",  "idio EWMA/path"),
    _P("ret_path_quantile_position",           ret_path_quantile_position,            2, "output_81",  "drawdown/path"),
    _P("dvol_concentration_hhi",               dvol_concentration_hhi,                2, "output_83",  "concentration (HHI)"),
    _P("lowfreq_share_ret_range",              lowfreq_share_ret_range,               2, "output_84",  "spectral"),
    _P("lowfreq_share_ret_dvol",               lowfreq_share_ret_dvol,                2, "output_85",  "spectral"),
    _P("peerc_drawdown_runup",                 peerc_drawdown_runup,                  2, "output_86",  "idio EWMA/path"),
    _P("ret_ewma_momentum_slow",               ret_ewma_momentum_slow,                2, "output_87",  "EWMA momentum"),
    _P("flow_ewma_momentum",                   flow_ewma_momentum,                    2, "output_89",  "flow EWMA"),
    _P("ret_ewma_vs_mean",                     ret_ewma_vs_mean,                      2, "output_91",  "EWMA momentum"),
    _P("ret_sine_conv_features",               ret_sine_conv_features,                2, "output_92",  "random-features"),
    _P("gap_ewma_momentum",                    gap_ewma_momentum,                     2, "output_93",  "gap EWMA"),
    _P("ret_ewma_momentum_fastslow",           ret_ewma_momentum_fastslow,            2, "output_94",  "EWMA momentum"),
    _P("peerc_ewma_momentum_fast",             peerc_ewma_momentum_fast,              2, "output_95",  "idio EWMA/path"),
    _P("peerc_lowfreq_share",                  peerc_lowfreq_share,                   2, "output_96",  "spectral"),
    _P("flow_concentration_hhi",               flow_concentration_hhi,                2, "output_97",  "concentration (HHI)"),
    _P("gap_ewma_momentum_fastslow",           gap_ewma_momentum_fastslow,            2, "output_98",  "gap EWMA"),
    _P("gap_lowfreq_share",                    gap_lowfreq_share,                     2, "output_99",  "spectral"),
    _P("shadow_ewma_momentum_fast",            shadow_ewma_momentum_fast,             2, "output_100", "shadow EWMA"),
    _P("flow_ewma_momentum_fastslow",          flow_ewma_momentum_fastslow,           2, "output_101", "flow EWMA"),
    _P("ret_autocorr_multilag",                ret_autocorr_multilag,                 3, "output_102", "autocorrelation"),
    _P("gap_drawdown_runup",                   gap_drawdown_runup,                    2, "output_103", "gap path/dd"),
    _P("ret_ewma_vol",                         ret_ewma_vol,                          2, "output_104", "EWMA momentum"),
    _P("gap_vol_trend_26",                     gap_vol_trend_26,                      2, "output_105", "gap"),
    _P("gap_vol_trend_39",                     gap_vol_trend_39,                      2, "output_106", "gap"),
    _P("leadlag_ret_gap_and_retz_ewma",        leadlag_ret_gap_and_retz_ewma,         4, "output_107", "gap EWMA"),
    _P("peerc_ewma_tstat",                     peerc_ewma_tstat,                      2, "output_109", "idio EWMA/path"),
    _P("peerc_gap_ewma_vol_tstat",             peerc_gap_ewma_vol_tstat,              4, "output_110", "gap EWMA"),
    _P("triple_serial_ret_gap",                triple_serial_ret_gap,                 2, "output_111", "gap"),
    _P("gap_absewma_volregime_asym",           gap_absewma_volregime_asym,            4, "output_112", "gap EWMA"),
    _P("quad_serial_ret_gap",                  quad_serial_ret_gap,                   2, "output_113", "gap"),
    _P("ret_gap_ac_decay_and_skip",            ret_gap_ac_decay_and_skip,             4, "output_114", "gap"),
    _P("ewma_decay_spread_ret_peerc",          ewma_decay_spread_ret_peerc,           2, "output_115", "idio EWMA/path"),
    _P("peerc_range_ewma_vol_ratio",           peerc_range_ewma_vol_ratio,            2, "output_116", "idio EWMA/path"),
    _P("trend_r2_and_triple_serials",          trend_r2_and_triple_serials,           4, "output_117", "idio EWMA/path"),
    _P("ret_signed_conditional_ac",            ret_signed_conditional_ac,             2, "output_118", "other"),
    _P("signed_sqrt_ewma_ret_peerc",           signed_sqrt_ewma_ret_peerc,            2, "output_119", "idio EWMA/path"),
    _P("range_deflated_ret_and_gap_ssqrt_ewma", range_deflated_ret_and_gap_ssqrt_ewma, 4, "output_121", "gap EWMA"),
    _P("signed_sqrt_ewma_flow_retz",           signed_sqrt_ewma_flow_retz,            2, "output_122", "flow EWMA"),
    _P("abs_comovement_ret_dvol",              abs_comovement_ret_dvol,               2, "output_123", "liquidity/volume"),
    _P("ret_down_serial_cov",                  ret_down_serial_cov,                   2, "output_124", "other"),
    _P("abs_comovement_gap_shadow",            abs_comovement_gap_shadow,             2, "output_125", "gap"),
    _P("gap_spectral_cdf",                     gap_spectral_cdf,                      2, "output_126", "gap path/dd"),
    _P("ret_spectral_cdf_signflips_gap_downcov", ret_spectral_cdf_signflips_gap_downcov, 6, "output_127", "gap path/dd"),
    _P("shadow_down_serial_cov",               shadow_down_serial_cov,                2, "output_128", "shadow"),
    _P("gap_sign_streaks",                     gap_sign_streaks,                      2, "output_129", "gap sign-streaks"),
    _P("secres_ewma_pair",                     secres_ewma_pair,                      2, "output_130", "exposure"),
    _P("secres_trailing_sums",                 secres_trailing_sums,                  2, "output_131", "exposure"),
    _P("expo11_level_trend_vol",               expo11_level_trend_vol,                3, "output_132", "exposure"),
    _P("expo12_level_trend_vol",               expo12_level_trend_vol,                3, "output_133", "exposure"),
    _P("secres_downcov_spectral",              secres_downcov_spectral,               4, "output_134", "exposure"),
    _P("expo11_12_secres_products_13",         expo11_12_secres_products_13,          2, "output_135", "exposure"),
    _P("expo11_12_secres_products_8",          expo11_12_secres_products_8,           2, "output_136", "exposure"),
    _P("expo11_12_mad13",                      expo11_12_mad13,                       2, "output_137", "exposure"),
    _P("secres_shadow_expo_products",          secres_shadow_expo_products,           4, "output_138", "exposure"),
    _P("secres_negative_level",                secres_negative_level,                 2, "output_139", "exposure"),
    _P("expo13_level_trend_vol",               expo13_level_trend_vol,                3, "output_140", "exposure"),
    _P("expo15_level_trend_vol",               expo15_level_trend_vol,                3, "output_141", "exposure"),
    _P("expo20_level_mean13",                  expo20_level_mean13,                   2, "output_143", "exposure"),
    _P("expo22_level_trend_vol",               expo22_level_trend_vol,                3, "output_145", "exposure"),
    _P("expo21_23_level_trend_vol",            expo21_23_level_trend_vol,             6, "output_146", "exposure"),
    _P("expo21_22_23_ewma26",                  expo21_22_23_ewma26,                   3, "output_147", "exposure"),
    _P("expo21_22_23_ewma13",                  expo21_22_23_ewma13,                   3, "output_148", "exposure"),
    _P("expo22_20_downcov_vs_market",          expo22_20_downcov_vs_market,           6, "output_149", "exposure"),
    _P("expo27_ewma_pair",                     expo27_ewma_pair,                      2, "output_150", "exposure"),
    _P("expo30_ewma_pair",                     expo30_ewma_pair,                      2, "output_151", "exposure"),
    _P("expo33_level_trend_vol",               expo33_level_trend_vol,                3, "output_152", "exposure"),
    _P("expo33_ewma_pair",                     expo33_ewma_pair,                      2, "output_153", "exposure"),
    _P("expo34_level_trend_vol_ewma",          expo34_level_trend_vol_ewma,           5, "output_155", "exposure"),
    _P("expo33_trend26_vol26",                 expo33_trend26_vol26,                  2, "output_156", "exposure"),
    _P("expo35_level_trend_vol",               expo35_level_trend_vol,                3, "output_157", "exposure"),
    _P("expo36_level_trend_vol",               expo36_level_trend_vol,                3, "output_158", "exposure"),
    _P("expo37_level_trend_vol",               expo37_level_trend_vol,                3, "output_159", "exposure"),
    _P("expo39_level_trend_vol",               expo39_level_trend_vol,                3, "output_160", "exposure"),
    _P("expo35_ewma_pair",                     expo35_ewma_pair,                      2, "output_161", "exposure"),
    _P("expo37_ewma_pair",                     expo37_ewma_pair,                      2, "output_162", "exposure"),
    _P("expo39_ewma_pair",                     expo39_ewma_pair,                      2, "output_163", "exposure"),
    _P("expo38_level_trend_vol_ewma",          expo38_level_trend_vol_ewma,           5, "output_164", "exposure"),
    _P("expo40_level_trend_vol",               expo40_level_trend_vol,                3, "output_165", "exposure"),
    _P("expo41_level_trend_vol",               expo41_level_trend_vol,                3, "output_166", "exposure"),
    _P("expo42_level_trend_vol",               expo42_level_trend_vol,                3, "output_167", "exposure"),
    _P("expo43_ewma_pair",                     expo43_ewma_pair,                      2, "output_168", "exposure"),
    _P("expo45_level_trend_vol",               expo45_level_trend_vol,                3, "output_169", "exposure"),
    _P("expo49_level_trend_vol",               expo49_level_trend_vol,                3, "output_170", "exposure"),
    _P("expo46_ewma_pair",                     expo46_ewma_pair,                      2, "output_171", "exposure"),
)
# stamp the accept-order core flag (programs 0..110 = the paper's mechanism core)
PROGRAMS = tuple(spec._replace(is_core=(i < N_CORE_PROGRAMS))
                 for i, spec in enumerate(PROGRAMS))

# ------------------------- forward()'s internal plumbing -------------------- #
# Program dependencies are declared by parameter name; _ARG_TO_NS maps the two
# aliases ("ret" -> "w", "bufs" -> "globals") onto namespace keys.

_PROGRAMS = [spec.fn for spec in PROGRAMS]
_PROGRAM_ARGS = [tuple(_ARG_TO_NS.get(p, p) for p in inspect.signature(spec.fn).parameters)
                 for spec in PROGRAMS]
_CALLABLES = {"ac1": ac1, "dm": dm, "wrev": wrev, "corr": corr,
              "acvolslope": acvolslope, "volac": volac, "momrev3": momrev3,
              "gapmom": gapmom, "rgvol": rgvol, "upvol": upvol, "cumargpos": cumargpos}
_GLOBAL_NAMES = ("trf_mu", "trf_sig", "srf_W", "srf_b", "srf_u", "crf_w")

assert len(PROGRAMS) == 151, len(PROGRAMS)
assert sum(spec.n_cols for spec in PROGRAMS) == 472, sum(s.n_cols for s in PROGRAMS)
assert sum(s.n_cols for s in PROGRAMS if s.is_core) == CORE_COLS
_VALID_NS = {"input", "globals", "stats", *_CHANNELS}
assert all(a in _VALID_NS for args in _PROGRAM_ARGS for a in args), \
    sorted({a for args in _PROGRAM_ARGS for a in args} - _VALID_NS)


class ChampionEncoder151(nn.Module):
    """Fixed (weight-free) world-model feature extractor. phi = ChampionEncoder151()(x)."""

    PHI_DIM = 472
    N_PROGRAMS = 151

    def __init__(self) -> None:
        super().__init__()
        # seeded random-feature buffers (the genome's '@globals'; NOT learned).
        # The divisors are frozen truncations of fan-in scalings: 3.4641 ~ sqrt(12)
        # (12 stats inputs) and 2.4495 ~ sqrt(6) (6 hidden units) — do not
        # "fix" them to the exact roots.
        self.register_buffer("trf_mu",
            (torch.rand(12, generator=torch.Generator().manual_seed(11))).float())
        self.register_buffer("trf_sig",
            (torch.exp(torch.rand(12, generator=torch.Generator().manual_seed(12)) * 2.59 - 3.51)).float())
        self.register_buffer("srf_W",
            (torch.randn(12, 6, 12, generator=torch.Generator().manual_seed(21)) / 3.4641).float())
        self.register_buffer("srf_b",
            (torch.randn(12, 6, generator=torch.Generator().manual_seed(22))).float())
        self.register_buffer("srf_u",
            (torch.randn(12, 6, generator=torch.Generator().manual_seed(23)) / 2.4495).float())
        self.register_buffer("crf_w",
            (torch.randn(16, 1, 9, generator=torch.Generator().manual_seed(31))).float())

    def forward(self, x: Tensor, standardize: bool = False) -> Tensor:
        """x: (B, 52, 50) channel bank -> phi: (B, 472) raw genome features.

        standardize=True applies the engine's final per-column standardization
        (mean0/std1 over the batch dim) — matches the engine's dumped phi when
        the batch is the full dataset. Leave False to standardize downstream."""
        if x.dim() != 3 or x.shape[1] != L or x.shape[2] != len(BANK_CHANNELS):
            raise ValueError(
                f"input is frozen at (B, {L}, {len(BANK_CHANNELS)}); got {tuple(x.shape)} "
                f"— build it with build_channels()/make_windows(); for core-only use, "
                f"build_channels pads channels 10..49 with zeros")
        # namespace: channel views + shared derived tensors (each computed once),
        # the stats node, the buffer dict, and the raw bank
        ns = {"input": {"x": x},
              "globals": {name: getattr(self, name) for name in _GLOBAL_NAMES}}
        ns.update(_CALLABLES)
        for name, chan in _CHANNELS.items():
            ns[name] = chan(x)
        ns["stats"] = stats(ns["w"])
        feats = []
        for fn, args in zip(_PROGRAMS, _PROGRAM_ARGS):
            out = fn(*[ns[a] for a in args])
            feats.append(out if out.dim() == 2 else out.unsqueeze(1))
        phi = torch.cat(feats, dim=1)
        if standardize:
            phi = (phi - phi.mean(0, keepdim=True)) / (phi.std(0, keepdim=True) + 1e-8)
        return phi

    @torch.no_grad()
    def encode_ohlcv(self, stock_ohlcv, etf_close=None, *, stride: int = 1,
                     batch_size: int = 16384, standardize: bool = False,
                     min_windows: int = 8, return_windows: bool = False,
                     device=None) -> Dict[str, object]:
        """End-to-end pipeline runner: raw weekly OHLCV -> phi for every
        stock-week window (52-week windows; the window length is frozen).

        Parameters
        ----------
        stock_ohlcv : pandas.DataFrame, long format with columns
            symbol/timestamp/open/high/low/close/volume (one row per stock-week).
        etf_close : optional pandas.DataFrame of weekly closes for the tickers in
            ETF_TICKERS (index = the same weekly dates).  None -> exposure
            channels 10..49 are all-zero (core-only phi; see module docstring).
        stride : window stride in weeks (the paper bank uses stride=1).
        batch_size : encoder forward batch size.
        standardize : apply the engine's final per-column standardization over
            the WHOLE returned bank (mean 0 / std 1 per phi column).  Leave
            False when a downstream harness z-scores per fold.
        min_windows : stocks with fewer windows than this are dropped
            (mirrors the paper pipeline's min_patches_per_stock=8).
        return_windows : also return the raw window tensor x (B, 52, 50).
        device : optional torch device ("cpu"/"cuda") for the forward pass;
            the module is moved there and phi is returned on CPU.

        Returns a dict:
          phi         (B, 472) float32 tensor, one row per stock-week window
          dataset_id  (B,)  long tensor — index into `symbols` per row
          week_idx    (B,)  long tensor — index into `dates` of each window's
                            LAST week (phi[i] uses data up to dates[week_idx[i]])
          symbols     list of kept stock tickers
          dates       (T-1,) DatetimeIndex of return weeks
          logret      (N, T-1) float64 raw per-stock log-returns (targets can be
                            built from this; NOT an encoder input)
          channel_names  the 50-tuple BANK_CHANNELS
          x           (B, 52, 50) float32 window tensor (only if return_windows)
        """
        built = build_channels(stock_ohlcv, etf_close=etf_close)
        x, dataset_id, week_idx, kept = make_windows(built["channels"], L=L, stride=stride,
                                                     min_windows=min_windows)
        if device is not None:
            self.to(device)
        phi = torch.cat([self.forward(x[i:i + batch_size].to(device) if device is not None
                                      else x[i:i + batch_size]).to("cpu")
                         for i in range(0, x.shape[0], batch_size)], dim=0)
        if standardize:
            phi = (phi - phi.mean(0, keepdim=True)) / (phi.std(0, keepdim=True) + 1e-8)
        out: Dict[str, object] = {
            "phi": phi,
            "dataset_id": dataset_id,
            "week_idx": week_idx,
            "symbols": [built["symbols"][i] for i in kept],
            "dates": built["dates"],
            "logret": built["logret"][kept],
            "channel_names": built["channel_names"],
        }
        if return_windows:
            out["x"] = x
        return out

    # backward-compat alias (early adopters of this file used from_ohlcv)
    from_ohlcv = encode_ohlcv


# =========================================================================== #
# OHLCV -> CHANNEL-BANK FRONT-END                                             #
# --------------------------------------------------------------------------- #
# Everything below builds the 50-channel input bank from raw weekly OHLCV     #
# panels.  It is a faithful numpy port of the batch pipeline used for the     #
# paper's experiments and reproduces that pipeline's channel bank             #
# bit-for-bit (verified on all 220,428 discovery-market rows).  The peerc     #
# channel uses the STRICT past-only construction (expanding demean, expanding #
# winsor bounds, trailing-window SVD) — every quantity at week t uses         #
# information from weeks <= t only.  Do not "simplify the math": op order,    #
# eps placement and dtype paths are part of the frozen numerics.             #
# =========================================================================== #

# ---- the 50 bank channels, in the exact input order of forward(x) ---------- #
BANK_CHANNELS: Tuple[str, ...] = (
    "ret", "dvol", "range", "flow", "peer", "peerc", "retz", "flowz", "gap", "shadow",
    "secres", "bspy", "bvix", "btlt", "bief", "bhyg", "buso", "bcper", "buup", "bgld",
    "secmom", "beem", "bewj", "bfxi", "bterm", "bvvix", "gsecres", "gsecmom", "bmove",
    "bbreadth", "bfez", "btip", "bjpyfx", "bkrexlf", "bhyglqd", "bxlyxlp", "biwfiwd",
    "biwmspy", "bcpergld", "bxleuso", "bmtum", "busmv", "bqual", "bsmhxlk", "btipief",
    "brspspy", "bxbixlv", "biytspy", "bgdxgld", "beemefa",
)
assert len(BANK_CHANNELS) == 50

# ---- ETF / instrument universe (embedded; from the paper's fetch script) --- #
SECTOR_ETFS = ("XLK", "XLE", "XLF", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC")
EXTRA_ETFS = ("TLT", "IEF", "HYG", "USO", "CPER", "UUP", "GLD", "EEM", "EWJ", "FXI",
              "FEZ", "TIP", "KRE", "LQD")
GLOBAL_SECTOR_ETFS = ("IXN", "IXC", "IXG", "IXJ", "IXP", "EXI", "KXI", "JXI", "MXI", "RXI")
STYLE_ETFS = ("IWF", "IWD", "IWM", "MTUM", "USMV", "QUAL", "SMH", "RSP", "XBI", "IYT",
              "GDX", "EFA")
# ratio-spread pseudo-instruments: name -> (numerator ticker, denominator ticker);
# a None denominator means the numerator series is used directly.
RATIO_INSTRUMENTS: Tuple[Tuple[str, str, object], ...] = (
    ("krexlf", "KRE", "XLF"), ("hyglqd", "HYG", "LQD"), ("jpyfx", "JPY=X", None),
    ("xlyxlp", "XLY", "XLP"), ("iwfiwd", "IWF", "IWD"), ("iwmspy", "IWM", "SPY"),
    ("cpergld", "CPER", "GLD"), ("xleuso", "XLE", "USO"), ("mtum", "MTUM", "SPY"),
    ("usmv", "USMV", "SPY"), ("qual", "QUAL", "SPY"), ("smhxlk", "SMH", "XLK"),
    ("tipief", "TIP", "IEF"), ("rspspy", "RSP", "SPY"), ("xbixlv", "XBI", "XLV"),
    ("iytspy", "IYT", "SPY"), ("gdxgld", "GDX", "GLD"), ("eemefa", "EEM", "EFA"),
)
# the beta-instrument matrix column order ("b"+name -> a bank channel)
INSTRUMENT_NAMES: Tuple[str, ...] = tuple(t.lower() for t in EXTRA_ETFS) \
    + tuple(name for name, _, _ in RATIO_INSTRUMENTS)
ETF_TICKERS: Tuple[str, ...] = ("SPY", "^VIX", "^VIX3M", "^VVIX", "^MOVE", "JPY=X") \
    + SECTOR_ETFS + EXTRA_ETFS + GLOBAL_SECTOR_ETFS + STYLE_ETFS

_BETA_WINDOW = 52          # trailing window (weeks) for betas / sector selection
_PEER_K = 8                # number of statistical factors removed by peer/peerc


def _pivot_stock_panel(stock_ohlcv):
    """Long-format weekly OHLCV DataFrame -> (dates, symbols, ohlcv (N,5,T)).

    Symbol cleanup (upper-case, '.'->'-') and the full-history universe
    restriction (only symbols with real OHLC for the entire span are kept, so
    every week has an identical cross-section) mirror the paper pipeline.
    """
    import pandas as pd
    df = stock_ohlcv.copy()
    required = {"symbol", "timestamp", "open", "high", "low", "close", "volume"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"stock_ohlcv must contain columns {sorted(required)}")
    for f in ("open", "high", "low", "close", "volume"):
        if not pd.api.types.is_numeric_dtype(df[f]):
            raise ValueError(f"stock_ohlcv column {f!r} must be numeric, got dtype {df[f].dtype}")
    df["symbol"] = df["symbol"].astype(str).str.upper().str.replace(".", "-", regex=False)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=False).dt.tz_localize(None)
    dup = df.duplicated(["symbol", "timestamp"])
    if dup.any():
        ex = df.loc[dup.idxmax(), ["symbol", "timestamp"]]
        raise ValueError(f"stock_ohlcv has {int(dup.sum())} duplicate (symbol, timestamp) rows, "
                         f"e.g. ({ex['symbol']!r}, {ex['timestamp']}); one row per stock-week")
    df = df.sort_values(["symbol", "timestamp"])
    symbols = sorted(df["symbol"].unique().tolist())
    raw = {f: df.pivot(index="timestamp", columns="symbol", values=f).reindex(columns=symbols)
           for f in ("open", "high", "low", "close", "volume")}
    gap_days = pd.Series(raw["close"].index).diff().dt.days.median()
    if not (6 <= gap_days <= 8):
        warnings.warn(f"stock_ohlcv does not look weekly (median timestamp gap "
                      f"{gap_days:g} days); the encoder is calibrated on weekly bars")
    has_real = (raw["open"].notna() & raw["high"].notna()
                & raw["low"].notna() & raw["close"].notna()).to_numpy(dtype=bool).T  # (N,T)
    keep = np.where(has_real.all(axis=1))[0]
    symbols_kept = [symbols[i] for i in keep]
    if len(keep) == 0:
        raise ValueError(
            "full-history restriction kept 0 symbols: every symbol is missing OHLC for "
            "at least one week of the span. The encoder needs a gapless weekly panel — "
            "restrict the date range or the universe so each symbol covers the full span")
    if len(keep) < len(symbols):
        warnings.warn(f"full-history restriction kept {len(keep)}/{len(symbols)} symbols "
                      f"(symbols missing any week of the span are dropped)")
    if len(keep) < 20:
        warnings.warn(f"only {len(keep)} symbols kept — the per-week cross-sectional "
                      f"Gaussian rank is noisy below ~20 names")
    ohlcv = np.stack([raw[f].to_numpy(dtype=np.float64).T[keep]
                      for f in ("open", "high", "low", "close", "volume")], axis=1)
    ohlcv = np.where(np.isfinite(ohlcv), ohlcv, 0.0)
    return pd.to_datetime(raw["close"].index), symbols_kept, ohlcv


def _log_returns(close: np.ndarray) -> np.ndarray:
    """(N, T) close -> (N, T-1) log returns.  Guards non-positive/non-finite prices."""
    c = np.where(np.isfinite(close) & (close > 0), close, np.nan)
    lr = np.log(c[:, 1:]) - np.log(c[:, :-1])
    return np.where(np.isfinite(lr), lr, 0.0)


def _cs_gaussian_rank(panel: np.ndarray) -> np.ndarray:
    """Cross-sectional Gaussianized rank: per WEEK (column), rank stocks and map
    to ~N(0,1).  Market-neutral by construction and causal — uses only the
    contemporaneous cross-section.  (N,T) -> (N,T)."""
    N = panel.shape[0]
    order = np.argsort(np.argsort(panel, axis=0), axis=0)   # 0..N-1 rank per column
    q = (order + 0.5) / N                                    # uniform in (0,1)
    return np.sqrt(2.0) * torch.erfinv(
        torch.from_numpy((2.0 * q - 1.0).astype(np.float64))).numpy()


def _peer_factor_resid(ret: np.ndarray, k: int = _PEER_K) -> np.ndarray:
    """'peer' channel: full-sample multi-factor PCA residual (demean, winsorize
    at the 0.5/99.5 percentiles, remove the top-k SVD factors).  NOTE: this is
    the channel the encoder does NOT read (channel 4, kept for bank layout)."""
    pc = ret - ret.mean(axis=1, keepdims=True)
    lo, hi = np.percentile(pc, [0.5, 99.5])
    pc = np.clip(pc, lo, hi)
    with np.errstate(all="ignore"):          # BLAS matmul may flag spurious FP warnings
        u, s, vt = np.linalg.svd(pc, full_matrices=False)
        return pc - u[:, :k] @ np.diag(s[:k]) @ vt[:k]


def _causal_factor_resid_strict(panel: np.ndarray, k: int = _PEER_K,
                                W: int = _BETA_WINDOW) -> np.ndarray:
    """'peerc' channel: STRICTLY past-only idiosyncratic return.  Every quantity
    at week t uses information from weeks <= t only: expanding per-stock demean,
    expanding winsor bounds (recomputed at t, applied to the trailing window),
    trailing-window-SVD factor loadings (weeks [t-W, t), excluding t)."""
    T_ = panel.shape[1]
    pc = panel - np.cumsum(panel, axis=1) / np.arange(1, T_ + 1)   # expanding demean
    out = pc.copy()
    with np.errstate(all="ignore"):          # BLAS matmul may flag spurious FP warnings
        for t in range(T_):
            lo, hi = np.percentile(pc[:, :t + 1], [0.5, 99.5])     # expanding winsor bounds
            col = np.clip(pc[:, t], lo, hi)
            s0 = max(0, t - W)
            if t - s0 < k + 2:
                out[:, t] = col
                continue
            B = np.linalg.svd(np.clip(pc[:, s0:t], lo, hi), full_matrices=False)[0][:, :k]
            out[:, t] = col - B @ (B.T @ col)
    return out


def _roll_beta(r: np.ndarray, m: np.ndarray, W: int = _BETA_WINDOW) -> np.ndarray:
    """Past-only rolling beta of each stock (rows of r) on instrument series m:
    OLS slope over the trailing window [t-W, t) — week t itself excluded."""
    out = np.zeros_like(r)
    for t in range(W, r.shape[1]):
        mw = m[t - W:t] - m[t - W:t].mean()
        v = (mw ** 2).sum() + 1e-12
        rw = r[:, t - W:t] - r[:, t - W:t].mean(1, keepdims=True)
        out[:, t] = (rw * mw).sum(1) / v
    return out


def _sec_resid(r: np.ndarray, secr: np.ndarray, W: int = _BETA_WINDOW) -> np.ndarray:
    """Sector residual: per stock per week, pick the trailing-W-week
    best-correlated sector series and remove that sector's contemporaneous move
    (beta * sector return).  Past-only selection and beta; NO sector labels."""
    S = secr.shape[0]
    out = np.zeros_like(r)
    for t in range(W, r.shape[1]):
        rw = r[:, t - W:t] - r[:, t - W:t].mean(1, keepdims=True)
        cors = np.full((r.shape[0], S), -9.0)
        betas = np.zeros((r.shape[0], S))
        for s in range(S):
            mw = secr[s, t - W:t]
            if np.abs(mw).sum() < 1e-9:
                continue
            mwc = mw - mw.mean()
            v = (mwc ** 2).sum() + 1e-12
            b = (rw * mwc).sum(1) / v
            cors[:, s] = b * np.sqrt(v) / (np.sqrt((rw ** 2).sum(1)) + 1e-12)
            betas[:, s] = b
        sbest = cors.argmax(1)
        out[:, t] = r[:, t] - betas[np.arange(r.shape[0]), sbest] * secr[sbest, t]
    return out


def _sec_own_mom(r: np.ndarray, secr: np.ndarray, W: int = _BETA_WINDOW) -> np.ndarray:
    """Sector momentum: the trailing-W-week best-correlated sector's OWN 13-week
    momentum (same past-only selection as _sec_resid)."""
    S = secr.shape[0]
    out = np.zeros_like(r)
    for t in range(W, r.shape[1]):
        rw = r[:, t - W:t] - r[:, t - W:t].mean(1, keepdims=True)
        cors = np.full((r.shape[0], S), -9.0)
        for s in range(S):
            mw = secr[s, t - W:t]
            if np.abs(mw).sum() < 1e-9:
                continue
            mwc = mw - mw.mean()
            v = (mwc ** 2).sum() + 1e-12
            cors[:, s] = (rw * mwc).sum(1) / v * np.sqrt(v) / (np.sqrt((rw ** 2).sum(1)) + 1e-12)
        sbest = cors.argmax(1)
        out[:, t] = secr[:, t - 13:t].sum(1)[sbest]
    return out


def _logdiff_T(mat: np.ndarray) -> np.ndarray:
    """(T, S) close matrix -> (S, T-1) log-return matrix, NaN -> 0 (e.g. a
    series that starts mid-sample contributes zeros before inception)."""
    r = np.diff(np.log(np.clip(mat.astype(float), 1e-8, None)), axis=0).T
    return np.where(np.isfinite(r), r, 0.0)


def _instrument_series(etf_close, dates):
    """ETF weekly-close DataFrame -> the instrument dict used by build_channels.

    etf_close: DataFrame indexed by weekly dates, one column per ticker in
    ETF_TICKERS (missing tickers -> all-NaN series -> the dependent channels
    come out zero, with a warning).  Reindexed to the stock panel's weekly dates."""
    import pandas as pd
    e = etf_close.copy()
    e.index = pd.to_datetime(e.index)
    present = [t for t in ETF_TICKERS if t in e.columns]
    if not present:
        raise ValueError(
            "etf_close shares no tickers with ETF_TICKERS — check the column names "
            "(e.g. 'SPY', '^VIX'); pass etf_close=None for core-only features")
    missing = [t for t in ETF_TICKERS if t not in e.columns]
    if missing:
        warnings.warn(f"etf_close is missing {len(missing)} of {len(ETF_TICKERS)} tickers "
                      f"({', '.join(missing[:8])}{', ...' if len(missing) > 8 else ''}); "
                      f"the dependent exposure channels are emitted as zeros")
    e = e.reindex(pd.DatetimeIndex(dates))

    def col(t):
        if t in e.columns:
            return e[t].to_numpy(dtype=np.float64)
        return np.full(len(e), np.nan)

    extra_cols = [col(t) for t in EXTRA_ETFS]
    for _, num, den in RATIO_INSTRUMENTS:
        extra_cols.append(col(num) if den is None else col(num) / col(den))
    return {
        "spy": col("SPY"), "vix": col("^VIX"), "vix3m": col("^VIX3M"),
        "vvix": col("^VVIX"), "move": col("^MOVE"),
        "sectors": np.column_stack([col(t) for t in SECTOR_ETFS]),
        "gsec": np.column_stack([col(t) for t in GLOBAL_SECTOR_ETFS]),
        "extra": np.column_stack(extra_cols),
    }


class ChannelBank(TypedDict):
    """Return type of build_channels."""
    channels: np.ndarray        # (N, T-1, C) float32 channel bank
    symbols: List[str]          # N kept stock tickers
    dates: object               # (T-1,) DatetimeIndex of return weeks
    channel_names: Tuple[str, ...]
    logret: np.ndarray          # (N, T-1) float64 raw log-returns


class Windows(NamedTuple):
    """Return type of make_windows."""
    x: Tensor                   # (B, L, C) float32 sliding windows
    dataset_id: Tensor          # (B,) long — stock index after dropping
    week_idx: Tensor            # (B,) long — bank week index of each window's last week
    kept: List[int]             # original stock indices kept


def build_channels(stock_ohlcv, etf_close=None, channels: Tuple[str, ...] = BANK_CHANNELS,
                   transform: str = "csrank") -> ChannelBank:
    """Build the 50-channel bank from raw weekly OHLCV.

    Parameters
    ----------
    stock_ohlcv : pandas.DataFrame, long format, columns
        symbol/timestamp/open/high/low/close/volume, one row per stock-week.
    etf_close : optional pandas.DataFrame of weekly closes, index = weekly
        dates, one column per ticker in ETF_TICKERS.  None -> channels 10..49
        are emitted as all-zero (see module docstring for the consequences).
    channels : the channel list (default: the paper's 50-channel bank).
    transform : 'csrank' (default; per-week cross-sectional Gaussianized rank,
        applied to every channel) or 'none' (raw channel values).

    Returns a dict:
      channels       (N, T-1, C) float32 — the channel bank, weeks 1..T-1
      symbols        list of N kept stock tickers (full-history universe)
      dates          (T-1,) DatetimeIndex of the return weeks
      channel_names  the channel tuple
      logret         (N, T-1) float64 raw log-returns (pre-transform; for
                     building forward-return targets — NOT an encoder input)
    """
    index, symbols, ohlcv = _pivot_stock_panel(stock_ohlcv)
    opn, high, low, close, vol = (ohlcv[:, 0], ohlcv[:, 1], ohlcv[:, 2],
                                  ohlcv[:, 3], ohlcv[:, 4])
    _clv = ((close - low) - (high - close)) / (high - low + 1e-8)  # close-location value
    _ret = _log_returns(close)                                     # (N, T-1)
    _flow = (_clv * np.log1p(vol))[:, 1:]                          # signed order-flow

    raw: Dict[str, np.ndarray] = {
        "ret": _ret,
        "dvol": np.log(np.clip(close * vol, 1.0, None))[:, 1:],
        "range": np.where(close > 0, (high - low) / (close + 1e-8), 0.0)[:, 1:],
        "flow": _flow,
        "peer": _peer_factor_resid(_ret),
        "peerc": _causal_factor_resid_strict(_ret),
        "retz": _ret,
        "flowz": _flow,
        "gap": ((opn[:, 1:] - close[:, :-1]) / (close[:, :-1] + 1e-8)),
        "shadow": (((high - np.maximum(opn, close)) - (np.minimum(opn, close) - low))
                   / (high - low + 1e-8))[:, 1:],
    }
    if etf_close is not None:
        ins = _instrument_series(etf_close, index)
        _spyr = np.diff(np.log(np.clip(ins["spy"], 1e-8, None)))
        _secr = _logdiff_T(ins["sectors"])
        _gsecr = _logdiff_T(ins["gsec"])
        _exr = _logdiff_T(ins["extra"])
        raw["secres"] = _sec_resid(_ret, _secr)
        raw["secmom"] = _sec_own_mom(_ret, _secr)
        raw["gsecres"] = _sec_resid(_ret, _gsecr)
        raw["gsecmom"] = _sec_own_mom(_ret, _gsecr)
        raw["bspy"] = _roll_beta(_ret, _spyr)
        raw["bvix"] = _roll_beta(_ret, np.diff(ins["vix"]))
        for i, nm in enumerate(INSTRUMENT_NAMES):
            if "b" + nm in channels:
                raw["b" + nm] = _roll_beta(_ret, _exr[i])
        _term = np.diff(ins["vix3m"] - ins["vix"])
        raw["bterm"] = _roll_beta(_ret, np.where(np.isfinite(_term), _term, 0.0))
        _dvv = np.diff(ins["vvix"])
        raw["bvvix"] = _roll_beta(_ret, np.where(np.isfinite(_dvv), _dvv, 0.0))
        _dmove = np.diff(ins["move"])
        raw["bmove"] = _roll_beta(_ret, np.where(np.isfinite(_dmove), _dmove, 0.0))
        _breadth = (_ret > 0).mean(0)                    # panel advance-decline
        _dbr = np.zeros_like(_breadth)
        _dbr[1:] = np.diff(_breadth)
        raw["bbreadth"] = _roll_beta(_ret, _dbr)

    panels = []
    for cn in channels:
        if cn not in raw:                                # ETF panel omitted
            panels.append(np.zeros_like(_ret, dtype=np.float32))
            continue
        p = np.where(np.isfinite(raw[cn]), raw[cn], 0.0)
        if p.max() == p.min():
            # dead channel (all-NaN source or constant, e.g. a missing ETF ticker):
            # emit zeros WITHOUT ranking — cross-sectionally ranking an all-tied
            # column would turn it into a deterministic stock-index pattern.
            warnings.warn(f"channel {cn!r} is constant over the whole panel; emitted as zeros")
            panels.append(np.zeros_like(_ret, dtype=np.float32))
            continue
        if transform == "csrank":                        # market-neutral Gaussianized rank
            p = _cs_gaussian_rank(p).astype(np.float32)
        panels.append(p.astype(np.float32))
    return {
        "channels": np.stack(panels, axis=-1),           # (N, T-1, C) float32
        "symbols": symbols,
        "dates": index[1:],
        "channel_names": tuple(channels),
        "logret": _ret,
    }


def make_windows(chan: np.ndarray, L: int = L, stride: int = 1,
                 min_windows: int = 8) -> Windows:
    """(N, T-1, C) channel bank -> Windows(x, dataset_id, week_idx, kept).

    x           (B, L, C) float32 tensor of sliding windows (tail always included)
    dataset_id  (B,) long — index into `kept` (== stock index after dropping)
    week_idx    (B,) long — index (into the bank's week axis) of each window's last week
    kept        list of original stock indices that produced >= min_windows windows
    """
    N, Tm1, C = chan.shape
    starts = list(range(0, max(Tm1 - L + 1, 0), max(1, stride)))
    if starts and starts[-1] != Tm1 - L:
        starts.append(Tm1 - L)
    xs, ds, wk, kept = [], [], [], []
    for i in range(N):
        if len(starts) < min_windows:
            continue
        xs.append(np.stack([chan[i, s:s + L] for s in starts], axis=0))
        ds.append(np.full(len(starts), len(kept), dtype=np.int64))
        wk.append(np.asarray([s + L - 1 for s in starts], dtype=np.int64))
        kept.append(i)
    if not xs:
        raise ValueError(
            f"no stock produced >= {min_windows} windows of length {L} "
            f"(need at least {L + min_windows - 1} return weeks per stock)")
    return Windows(torch.from_numpy(np.concatenate(xs, axis=0)).float(),
                   torch.from_numpy(np.concatenate(ds)),
                   torch.from_numpy(np.concatenate(wk)),
                   kept)


# =========================================================================== #
# synthetic demo & CLI — the zero-data entry points                           #
# =========================================================================== #

def synthetic_ohlcv_panel(n_stocks: int = 30, n_weeks: int = 160, seed: int = 0):
    """Seeded geometric-Brownian weekly OHLCV panel (generated in-file — no data
    needed).  Used by the __main__ demo and experiments.py --synthetic; a pure
    random walk, so any honest harness should find ~zero predictability in it."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2000-01-07", periods=n_weeks, freq="W-FRI")
    frames = []
    for i in range(n_stocks):
        close = 50.0 * np.exp(np.cumsum(rng.normal(0.001, 0.03, n_weeks)))
        opn = np.empty(n_weeks)
        opn[0] = close[0]
        opn[1:] = close[:-1] * (1.0 + rng.normal(0.0, 0.005, n_weeks - 1))
        high = np.maximum(opn, close) * (1.0 + np.abs(rng.normal(0.0, 0.01, n_weeks)))
        low = np.minimum(opn, close) * (1.0 - np.abs(rng.normal(0.0, 0.01, n_weeks)))
        volume = np.exp(rng.normal(13.0, 0.5, n_weeks))
        frames.append(pd.DataFrame({"symbol": f"SYN{i:03d}", "timestamp": dates,
                                    "open": opn, "high": high, "low": low,
                                    "close": close, "volume": volume}))
    return pd.concat(frames, ignore_index=True)


def selftest(verbose: bool = True) -> bool:
    """Seeded checksum of forward(): catches numeric drift (BLAS/version changes)
    without any data.  Returns True on pass."""
    enc = ChampionEncoder151().eval()
    with torch.no_grad():
        x = torch.randn(4, L, len(BANK_CHANNELS),
                        generator=torch.Generator().manual_seed(7))
        phi = enc(x)
    finite = torch.isfinite(phi)
    got = (float(phi[0, 0]), float(phi[1, 17]), float(phi[2, 200]),
           float(phi[finite].sum()))
    want = _SELFTEST_CHECKSUMS
    ok = (bool(finite.all() == want[0]) and phi.shape == (4, 472)
          and all(abs(g - w) <= 1e-3 + 1e-4 * abs(w) for g, w in zip(got, want[1])))
    if verbose:
        print(f"selftest: shape {tuple(phi.shape)}  all-finite {bool(finite.all())}")
        for g, w in zip(got, want[1]):
            print(f"  got {g:+.6f}   expected {w:+.6f}")
        print("selftest PASS" if ok else "selftest FAIL (numeric drift?)")
    return ok


# reference checksums for selftest(): CPU float32, torch >= 2.0
_SELFTEST_CHECKSUMS = (True, (-0.116000, 1.582929, 1.000000, 1516.689697))


def _one_line_reading(spec: ProgramSpec) -> str:
    """Third '|'-field of the program docstring (the plain-English reading)."""
    parts = (spec.fn.__doc__ or "").split("|", 2)
    return " ".join(parts[2].split()) if len(parts) == 3 else ""


def _cli(argv=None) -> int:
    import argparse
    import time
    ap = argparse.ArgumentParser(
        description="Zero-data tour of the 151-program champion encoder "
                    "(seeded synthetic panel generated in-file; nothing is downloaded).")
    ap.add_argument("--list-programs", action="store_true",
                    help="print the catalog of all 151 discovered programs")
    ap.add_argument("--family", default=None,
                    help="with --list-programs: only this mechanism family")
    ap.add_argument("--show", metavar="NAME",
                    help="print the verbatim source of one program, e.g. "
                         "--show ret_weighted_reversal")
    ap.add_argument("--selftest", action="store_true",
                    help="seeded numeric checksum of forward()")
    args = ap.parse_args(argv)

    if args.show:
        matches = [s for s in PROGRAMS if s.name == args.show]
        if not matches:
            near = [s.name for s in PROGRAMS if args.show.lower() in s.name.lower()]
            print(f"no program named {args.show!r}."
                  + (f"  close matches: {', '.join(near[:6])}" if near else ""))
            return 1
        print(inspect.getsource(matches[0].fn))
        return 0

    if args.list_programs:
        specs = [(i, s) for i, s in enumerate(PROGRAMS)
                 if args.family is None or s.family == args.family]
        print(f"{'idx':>4} {'name':<40} {'cols':>4} {'core':>5}  {'family':<20} reading")
        for i, s in specs:
            print(f"{i:>4} {s.name:<40} {s.n_cols:>4} "
                  f"{'core' if s.is_core else 'expo':>5}  {s.family:<20} "
                  f"{_one_line_reading(s)[:70]}")
        fams = sorted({s.family for s in PROGRAMS})
        print(f"\n{len(PROGRAMS)} programs, {sum(s.n_cols for s in PROGRAMS)} columns "
              f"({CORE_COLS} core + {472 - CORE_COLS} exposure-era), "
              f"{len(fams)} families; 0 learned parameters")
        if args.family is None:
            print("families:", ", ".join(fams))
        return 0

    if args.selftest:
        return 0 if selftest() else 1

    # default: synthetic end-to-end demo (OHLCV -> channels -> windows -> phi)
    t0 = time.time()
    enc = ChampionEncoder151().eval()
    n_buf = sum(b.numel() for b in enc.buffers())
    n_par = sum(p.numel() for p in enc.parameters())
    print(f"ChampionEncoder151: {ChampionEncoder151.N_PROGRAMS} programs -> phi dim "
          f"{ChampionEncoder151.PHI_DIM}, {n_buf} fixed buffer values, {n_par} learned params")
    panel = synthetic_ohlcv_panel()
    n_stocks, n_weeks = panel["symbol"].nunique(), panel["timestamp"].nunique()
    print(f"synthetic panel: {n_stocks} stocks x {n_weeks} weeks "
          f"(seeded, generated in-file — no data needed)")
    built = build_channels(panel)
    win = make_windows(built["channels"])
    with torch.no_grad():
        phi = enc(win.x)
    print(f"channels: {built['channels'].shape}   windows: {tuple(win.x.shape)}   "
          f"phi: {tuple(phi.shape)}   all finite: {bool(torch.isfinite(phi).all())}")
    print(f"[{time.time() - t0:.1f}s]  This exercised the FULL pipeline: "
          f"OHLCV -> 50-channel bank -> 151 programs -> phi.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
