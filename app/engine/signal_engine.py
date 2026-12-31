"""Upgraded anti-loss regime detector, multi-strategy signal engine, and DB persistence.

Fixes V1 losses via:
- Closed candles ONLY (zero repainting)
- Strict zero-lookahead Donchian & volume averages
- Hard CHOPPY_RANGE and HIGH_VOL_SPIKE blocks
- Strict higher-timeframe (4h + 1h) trend alignment
- Fee- and slippage-aware net Risk/Reward and stop-distance sanity bounds
- Hard Account B isolation (STRONG signals only)
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from app.engine.intel import evaluate_intel_adjustment
from app.engine.indicators import (
    adx,
    atr,
    bollinger_bands,
    candle_metrics,
    donchian_prior,
    drop_unclosed_candles,
    ema,
    keltner_channels,
    rsi,
    volume_ratio_prior,
)

ROUND_TRIP_TAKER_FEE_PCT = 0.0010  # 0.05% per side on Binance USDT-M Futures
SLIPPAGE_BUFFER_PCT = 0.0004       # 0.04% round-trip slippage allowance
TOTAL_COST_PCT = ROUND_TRIP_TAKER_FEE_PCT + SLIPPAGE_BUFFER_PCT

MIN_STOP_DIST_PCT = 0.004  # 0.4% min stop distance (prevents fee bleed)
MAX_STOP_DIST_PCT = 0.060  # 6.0% max stop distance (caps tail risk)
ENTRY_BAND_ATR_MULT = 0.15
SIGNAL_TTL_SECONDS = 3600

DEFAULT_STRATEGIES: tuple[dict[str, Any], ...] = (
    {
        "name": "mtf_ema_pullback_v1",
        "technique_name": "EMA Pullback + ADX Trend",
        "params": {
            "ema_fast": 20, "ema_slow": 50, "adx_min": 20.0,
            "rsi_long_min": 42.0, "rsi_long_max": 62.0,
            "rsi_short_min": 38.0, "rsi_short_max": 58.0,
            "atr_sl_mult": 2.0, "tp1_rr": 1.5, "tp2_rr": 2.6,
        },
    },
    {
        "name": "donchian_breakout_v1",
        "technique_name": "Breakout + Volume Surge",
        "params": {
            "channel_len": 20, "adx_min": 22.0, "volume_mult_min": 1.5,
            "atr_sl_mult": 2.1, "tp1_rr": 1.5, "tp2_rr": 2.8,
        },
    },
    {
        "name": "bb_squeeze_momentum_v1",
        "technique_name": "Volatility Squeeze Expansion",
        "params": {
            "bb_len": 20, "bb_std": 2.0, "kc_len": 20, "kc_mult": 1.5,
            "adx_min": 18.0, "rsi_mid": 50.0,
            "atr_sl_mult": 1.9, "tp1_rr": 1.5, "tp2_rr": 2.6,
        },
    },
    {
        "name": "liquidity_sweep_reclaim_v1",
        "technique_name": "Stop-Hunt Sweep & Reclaim",
        "params": {
            "sweep_len": 20, "wick_min": 0.40, "body_min": 0.25,
            "volume_mult_min": 1.3, "atr_sl_mult": 1.9, "tp1_rr": 1.5, "tp2_rr": 2.6,
        },
    },
    {
        "name": "funding_mean_reversion_v1",
        "technique_name": "Funding + BB Exhaustion Fade",
        "params": {
            "bb_len": 20, "bb_std": 2.0, "funding_thresh": 0.00025,
            "wick_min": 0.35, "atr_sl_mult": 2.0, "tp1_rr": 1.5, "tp2_rr": 2.5,
        },
    },
    {
        "name": "oi_divergence_continuation_v1",
        "technique_name": "OI Expansion Trend Continuation",
        "params": {
            "oi_change_min": 1.0, "adx_min": 20.0, "ema_fast": 20,
            "atr_sl_mult": 2.0, "tp1_rr": 1.5, "tp2_rr": 2.8,
        },
    },
    {
        "name": "btc_relative_strength_v1",
        "technique_name": "Altcoin vs BTC Relative Strength",
        "params": {
            "lookback": 12, "rs_spread_min": 0.8, "adx_min": 20.0,
            "atr_sl_mult": 2.0, "tp1_rr": 1.5, "tp2_rr": 2.7,
        },
    },
)


def _extract_ohlcv(
    candles: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    opens = np.array([float(c["open"]) for c in candles], dtype=np.float64)
    highs = np.array([float(c["high"]) for c in candles], dtype=np.float64)
    lows = np.array([float(c["low"]) for c in candles], dtype=np.float64)
    closes = np.array([float(c["close"]) for c in candles], dtype=np.float64)
    volumes = np.array([float(c["volume"]) for c in candles], dtype=np.float64)
    return opens, highs, lows, closes, volumes


def _last_finite(arr: np.ndarray) -> float | None:
    if arr.shape[0] == 0:
        return None
    val = float(arr[-1])
    return val if math.isfinite(val) else None


def _compute_tf_bias(closes: np.ndarray) -> tuple[str, float | None, float | None]:
    """Determine BULL / BEAR / NEUTRAL bias and (ema20, ema50) on a timeframe."""
    n = closes.shape[0]
    ema20 = _last_finite(ema(closes, 20))
    ema50 = _last_finite(ema(closes, 50))
    ema200 = _last_finite(ema(closes, 200)) if n >= 200 else None
    price = float(closes[-1])

    if ema20 is None or ema50 is None:
        return "NEUTRAL", ema20, ema50

    if ema200 is not None:
        if ema20 > ema50 > ema200 or price > ema50 > ema200:
            return "BULL", ema20, ema50
        if ema20 < ema50 < ema200 or price < ema50 < ema200:
            return "BEAR", ema20, ema50
        return "NEUTRAL", ema20, ema50

    if ema20 > ema50 and price >= ema50:
        return "BULL", ema20, ema50
    if ema20 < ema50 and price <= ema50:
        return "BEAR", ema20, ema50
    return "NEUTRAL", ema20, ema50


def classify_regime(
    candles_1h: list[dict[str, Any]],
    candles_4h: list[dict[str, Any]],
    *,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Classify market regime from closed 1h and 4h candles."""
    c1h = drop_unclosed_candles(candles_1h, now_ms=now_ms)
    c4h = drop_unclosed_candles(candles_4h, now_ms=now_ms)

    if len(c1h) < 55 or len(c4h) < 55:
        return {
            "regime": "CHOPPY_RANGE",
            "htf_bias": "NEUTRAL",
            "adx_1h": 0.0,
            "ema_spread_pct": 0.0,
            "bb_width_pct": 0.0,
            "reason": "insufficient_htf_history",
        }

    o1, h1, l1, cl1, _v1 = _extract_ohlcv(c1h)
    _o4, _h4, _l4, cl4, _v4 = _extract_ohlcv(c4h)

    adx_arr, _pdi, _mdi = adx(h1, l1, cl1, period=14)
    atr_arr = atr(h1, l1, cl1, period=14)
    _bbu, _bbm, _bbl, bbw_arr = bollinger_bands(cl1, period=20, num_std=2.0)

    adx_1h = _last_finite(adx_arr)
    atr_1h = _last_finite(atr_arr)
    bb_width_pct = _last_finite(bbw_arr) or 0.0

    bias_1h, ema20_1h, ema50_1h = _compute_tf_bias(cl1)
    bias_4h, _ema20_4h, _ema50_4h = _compute_tf_bias(cl4)

    if adx_1h is None or atr_1h is None or ema20_1h is None or ema50_1h is None or ema50_1h <= 0.0:
        return {
            "regime": "CHOPPY_RANGE",
            "htf_bias": "NEUTRAL",
            "adx_1h": 0.0,
            "ema_spread_pct": 0.0,
            "bb_width_pct": round(bb_width_pct, 4),
            "reason": "indicators_unavailable",
        }

    ema_spread_pct = abs(ema20_1h - ema50_1h) / ema50_1h

    cm = candle_metrics(float(o1[-1]), float(h1[-1]), float(l1[-1]), float(cl1[-1]))
    range_abs = float(cm["range_abs"])
    max_wick = max(float(cm["upper_wick_pct"]), float(cm["lower_wick_pct"]))
    if atr_1h > 0.0 and range_abs > 3.2 * atr_1h:
        return {
            "regime": "HIGH_VOL_SPIKE",
            "htf_bias": "NEUTRAL",
            "adx_1h": round(adx_1h, 2),
            "ema_spread_pct": round(ema_spread_pct, 5),
            "bb_width_pct": round(bb_width_pct, 4),
            "reason": "range_spike_gt_3.2_atr",
        }
    if range_abs > 0.0 and max_wick > 0.65:
        return {
            "regime": "HIGH_VOL_SPIKE",
            "htf_bias": "NEUTRAL",
            "adx_1h": round(adx_1h, 2),
            "ema_spread_pct": round(ema_spread_pct, 5),
            "bb_width_pct": round(bb_width_pct, 4),
            "reason": "exhaustion_wick_gt_0.65",
        }

    if bias_1h != bias_4h or bias_1h == "NEUTRAL":
        return {
            "regime": "CHOPPY_RANGE",
            "htf_bias": "NEUTRAL",
            "adx_1h": round(adx_1h, 2),
            "ema_spread_pct": round(ema_spread_pct, 5),
            "bb_width_pct": round(bb_width_pct, 4),
            "reason": "htf_bias_conflict" if bias_1h != bias_4h else "neutral_htf_bias",
        }

    if adx_1h < 18.0:
        return {
            "regime": "CHOPPY_RANGE",
            "htf_bias": bias_1h,
            "adx_1h": round(adx_1h, 2),
            "ema_spread_pct": round(ema_spread_pct, 5),
            "bb_width_pct": round(bb_width_pct, 4),
            "reason": "adx_below_18",
        }
    if ema_spread_pct < 0.0025:
        return {
            "regime": "CHOPPY_RANGE",
            "htf_bias": bias_1h,
            "adx_1h": round(adx_1h, 2),
            "ema_spread_pct": round(ema_spread_pct, 5),
            "bb_width_pct": round(bb_width_pct, 4),
            "reason": "ema_spread_compressed",
        }

    if adx_1h >= 24.0:
        return {
            "regime": "STRONG_TREND",
            "htf_bias": bias_1h,
            "adx_1h": round(adx_1h, 2),
            "ema_spread_pct": round(ema_spread_pct, 5),
            "bb_width_pct": round(bb_width_pct, 4),
            "reason": "aligned_strong_trend",
        }

    return {
        "regime": "WEAK_TREND",
        "htf_bias": bias_1h,
        "adx_1h": round(adx_1h, 2),
        "ema_spread_pct": round(ema_spread_pct, 5),
        "bb_width_pct": round(bb_width_pct, 4),
        "reason": "aligned_weak_trend",
    }


def compute_trade_levels(
    side: str,
    entry: float,
    atr_val: float,
    params: dict[str, Any] | None = None,
) -> dict[str, float] | None:
    """Compute mandatory SL, tight entry zone, TP1/TP2, gross RR, and fee-adjusted net RR."""
    if side not in {"LONG", "SHORT"}:
        return None
    if not (math.isfinite(entry) and entry > 0.0 and math.isfinite(atr_val) and atr_val > 0.0):
        return None

    cfg = params or {}
    sl_mult = max(1.5, float(cfg.get("atr_sl_mult", 1.5)))
    tp1_rr = max(1.5, float(cfg.get("tp1_rr", 1.5)))
    tp2_rr = max(2.2, min(float(cfg.get("tp2_rr", 2.5)), 6.5))
    tp1_rr = min(tp1_rr, tp2_rr - 0.5)

    stop_dist = sl_mult * atr_val
    stop_dist_pct = stop_dist / entry
    if stop_dist_pct < MIN_STOP_DIST_PCT or stop_dist_pct > MAX_STOP_DIST_PCT:
        return None

    cost_abs = entry * TOTAL_COST_PCT
    entry_band = ENTRY_BAND_ATR_MULT * atr_val

    if side == "LONG":
        stop_loss = entry - stop_dist
        tp1 = entry + (tp1_rr * stop_dist)
        tp2 = entry + (tp2_rr * stop_dist)
    else:
        stop_loss = entry + stop_dist
        tp1 = entry - (tp1_rr * stop_dist)
        tp2 = entry - (tp2_rr * stop_dist)

    if stop_loss <= 0.0 or tp1 <= 0.0 or tp2 <= 0.0:
        return None

    net_reward_tp2 = (tp2_rr * stop_dist) - cost_abs
    net_risk = stop_dist + cost_abs
    net_rr_tp2 = net_reward_tp2 / net_risk if net_risk > 0.0 else 0.0

    return {
        "entry_low": round(entry - entry_band, 8),
        "entry_high": round(entry + entry_band, 8),
        "stop_loss": round(stop_loss, 8),
        "tp1": round(tp1, 8),
        "tp2": round(tp2, 8),
        "stop_dist_pct": round(stop_dist_pct * 100.0, 4),
        "rr": round(tp2_rr, 4),
        "net_rr_tp2": round(net_rr_tp2, 4),
    }


def _score_candidate(
    *,
    regime_info: dict[str, Any],
    vol_ratio: float,
    timing_points: float,
    net_rr_tp2: float,
    cm: dict[str, float | bool],
    side: str,
) -> tuple[int, dict[str, int]]:
    """Compute weighted 0..100 integer score and detailed breakdown."""
    regime = str(regime_info["regime"])
    htf_pts = 25.0 if regime == "STRONG_TREND" else (18.0 if regime == "WEAK_TREND" else 0.0)
    adx_1h = float(regime_info["adx_1h"])
    adx_pts = min(20.0, max(0.0, ((adx_1h - 15.0) / 15.0) * 20.0))
    vol_pts = min(15.0, max(0.0, ((vol_ratio - 0.7) / 1.1) * 15.0))
    t_pts = min(20.0, max(0.0, timing_points))

    rr_pts = min(12.0, max(0.0, ((net_rr_tp2 - 1.2) / 1.3) * 12.0))
    body_pct = float(cm["body_pct"])
    bad_wick = float(cm["upper_wick_pct"]) if side == "LONG" else float(cm["lower_wick_pct"])
    candle_pts = min(8.0, max(0.0, body_pct * 8.0 - max(0.0, bad_wick - 0.35) * 6.0))

    breakdown = {
        "htf_trend": int(round(htf_pts)),
        "adx_regime": int(round(adx_pts)),
        "volume": int(round(vol_pts)),
        "timing": int(round(t_pts)),
        "rr_candle": int(round(rr_pts + candle_pts)),
    }
    total = max(0, min(100, sum(breakdown.values())))
    return total, breakdown


def _eval_mtf_ema_pullback(
    side: str,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    regime_info: dict[str, Any],
    params: dict[str, Any],
) -> dict[str, Any] | None:
    fast_p = int(params.get("ema_fast", 20))
    slow_p = int(params.get("ema_slow", 50))
    adx_min = float(params.get("adx_min", 20.0))
    if float(regime_info["adx_1h"]) < adx_min or closes.shape[0] < max(slow_p + 5, 55):
        return None

    ef_now = _last_finite(ema(closes, fast_p))
    es_now = _last_finite(ema(closes, slow_p))
    rsi_now = _last_finite(rsi(closes, 14))
    vol_ratio = volume_ratio_prior(volumes, 20)
    if ef_now is None or es_now is None or rsi_now is None or vol_ratio is None:
        return None

    o, h, lo, c = float(opens[-1]), float(highs[-1]), float(lows[-1]), float(closes[-1])
    prev_c = float(closes[-2])
    cm = candle_metrics(o, h, lo, c)
    rules: list[str] = []

    if side == "LONG":
        rmin = float(params.get("rsi_long_min", 42.0))
        rmax = float(params.get("rsi_long_max", 62.0))
        if not (ef_now > es_now):
            return None
        touched_zone = (min(lo, float(lows[-2])) <= ef_now * 1.003) and (c >= ef_now * 0.998)
        bull_confirm = bool(cm["is_bull"]) and c >= prev_c * 0.999 and float(cm["body_pct"]) >= 0.30
        if not (touched_zone and bull_confirm and rmin <= rsi_now <= rmax):
            return None
        rules.extend(["ltf_ema_bull_stack", "pullback_to_ema_fast", "bull_confirmation_candle", "rsi_pullback_zone"])
        timing_pts = 18.0 if (46.0 <= rsi_now <= 58.0) else 14.0
    else:
        rmin = float(params.get("rsi_short_min", 38.0))
        rmax = float(params.get("rsi_short_max", 58.0))
        if not (ef_now < es_now):
            return None
        touched_zone = (max(h, float(highs[-2])) >= ef_now * 0.997) and (c <= ef_now * 1.002)
        bear_confirm = (not bool(cm["is_bull"])) and c <= prev_c * 1.001 and float(cm["body_pct"]) >= 0.30
        if not (touched_zone and bear_confirm and rmin <= rsi_now <= rmax):
            return None
        rules.extend(["ltf_ema_bear_stack", "pullback_to_ema_fast", "bear_confirmation_candle", "rsi_pullback_zone"])
        timing_pts = 18.0 if (42.0 <= rsi_now <= 54.0) else 14.0

    if vol_ratio >= 1.2:
        rules.append("volume_confirmed")
    return {"vol_ratio": vol_ratio, "timing_pts": timing_pts, "rules": rules, "cm": cm}


def _eval_donchian_breakout(
    side: str,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    regime_info: dict[str, Any],
    params: dict[str, Any],
) -> dict[str, Any] | None:
    ch_len = int(params.get("channel_len", 20))
    adx_min = float(params.get("adx_min", 22.0))
    vol_min = float(params.get("volume_mult_min", 1.5))
    if float(regime_info["adx_1h"]) < adx_min:
        return None

    prior_h, prior_l = donchian_prior(highs, lows, period=ch_len)
    vol_ratio = volume_ratio_prior(volumes, 20)
    rsi_now = _last_finite(rsi(closes, 14))
    if prior_h is None or prior_l is None or vol_ratio is None or rsi_now is None or vol_ratio < vol_min:
        return None

    o, h, lo, c = float(opens[-1]), float(highs[-1]), float(lows[-1]), float(closes[-1])
    cm = candle_metrics(o, h, lo, c)
    rules = ["prior_donchian_no_lookahead", "volume_surge"]

    if side == "LONG":
        if not (c > prior_h and bool(cm["is_bull"]) and float(cm["upper_wick_pct"]) <= 0.45 and 50.0 <= rsi_now <= 74.0):
            return None
        rules.extend(["breakout_above_prior_high", "rsi_momentum_ok"])
        timing_pts = 18.0 if (55.0 <= rsi_now <= 68.0) else 14.0
    else:
        if not (c < prior_l and (not bool(cm["is_bull"])) and float(cm["lower_wick_pct"]) <= 0.45 and 26.0 <= rsi_now <= 50.0):
            return None
        rules.extend(["breakdown_below_prior_low", "rsi_momentum_ok"])
        timing_pts = 18.0 if (32.0 <= rsi_now <= 45.0) else 14.0

    return {"vol_ratio": vol_ratio, "timing_pts": timing_pts, "rules": rules, "cm": cm}


def _eval_bb_squeeze_momentum(
    side: str,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    regime_info: dict[str, Any],
    params: dict[str, Any],
) -> dict[str, Any] | None:
    bb_len = int(params.get("bb_len", 20))
    bb_std = float(params.get("bb_std", 2.0))
    kc_len = int(params.get("kc_len", 20))
    kc_mult = float(params.get("kc_mult", 1.5))
    adx_min = float(params.get("adx_min", 18.0))
    rsi_mid = float(params.get("rsi_mid", 50.0))
    if float(regime_info["adx_1h"]) < adx_min or closes.shape[0] < max(bb_len, kc_len) + 5:
        return None

    bb_u, _bb_m, bb_l, _bb_w = bollinger_bands(closes, bb_len, bb_std)
    kc_u, _kc_m, kc_l = keltner_channels(highs, lows, closes, kc_len, 10, kc_mult)
    vol_ratio = volume_ratio_prior(volumes, 20)
    rsi_now = _last_finite(rsi(closes, 14))
    if vol_ratio is None or rsi_now is None:
        return None

    squeezed_prior = False
    for idx in range(-6, -1):
        if all(math.isfinite(float(arr[idx])) for arr in (bb_u, bb_l, kc_u, kc_l)):
            if bb_u[idx] <= kc_u[idx] and bb_l[idx] >= kc_l[idx]:
                squeezed_prior = True
                break
    if not squeezed_prior:
        return None

    cur_bbu, cur_bbl = _last_finite(bb_u), _last_finite(bb_l)
    if cur_bbu is None or cur_bbl is None:
        return None

    o, h, lo, c = float(opens[-1]), float(highs[-1]), float(lows[-1]), float(closes[-1])
    cm = candle_metrics(o, h, lo, c)
    rules = ["prior_bb_kc_squeeze"]

    if side == "LONG":
        if not (c > cur_bbu and bool(cm["is_bull"]) and rsi_now > rsi_mid):
            return None
        rules.extend(["squeeze_release_long", "rsi_above_mid"])
        timing_pts = 18.0 if (55.0 <= rsi_now <= 70.0) else 14.0
    else:
        if not (c < cur_bbl and (not bool(cm["is_bull"])) and rsi_now < rsi_mid):
            return None
        rules.extend(["squeeze_release_short", "rsi_below_mid"])
        timing_pts = 18.0 if (30.0 <= rsi_now <= 45.0) else 14.0

    return {"vol_ratio": vol_ratio, "timing_pts": timing_pts, "rules": rules, "cm": cm}


def _eval_liquidity_sweep_reclaim(
    side: str, opens: np.ndarray, highs: np.ndarray, lows: np.ndarray,
    closes: np.ndarray, volumes: np.ndarray, regime_info: dict[str, Any],
    params: dict[str, Any] | None,
) -> dict[str, Any] | None:
    sw_len = int(params.get("sweep_len", 20)) if params else 20
    wick_min = float(params.get("wick_min", 0.40)) if params else 0.40
    body_min = float(params.get("body_min", 0.25)) if params else 0.25
    vol_min = float(params.get("volume_mult_min", 1.3)) if params else 1.3
    prior_h, prior_l = donchian_prior(highs, lows, period=sw_len)
    vol_ratio = volume_ratio_prior(volumes, 20)
    if prior_h is None or prior_l is None or vol_ratio is None or vol_ratio < vol_min:
        return None
    o, h, lo, c = float(opens[-1]), float(highs[-1]), float(lows[-1]), float(closes[-1])
    cm = candle_metrics(o, h, lo, c)
    if side == "LONG":
        if not (lo < prior_l and c > prior_l and bool(cm["is_bull"]) and float(cm["lower_wick_pct"]) >= wick_min and float(cm["body_pct"]) >= body_min):
            return None
        return {"vol_ratio": vol_ratio, "timing_pts": 18.0, "rules": ["liquidity_sweep_low", "bull_reclaim", "volume_surge"], "cm": cm}
    if not (h > prior_h and c < prior_h and (not bool(cm["is_bull"])) and float(cm["upper_wick_pct"]) >= wick_min and float(cm["body_pct"]) >= body_min):
        return None
    return {"vol_ratio": vol_ratio, "timing_pts": 18.0, "rules": ["liquidity_sweep_high", "bear_reclaim", "volume_surge"], "cm": cm}


def _eval_funding_mean_reversion(
    side: str, opens: np.ndarray, highs: np.ndarray, lows: np.ndarray,
    closes: np.ndarray, volumes: np.ndarray, regime_info: dict[str, Any],
    params: dict[str, Any] | None, *, intel: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not intel or intel.get("funding_rate") is None:
        return None
    fr = float(intel["funding_rate"])
    fr_th = float(params.get("funding_thresh", 0.00025)) if params else 0.00025
    bb_len = int(params.get("bb_len", 20)) if params else 20
    bb_std = float(params.get("bb_std", 2.0)) if params else 2.0
    wick_min = float(params.get("wick_min", 0.35)) if params else 0.35
    bb_u, _bm, bb_l, _bw = bollinger_bands(closes, bb_len, bb_std)
    cu, cl_b = _last_finite(bb_u), _last_finite(bb_l)
    vol_ratio = volume_ratio_prior(volumes, 20)
    if cu is None or cl_b is None or vol_ratio is None:
        return None
    o, h, lo, c = float(opens[-1]), float(highs[-1]), float(lows[-1]), float(closes[-1])
    cm = candle_metrics(o, h, lo, c)
    if side == "LONG":
        if not (fr <= -fr_th and lo <= cl_b and c > cl_b and bool(cm["is_bull"]) and float(cm["lower_wick_pct"]) >= wick_min):
            return None
        return {"vol_ratio": vol_ratio, "timing_pts": 17.0, "rules": ["negative_funding_fade", "bb_lower_reclaim"], "cm": cm}
    if not (fr >= fr_th and h >= cu and c < cu and (not bool(cm["is_bull"])) and float(cm["upper_wick_pct"]) >= wick_min):
        return None
    return {"vol_ratio": vol_ratio, "timing_pts": 17.0, "rules": ["positive_funding_fade", "bb_upper_reject"], "cm": cm}


def _eval_oi_divergence_continuation(
    side: str, opens: np.ndarray, highs: np.ndarray, lows: np.ndarray,
    closes: np.ndarray, volumes: np.ndarray, regime_info: dict[str, Any],
    params: dict[str, Any] | None, *, intel: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not intel or intel.get("oi_change_pct") is None:
        return None
    oi_chg = float(intel["oi_change_pct"])
    oi_min = float(params.get("oi_change_min", 1.0)) if params else 1.0
    adx_min = float(params.get("adx_min", 20.0)) if params else 20.0
    if oi_chg < oi_min or float(regime_info["adx_1h"]) < adx_min:
        return None
    ef = _last_finite(ema(closes, int(params.get("ema_fast", 20)) if params else 20))
    vol_ratio = volume_ratio_prior(volumes, 20)
    taker = intel.get("taker_buy_sell_ratio")
    if ef is None or vol_ratio is None:
        return None
    o, h, lo, c = float(opens[-1]), float(highs[-1]), float(lows[-1]), float(closes[-1])
    cm = candle_metrics(o, h, lo, c)
    if side == "LONG":
        if not (c > ef and bool(cm["is_bull"]) and (taker is None or float(taker) >= 1.05)):
            return None
        return {"vol_ratio": vol_ratio, "timing_pts": 18.0, "rules": ["oi_expansion_long", "taker_aligned"], "cm": cm}
    if not (c < ef and (not bool(cm["is_bull"])) and (taker is None or float(taker) <= 0.95)):
        return None
    return {"vol_ratio": vol_ratio, "timing_pts": 18.0, "rules": ["oi_expansion_short", "taker_aligned"], "cm": cm}


def _eval_btc_relative_strength(
    side: str, opens: np.ndarray, highs: np.ndarray, lows: np.ndarray,
    closes: np.ndarray, volumes: np.ndarray, regime_info: dict[str, Any],
    params: dict[str, Any] | None, *, btc_candles_15m: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    if not btc_candles_15m:
        return None
    lb = max(4, int(params.get("lookback", 12)) if params else 12)
    spread_min = float(params.get("rs_spread_min", 0.8)) if params else 0.8
    adx_min = float(params.get("adx_min", 20.0)) if params else 20.0
    if closes.shape[0] <= lb or len(btc_candles_15m) <= lb or float(regime_info["adx_1h"]) < adx_min:
        return None
    c_prev, c_now = float(closes[-lb - 1]), float(closes[-1])
    b_prev, b_now = float(btc_candles_15m[-lb - 1]["close"]), float(btc_candles_15m[-1]["close"])
    if c_prev <= 0.0 or b_prev <= 0.0:
        return None
    rs_pct = ((c_now - c_prev) / c_prev - (b_now - b_prev) / b_prev) * 100.0
    vol_ratio = volume_ratio_prior(volumes, 20)
    if vol_ratio is None:
        return None
    o, h, lo, c = float(opens[-1]), float(highs[-1]), float(lows[-1]), float(closes[-1])
    cm = candle_metrics(o, h, lo, c)
    if side == "LONG":
        if not (rs_pct >= spread_min and bool(cm["is_bull"])):
            return None
        return {"vol_ratio": vol_ratio, "timing_pts": 17.0, "rules": ["btc_rs_leader_long"], "cm": cm}
    if not (rs_pct <= -spread_min and (not bool(cm["is_bull"]))):
        return None
    return {"vol_ratio": vol_ratio, "timing_pts": 17.0, "rules": ["btc_rs_laggard_short"], "cm": cm}


def _macd_hist_arr(closes: np.ndarray) -> np.ndarray:
    ml = ema(closes, 12) - ema(closes, 26)
    return ml - ema(ml, 9)


def _eval_ema200_trend_pullback(
    side: str, opens: np.ndarray, highs: np.ndarray, lows: np.ndarray,
    closes: np.ndarray, volumes: np.ndarray, regime_info: dict[str, Any],
    params: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if closes.shape[0] < 205:
        return None
    adx_min = float(params.get("adx_min", 25.0)) if params else 25.0
    if float(regime_info["adx_1h"]) < adx_min:
        return None
    ef, es, e200 = _last_finite(ema(closes, 20)), _last_finite(ema(closes, 50)), _last_finite(ema(closes, 200))
    rv, vr = _last_finite(rsi(closes, 14)), volume_ratio_prior(volumes, 20)
    if ef is None or es is None or e200 is None or rv is None or vr is None:
        return None
    o, h, lo, c = float(opens[-1]), float(highs[-1]), float(lows[-1]), float(closes[-1])
    cm = candle_metrics(o, h, lo, c)
    if side == "LONG":
        if not (ef > es > e200 and min(lo, float(lows[-2])) <= ef * 1.006 and c >= ef and bool(cm["is_bull"]) and 42.0 <= rv <= 64.0):
            return None
        return {"vol_ratio": vr, "timing_pts": 19.0, "rules": ["ema200_bull_stack", "ema_pullback_strict"], "cm": cm}
    if not (ef < es < e200 and max(h, float(highs[-2])) >= ef * 0.994 and c <= ef and (not bool(cm["is_bull"])) and 36.0 <= rv <= 58.0):
        return None
    return {"vol_ratio": vr, "timing_pts": 19.0, "rules": ["ema200_bear_stack", "ema_pullback_strict"], "cm": cm}


def _eval_donchian_4h_turtle(
    side: str, opens: np.ndarray, highs: np.ndarray, lows: np.ndarray,
    closes: np.ndarray, volumes: np.ndarray, regime_info: dict[str, Any],
    params: dict[str, Any] | None,
) -> dict[str, Any] | None:
    ch_len = int(params.get("channel_len", 20)) if params else 20
    adx_min = float(params.get("adx_min", 22.0)) if params else 22.0
    if float(regime_info["adx_1h"]) < adx_min:
        return None
    ph, pl = donchian_prior(highs, lows, period=ch_len)
    ef, es = _last_finite(ema(closes, 20)), _last_finite(ema(closes, 50))
    e200 = _last_finite(ema(closes, 200)) if closes.shape[0] >= 205 else None
    vr = volume_ratio_prior(volumes, 20)
    if ph is None or pl is None or ef is None or es is None or vr is None:
        return None
    o, h, lo, c = float(opens[-1]), float(highs[-1]), float(lows[-1]), float(closes[-1])
    cm = candle_metrics(o, h, lo, c)
    if side == "LONG":
        if not ((e200 is None or c > e200) and ef > es and c > ph and bool(cm["is_bull"])):
            return None
        return {"vol_ratio": vr, "timing_pts": 19.0, "rules": ["turtle_20_breakout_long", "ema200_macro_ok"], "cm": cm}
    if not ((e200 is None or c < e200) and ef < es and c < pl and (not bool(cm["is_bull"]))):
        return None
    return {"vol_ratio": vr, "timing_pts": 19.0, "rules": ["turtle_20_breakout_short", "ema200_macro_ok"], "cm": cm}


def _eval_macd_trend_continuation(
    side: str, opens: np.ndarray, highs: np.ndarray, lows: np.ndarray,
    closes: np.ndarray, volumes: np.ndarray, regime_info: dict[str, Any],
    params: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if closes.shape[0] < 205:
        return None
    adx_min = float(params.get("adx_min", 22.0)) if params else 22.0
    if float(regime_info["adx_1h"]) < adx_min:
        return None
    ef, es, e200 = _last_finite(ema(closes, 20)), _last_finite(ema(closes, 50)), _last_finite(ema(closes, 200))
    hist = _macd_hist_arr(closes)
    vr = volume_ratio_prior(volumes, 20)
    if ef is None or es is None or e200 is None or vr is None or hist.shape[0] < 3:
        return None
    h_prev, h_now = float(hist[-2]), float(hist[-1])
    if not (math.isfinite(h_prev) and math.isfinite(h_now)):
        return None
    o, h, lo, c = float(opens[-1]), float(highs[-1]), float(lows[-1]), float(closes[-1])
    cm = candle_metrics(o, h, lo, c)
    if side == "LONG":
        if not (c > e200 and ef > es and h_prev <= 0.0 < h_now and bool(cm["is_bull"])):
            return None
        return {"vol_ratio": vr, "timing_pts": 18.0, "rules": ["macd_hist_flip_long", "ema200_macro_ok"], "cm": cm}
    if not (c < e200 and ef < es and h_prev >= 0.0 > h_now and (not bool(cm["is_bull"]))):
        return None
    return {"vol_ratio": vr, "timing_pts": 18.0, "rules": ["macd_hist_flip_short", "ema200_macro_ok"], "cm": cm}


def _eval_rsi_bb_mean_reversion(
    side: str, opens: np.ndarray, highs: np.ndarray, lows: np.ndarray,
    closes: np.ndarray, volumes: np.ndarray, regime_info: dict[str, Any],
    params: dict[str, Any] | None,
) -> dict[str, Any] | None:
    cfg = params or {}
    if float(regime_info.get("adx_1h", 0.0)) > float(cfg.get("adx_max", 24.0)):
        return None
    bb_len = int(cfg.get("bb_len", 20))
    bb_std = float(cfg.get("bb_std", 2.0))
    if closes.shape[0] < max(bb_len + 5, 30):
        return None
    bb_u, _bm, bb_l, _bw = bollinger_bands(closes, bb_len, bb_std)
    cu, clb = _last_finite(bb_u), _last_finite(bb_l)
    rv = _last_finite(rsi(closes, 14))
    vr = volume_ratio_prior(volumes, 20)
    if cu is None or clb is None or rv is None or vr is None:
        return None
    o, h, lo, c = float(opens[-1]), float(highs[-1]), float(lows[-1]), float(closes[-1])
    cm = candle_metrics(o, h, lo, c)
    if side == "LONG":
        if not (lo <= clb and c > clb and rv <= float(cfg.get("rsi_low", 34.0)) and c >= o):
            return None
        return {"vol_ratio": vr, "timing_pts": 19.0, "rules": ["rsi_bb_oversold_reclaim"], "cm": cm}
    if not (h >= cu and c < cu and rv >= float(cfg.get("rsi_high", 66.0)) and c <= o):
        return None
    return {"vol_ratio": vr, "timing_pts": 19.0, "rules": ["rsi_bb_overbought_reject"], "cm": cm}


def _eval_donch12_4h(
    side: str, opens: np.ndarray, highs: np.ndarray, lows: np.ndarray,
    closes: np.ndarray, volumes: np.ndarray, regime_info: dict[str, Any],
    params: dict[str, Any] | None,
) -> dict[str, Any] | None:
    cfg = params or {}
    ch_len = int(cfg.get("channel_len", 12))
    if closes.shape[0] < max(110, ch_len + 5):
        return None
    if float(regime_info.get("adx_1h", 0.0)) < float(cfg.get("adx_min", 30.0)):
        return None
    vr = volume_ratio_prior(volumes, 20)
    if vr is None or vr < float(cfg.get("vol_mult", 1.5)):
        return None
    e100 = _last_finite(ema(closes, 100))
    ph, pl = donchian_prior(highs, lows, period=ch_len)
    if e100 is None or ph is None or pl is None:
        return None
    o, h, lo, c = float(opens[-1]), float(highs[-1]), float(lows[-1]), float(closes[-1])
    cm = candle_metrics(o, h, lo, c)
    if side == "LONG":
        if not (c > ph and c > e100):
            return None
        return {"vol_ratio": vr, "timing_pts": 20.0, "rules": ["donch12_4h_long_ema100"], "cm": cm}
    if not (c < pl and c < e100):
        return None
    return {"vol_ratio": vr, "timing_pts": 20.0, "rules": ["donch12_4h_short_ema100"], "cm": cm}


def _eval_lnny_adx40_1h(
    side: str, opens: np.ndarray, highs: np.ndarray, lows: np.ndarray,
    closes: np.ndarray, volumes: np.ndarray, regime_info: dict[str, Any],
    params: dict[str, Any] | None,
) -> dict[str, Any] | None:
    cfg = params or {}
    if closes.shape[0] < 210:
        return None
    if float(regime_info.get("adx_1h", 0.0)) < float(cfg.get("adx_min", 40.0)):
        return None
    vr = volume_ratio_prior(volumes, 20)
    if vr is None or vr < float(cfg.get("vol_mult", 1.8)):
        return None
    e200 = _last_finite(ema(closes, 200))
    ph, pl = donchian_prior(highs, lows, period=20)
    if e200 is None or ph is None or pl is None:
        return None
    o, h, lo, c = float(opens[-1]), float(highs[-1]), float(lows[-1]), float(closes[-1])
    cm = candle_metrics(o, h, lo, c)
    if side == "LONG":
        if not (c > ph and c > e200):
            return None
        return {"vol_ratio": vr, "timing_pts": 20.0, "rules": ["lnny_adx40_donch20_long"], "cm": cm}
    if not (c < pl and c < e200):
        return None
    return {"vol_ratio": vr, "timing_pts": 20.0, "rules": ["lnny_adx40_donch20_short"], "cm": cm}


def _eval_turtle_55_daily(
    side: str, opens: np.ndarray, highs: np.ndarray, lows: np.ndarray,
    closes: np.ndarray, volumes: np.ndarray, regime_info: dict[str, Any],
    params: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if closes.shape[0] < 57:
        return None
    ph, pl = donchian_prior(highs, lows, period=55)
    vr = volume_ratio_prior(volumes, 20)
    if ph is None or pl is None or vr is None:
        return None
    o, h, lo, c = float(opens[-1]), float(highs[-1]), float(lows[-1]), float(closes[-1])
    cm = candle_metrics(o, h, lo, c)
    if side == "LONG":
        if c <= ph: return None
        return {"vol_ratio": vr, "timing_pts": 20.0, "rules": ["turtle_55_daily_high_break"], "cm": cm}
    if c >= pl: return None
    return {"vol_ratio": vr, "timing_pts": 20.0, "rules": ["turtle_55_daily_low_break"], "cm": cm}


def _eval_wickless_daily(
    side: str, opens: np.ndarray, highs: np.ndarray, lows: np.ndarray,
    closes: np.ndarray, volumes: np.ndarray, regime_info: dict[str, Any],
    params: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if closes.shape[0] < 52:
        return None
    e50 = _last_finite(ema(closes, 50))
    vr = volume_ratio_prior(volumes, 20)
    if e50 is None or vr is None:
        return None
    o, h, lo, c = float(opens[-1]), float(highs[-1]), float(lows[-1]), float(closes[-1])
    cm = candle_metrics(o, h, lo, c)
    if float(cm["range_abs"]) <= 0.0:
        return None
    if side == "LONG":
        if not (c > o and float(cm["lower_wick_pct"]) <= 0.05 and c > e50): return None
        return {"vol_ratio": vr, "timing_pts": 19.0, "rules": ["wickless_daily_bull"], "cm": cm}
    if not (c < o and float(cm["upper_wick_pct"]) <= 0.05 and c < e50): return None
    return {"vol_ratio": vr, "timing_pts": 19.0, "rules": ["wickless_daily_bear"], "cm": cm}


_STRATEGY_EVALUATORS = {
    "mtf_ema_pullback_v1": _eval_mtf_ema_pullback,
    "donchian_breakout_v1": _eval_donchian_breakout,
    "bb_squeeze_momentum_v1": _eval_bb_squeeze_momentum,
    "liquidity_sweep_reclaim_v1": _eval_liquidity_sweep_reclaim,
    "funding_mean_reversion_v1": _eval_funding_mean_reversion,
    "oi_divergence_continuation_v1": _eval_oi_divergence_continuation,
    "btc_relative_strength_v1": _eval_btc_relative_strength,
    "ema200_trend_pullback_v1": _eval_ema200_trend_pullback,
    "donchian_4h_turtle_v1": _eval_donchian_4h_turtle,
    "macd_trend_continuation_v1": _eval_macd_trend_continuation,
    "rsi_bb_mean_reversion_v1": _eval_rsi_bb_mean_reversion,
    "turtle_55_daily_v1": _eval_turtle_55_daily,
    "lnny_adx40_1h_v1": _eval_lnny_adx40_1h,
    "donch12_4h_v1": _eval_donch12_4h,
    "wickless_daily_v1": _eval_wickless_daily,
}


def evaluate_symbol_with_reason(
    symbol: str,
    candles_15m: list[dict[str, Any]],
    candles_1h: list[dict[str, Any]],
    candles_4h: list[dict[str, Any]],
    *,
    strategies: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    now_ms: int | None = None,
    btc_gate: dict[str, Any] | None = None,
    intel: dict[str, Any] | None = None,
    btc_candles_15m: list[dict[str, Any]] | None = None,
    candles_1d: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Evaluate closed MTF candles across all 7 families with BTC Gate + Intel."""
    sym = symbol.upper().strip()
    ref_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    c15 = drop_unclosed_candles(candles_15m, now_ms=ref_ms)
    c1h = drop_unclosed_candles(candles_1h, now_ms=ref_ms)
    c4h = drop_unclosed_candles(candles_4h, now_ms=ref_ms)
    if len(c15) < 55 or len(c1h) < 55 or len(c4h) < 55:
        return None, None

    regime_info = classify_regime(c1h, c4h, now_ms=ref_ms)
    strats_all = strategies if strategies is not None else DEFAULT_STRATEGIES
    _has_4h_strat = any(
        str((s.get("params") or {}).get("interval", "")).lower() == "4h"
        or (
            str((s.get("params") or {}).get("interval", "")).lower() != "1h"
            and "@1h" not in str(s.get("name", "")).lower()
            and ("_4h_" in str(s.get("name", "")).lower() or "@4h" in str(s.get("name", "")).lower())
        )
        for s in strats_all
    )
    regime, htf_bias = str(regime_info["regime"]), str(regime_info["htf_bias"])
    _reg_reason = str(regime_info.get("reason") or "")
    _is_wick_only = (regime == "HIGH_VOL_SPIKE" and _reg_reason != "range_spike_gt_3.2_atr")
    _has_1d_strat = any("@1d" in str(s.get("name","")).lower() or "_1d_" in str(s.get("name","")).lower() or str((s.get("params") or {}).get("interval","")).lower()=="1d" for s in strats_all)
    _has_1h_wick_ok = any(
        ("@1h" in str(s.get("name", "")).lower() or str((s.get("params") or {}).get("interval", "")).lower() == "1h")
        and ("365d" in str(s.get("name", "")).lower() or str(s.get("name", "")).lower().startswith("wf_"))
        for s in strats_all
    )
    if regime == "HIGH_VOL_SPIKE" and not _has_4h_strat and not _has_1d_strat and not (_is_wick_only and _has_1h_wick_ok):
        return None, "high_vol_spike"
    htf_ok = (regime not in ("CHOPPY_RANGE", "HIGH_VOL_SPIKE")) and htf_bias in ("BULL", "BEAR")
    if not htf_ok and not _has_4h_strat and not _has_1d_strat and not (_is_wick_only and _has_1h_wick_ok):
        return None, ("high_vol_spike" if regime == "HIGH_VOL_SPIKE" else None)

    side: str | None = ("LONG" if htf_bias == "BULL" else "SHORT") if htf_ok else None
    intel_delta, intel_tags = 0, []
    if htf_ok and side is not None:
        if btc_gate and sym != "BTCUSDT":
            if side == "LONG" and bool(btc_gate.get("block_alt_long")):
                return None, f"btc_gate:{btc_gate.get('reason', 'btc_dump')}"
            if side == "SHORT" and bool(btc_gate.get("block_alt_short")):
                return None, f"btc_gate:{btc_gate.get('reason', 'btc_pump')}"
        intel_ok, intel_veto, intel_delta, intel_tags = evaluate_intel_adjustment(side, intel)
        if not intel_ok:
            return None, intel_veto

    o15, h15, l15, cl15, v15 = _extract_ohlcv(c15)
    atr_15 = _last_finite(atr(h15, l15, cl15, 14))
    if atr_15 is None or atr_15 <= 0.0 or float(cl15[-1]) <= 0.0:
        return None, None
    o1h, h1h, l1h, cl1h, v1h = _extract_ohlcv(c1h)
    atr_1h_e = _last_finite(atr(h1h, l1h, cl1h, 14))
    o4h, h4h, l4h, cl4h, v4h = _extract_ohlcv(c4h)
    atr_4h_e = _last_finite(atr(h4h, l4h, cl4h, 14))
    c1d = drop_unclosed_candles(candles_1d or [], now_ms=ref_ms)
    if len(c1d) >= 20:
        o1d, h1d, l1d, cl1d, v1d = _extract_ohlcv(c1d)
        atr_1d_e = _last_finite(atr(h1d, l1d, cl1d, 14))
    else:
        o1d = h1d = l1d = cl1d = v1d = np.array([], dtype=np.float64)
        atr_1d_e = None

    b15_closed = drop_unclosed_candles(btc_candles_15m, now_ms=ref_ms) if btc_candles_15m else None
    best: dict[str, Any] | None = None
    for strat in strats_all:
        strat_name = str(strat.get("name", "")).strip()
        technique = str(strat.get("technique_name", strat_name)).strip()
        params = strat.get("params") or {}
        if not isinstance(params, dict):
            continue
        allow_sym = str(params.get("symbol") or "").upper().strip()
        allow_syms = params.get("symbols")
        if allow_sym and sym != allow_sym:
            continue
        if isinstance(allow_syms, (list, tuple, set)) and allow_syms and sym not in {str(x).upper().strip() for x in allow_syms}:
            continue
        base_name = str(params.get("base_strategy", strat_name))
        evaluator = _STRATEGY_EVALUATORS.get(strat_name) or _STRATEGY_EVALUATORS.get(base_name)
        if evaluator is None:
            continue
        sn_l = strat_name.lower()
        _piv = str(params.get('interval', '')).lower()
        _is1d_s = (_piv == '1d' or '@1d' in sn_l or '_1d_' in sn_l or '_daily_' in sn_l) and bool(atr_1d_e) and len(c1d) >= 57
        _is4h_s = (not _is1d_s) and (_piv == '4h' or (_piv != '1h' and '@1h' not in sn_l and ('_4h_' in sn_l or '@4h' in sn_l))) and bool(atr_4h_e)
        _is_wick_1h_s = (_is_wick_only and ('@1h' in sn_l or _piv == '1h') and ('365d' in sn_l or sn_l.startswith('wf_')) and bool(atr_1h_e))
        if not htf_ok and not _is4h_s and not _is1d_s and not _is_wick_1h_s:
            continue
        if _is1d_s:
            _dx1d_arr, _, _ = adx(h1d, l1d, cl1d, 14)
            _dx1d = _last_finite(_dx1d_arr) or 22.0
            _s_reg_1d = "STRONG_TREND" if _dx1d >= 25.0 else "MODERATE_TREND"
            _hit1d = _side1d = None
            for _cand_s in ("LONG", "SHORT"):
                _sr = {**regime_info, "regime": _s_reg_1d, "htf_bias": "BULL" if _cand_s == "LONG" else "BEAR", "adx_1h": float(_dx1d)}
                _th = evaluator(_cand_s, o1d, h1d, l1d, cl1d, v1d, _sr, params)
                if _th is not None:
                    _hit1d, _side1d, s_regime, s_regime_info = _th, _cand_s, _s_reg_1d, _sr
                    break
            if _hit1d is None or _side1d is None:
                continue
            s_side = _side1d
            if btc_gate and sym != "BTCUSDT":
                if s_side == "LONG" and bool(btc_gate.get("block_alt_long")): continue
                if s_side == "SHORT" and bool(btc_gate.get("block_alt_short")): continue
            _iok, _iveto, s_intel_delta, s_intel_tags = evaluate_intel_adjustment(s_side, intel)
            if not _iok: continue
            tf_lbl, op_a, hi_a, lo_a, cl_a, vo_a, e_atr, e_px, hit = '1d', o1d, h1d, l1d, cl1d, v1d, atr_1d_e, float(cl1d[-1]), _hit1d
        elif _is4h_s and base_name == "rsi_bb_mean_reversion_v1":
            if atr_4h_e and (float(h4h[-1]) - float(l4h[-1])) > 3.2 * float(atr_4h_e):
                continue
            _dx4_arr, _, _ = adx(h4h, l4h, cl4h, 14)
            _dx4 = _last_finite(_dx4_arr)
            if _dx4 is None: continue
            _s_reg_4 = "STRONG_TREND" if _dx4 >= 25.0 else ("MODERATE_TREND" if _dx4 >= 18.0 else "WEAK_TREND")
            _hit_r = _side_r = None
            for _cand_s in ("LONG", "SHORT"):
                _sr = {**regime_info, "regime": _s_reg_4, "htf_bias": "BULL" if _cand_s == "LONG" else "BEAR", "adx_1h": float(_dx4)}
                _th = evaluator(_cand_s, o4h, h4h, l4h, cl4h, v4h, _sr, params)
                if _th is not None:
                    _hit_r, _side_r, s_regime, s_regime_info = _th, _cand_s, _s_reg_4, _sr
                    break
            if _hit_r is None or _side_r is None:
                continue
            s_side = _side_r
            if btc_gate and sym != "BTCUSDT":
                if s_side == "LONG" and bool(btc_gate.get("block_alt_long")): continue
                if s_side == "SHORT" and bool(btc_gate.get("block_alt_short")): continue
            _iok, _iveto, s_intel_delta, s_intel_tags = evaluate_intel_adjustment(s_side, intel)
            if not _iok: continue
            tf_lbl, op_a, hi_a, lo_a, cl_a, vo_a, e_atr, e_px, hit = '4h', o4h, h4h, l4h, cl4h, v4h, atr_4h_e, float(cl4h[-1]), _hit_r
        elif _is4h_s and base_name == "donch12_4h_v1":
            if len(cl4h) < 110 or not atr_4h_e:
                continue
            _dx4_arr, _, _ = adx(h4h, l4h, cl4h, 14)
            _dx4 = _last_finite(_dx4_arr)
            if _dx4 is None or _dx4 < float(params.get("adx_min", 30.0)):
                continue
            _hit_d = _side_d = None
            for _cand_s in ("LONG", "SHORT"):
                _sr = {**regime_info, "regime": "STRONG_TREND", "htf_bias": "BULL" if _cand_s == "LONG" else "BEAR", "adx_1h": float(_dx4)}
                _th = evaluator(_cand_s, o4h, h4h, l4h, cl4h, v4h, _sr, params)
                if _th is not None:
                    _hit_d, _side_d, s_regime, s_regime_info = _th, _cand_s, "STRONG_TREND", _sr
                    break
            if _hit_d is None or _side_d is None:
                continue
            s_side = _side_d
            if btc_gate and sym != "BTCUSDT":
                if s_side == "LONG" and bool(btc_gate.get("block_alt_long")): continue
                if s_side == "SHORT" and bool(btc_gate.get("block_alt_short")): continue
            _iok, _iveto, s_intel_delta, s_intel_tags = evaluate_intel_adjustment(s_side, intel)
            if not _iok: continue
            tf_lbl, op_a, hi_a, lo_a, cl_a, vo_a, e_atr, e_px, hit = '4h', o4h, h4h, l4h, cl4h, v4h, atr_4h_e, float(cl4h[-1]), _hit_d
        elif base_name == "lnny_adx40_1h_v1":
            if len(cl1h) < 210 or not atr_1h_e or not c1h:
                continue
            _cb = c1h[-1]
            _raw_ts = _cb.get("open_time") or _cb.get("open_time_ms") or _cb.get("timestamp") or _cb.get("time") or _cb.get("ts") or 0
            try:
                _ts_f = float(_raw_ts)
                _ts_sec = _ts_f / 1000.0 if _ts_f > 1e12 else _ts_f
                _b_hr = datetime.fromtimestamp(_ts_sec, tz=timezone.utc).hour if _ts_sec > 0 else -1
            except Exception:
                _b_hr = -1
            if not (8 <= _b_hr < 24):
                continue
            _dx1_arr, _, _ = adx(h1h, l1h, cl1h, 14)
            _dx1 = _last_finite(_dx1_arr)
            if _dx1 is None or _dx1 < float(params.get("adx_min", 40.0)):
                continue
            _hit_l = _side_l = None
            for _cand_s in ("LONG", "SHORT"):
                _sr = {**regime_info, "regime": "STRONG_TREND", "htf_bias": "BULL" if _cand_s == "LONG" else "BEAR", "adx_1h": float(_dx1)}
                _th = evaluator(_cand_s, o1h, h1h, l1h, cl1h, v1h, _sr, params)
                if _th is not None:
                    _hit_l, _side_l, s_regime, s_regime_info = _th, _cand_s, "STRONG_TREND", _sr
                    break
            if _hit_l is None or _side_l is None:
                continue
            s_side = _side_l
            if btc_gate and sym != "BTCUSDT":
                if s_side == "LONG" and bool(btc_gate.get("block_alt_long")): continue
                if s_side == "SHORT" and bool(btc_gate.get("block_alt_short")): continue
            _iok, _iveto, s_intel_delta, s_intel_tags = evaluate_intel_adjustment(s_side, intel)
            if not _iok: continue
            tf_lbl, op_a, hi_a, lo_a, cl_a, vo_a, e_atr, e_px, hit = '1h', o1h, h1h, l1h, cl1h, v1h, atr_1h_e, float(cl1h[-1]), _hit_l
        elif _is4h_s:
            if atr_4h_e and (float(h4h[-1]) - float(l4h[-1])) > 3.2 * float(atr_4h_e):
                continue
            _e20_4 = _last_finite(ema(cl4h, 20))
            _e50_4 = _last_finite(ema(cl4h, 50))
            _dx4_arr, _, _ = adx(h4h, l4h, cl4h, 14)
            _dx4 = _last_finite(_dx4_arr)
            if _e20_4 is None or _e50_4 is None or _e20_4 == _e50_4:
                continue
            s_side = "LONG" if _e20_4 > _e50_4 else "SHORT"
            if btc_gate and sym != "BTCUSDT":
                if s_side == "LONG" and bool(btc_gate.get("block_alt_long")):
                    continue
                if s_side == "SHORT" and bool(btc_gate.get("block_alt_short")):
                    continue
            _iok, _iveto, s_intel_delta, s_intel_tags = evaluate_intel_adjustment(s_side, intel)
            if not _iok:
                continue
            s_regime = "STRONG_TREND" if (_dx4 is not None and _dx4 >= 25.0) else ("MODERATE_TREND" if (_dx4 is not None and _dx4 >= 18.0) else "WEAK_TREND")
            s_regime_info = {**regime_info, "regime": s_regime, "htf_bias": "BULL" if s_side == "LONG" else "BEAR", "adx_1h": float(_dx4) if _dx4 is not None else float(regime_info.get("adx_1h") or 0.0)}
        elif _is_wick_1h_s:
            _e20_1 = _last_finite(ema(cl1h, 20))
            _e50_1 = _last_finite(ema(cl1h, 50))
            _dx1_arr, _, _ = adx(h1h, l1h, cl1h, 14)
            _dx1 = _last_finite(_dx1_arr)
            if _e20_1 is None or _e50_1 is None or _e20_1 == _e50_1:
                continue
            s_side = "LONG" if _e20_1 > _e50_1 else "SHORT"
            if btc_gate and sym != "BTCUSDT":
                if s_side == "LONG" and bool(btc_gate.get("block_alt_long")):
                    continue
                if s_side == "SHORT" and bool(btc_gate.get("block_alt_short")):
                    continue
            _iok, _iveto, s_intel_delta, s_intel_tags = evaluate_intel_adjustment(s_side, intel)
            if not _iok:
                continue
            s_regime = "STRONG_TREND" if (_dx1 is not None and _dx1 >= 25.0) else ("MODERATE_TREND" if (_dx1 is not None and _dx1 >= 18.0) else "WEAK_TREND")
            s_regime_info = {**regime_info, "regime": s_regime, "htf_bias": "BULL" if s_side == "LONG" else "BEAR", "adx_1h": float(_dx1) if _dx1 is not None else float(regime_info.get("adx_1h") or 0.0)}
        else:
            if side is None:
                continue
            s_side, s_regime, s_regime_info, s_intel_delta, s_intel_tags = side, regime, regime_info, intel_delta, intel_tags
        if _is1d_s or (_is4h_s and base_name == 'rsi_bb_mean_reversion_v1'):
            pass
        elif _is4h_s:
            tf_lbl, op_a, hi_a, lo_a, cl_a, vo_a, e_atr, e_px = '4h', o4h, h4h, l4h, cl4h, v4h, atr_4h_e, float(cl4h[-1])
        elif ('_1h_' in sn_l or '@1h' in sn_l or str(params.get('interval', '')) == '1h') and atr_1h_e:
            tf_lbl, op_a, hi_a, lo_a, cl_a, vo_a, e_atr, e_px = '1h', o1h, h1h, l1h, cl1h, v1h, atr_1h_e, float(cl1h[-1])
        else:
            tf_lbl, op_a, hi_a, lo_a, cl_a, vo_a, e_atr, e_px = '15m', o15, h15, l15, cl15, v15, atr_15, float(cl15[-1])
        if _is1d_s or (_is4h_s and base_name == 'rsi_bb_mean_reversion_v1'):
            pass
        elif evaluator in (_eval_funding_mean_reversion, _eval_oi_divergence_continuation):
            hit = evaluator(s_side, op_a, hi_a, lo_a, cl_a, vo_a, s_regime_info, params, intel=intel)
        elif evaluator is _eval_btc_relative_strength:
            hit = None if sym == 'BTCUSDT' else evaluator(s_side, op_a, hi_a, lo_a, cl_a, vo_a, s_regime_info, params, btc_candles_15m=b15_closed)
        else:
            hit = evaluator(s_side, op_a, hi_a, lo_a, cl_a, vo_a, s_regime_info, params)
        if hit is None:
            continue
        levels = compute_trade_levels(s_side, e_px, e_atr, params)
        if levels is None:
            continue
        base_score, breakdown = _score_candidate(
            regime_info=s_regime_info, vol_ratio=float(hit["vol_ratio"]),
            timing_points=float(hit["timing_pts"]), net_rr_tp2=float(levels["net_rr_tp2"]),
            cm=hit["cm"], side=s_side,
        )
        score = max(0, min(100, base_score + s_intel_delta))
        if score < (60 if _is4h_s else 65):
            continue
        tier = "STRONG" if (score >= 78 and s_regime == "STRONG_TREND" and float(hit["vol_ratio"]) >= 1.2 and float(levels["net_rr_tp2"]) >= 2.0) else "PRACTICE"
        expires_at = (datetime.fromtimestamp(ref_ms / 1000.0, tz=timezone.utc) + timedelta(seconds=SIGNAL_TTL_SECONDS)).isoformat(timespec="seconds")
        cand = {
            "symbol": sym, "side": s_side, "timeframe": tf_lbl, "exec_mode": str(strat.get("exec_mode") or "TAKER").upper(), "tier": tier, "score": int(score),
            "entry_low": levels["entry_low"], "entry_high": levels["entry_high"],
            "stop_loss": levels["stop_loss"], "tp1": levels["tp1"], "tp2": levels["tp2"],
            "rr": levels["rr"], "expires_at": expires_at,
            "strategy_name": strat_name, "technique_name": technique,
            "base_strategy": base_name, "params": dict(params),
            "regime": s_regime, "rules_matched": list(hit["rules"]) + list(s_intel_tags),
            "score_breakdown": {
                **breakdown, "intel_delta": s_intel_delta, "intel_tags": s_intel_tags,
                "net_rr_tp2": levels["net_rr_tp2"], "stop_dist_pct": levels["stop_dist_pct"],
                "adx_1h": s_regime_info["adx_1h"], "volume_ratio": round(float(hit["vol_ratio"]), 3),
            },
        }
        if best is None or cand["score"] > best["score"]:
            best = cand
    return best, None


def evaluate_symbol(
    symbol: str,
    candles_15m: list[dict[str, Any]],
    candles_1h: list[dict[str, Any]],
    candles_4h: list[dict[str, Any]],
    *,
    strategies: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    now_ms: int | None = None,
    btc_gate: dict[str, Any] | None = None,
    intel: dict[str, Any] | None = None,
    btc_candles_15m: list[dict[str, Any]] | None = None,
    candles_1d: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    return evaluate_symbol_with_reason(
        symbol, candles_15m, candles_1h, candles_4h,
        strategies=strategies, now_ms=now_ms, btc_gate=btc_gate,
        intel=intel, btc_candles_15m=btc_candles_15m, candles_1d=candles_1d,
    )[0]


def persist_signal(
    conn: sqlite3.Connection,
    account_id: str,
    signal: dict[str, Any],
    *,
    time_machine: dict[str, Any] | None = None,
    allow_fast_track: bool = False,
) -> int:
    """Insert a signal strictly respecting A/B isolation (rejects PRACTICE for Account B)."""
    acct = account_id.upper().strip()
    if acct not in {"A", "B"}:
        raise ValueError(f"Invalid account_id: {account_id!r}")

    tier = str(signal.get("tier", "")).upper().strip()
    if tier not in {"STRONG", "PRACTICE"}:
        raise ValueError(f"Invalid signal tier: {tier!r}")

    if acct == "B" and tier != "STRONG" and not allow_fast_track:
        raise ValueError("Account B accepts STRONG signals only; PRACTICE signals are rejected.")

    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cur = conn.execute(
        """
        INSERT INTO signals (
            account_id, symbol, side, timeframe, tier, score,
            entry_low, entry_high, stop_loss, tp1, tp2, rr,
            status, strategy_name, technique_name, regime,
            rules_matched_json, score_breakdown_json, time_machine_json,
            expires_at, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            acct,
            str(signal["symbol"]).upper().strip(),
            str(signal["side"]).upper().strip(),
            str(signal.get("timeframe", "15m")),
            tier,
            int(signal["score"]),
            float(signal["entry_low"]),
            float(signal["entry_high"]),
            float(signal["stop_loss"]),
            float(signal["tp1"]) if signal.get("tp1") is not None else None,
            float(signal["tp2"]) if signal.get("tp2") is not None else None,
            float(signal["rr"]) if signal.get("rr") is not None else None,
            str(signal.get("strategy_name", "")),
            str(signal.get("technique_name", "")),
            str(signal.get("regime", "")),
            json.dumps(signal.get("rules_matched", []), separators=(",", ":")),
            json.dumps(signal.get("score_breakdown", {}), sort_keys=True, separators=(",", ":")),
            json.dumps(time_machine or {}, sort_keys=True, separators=(",", ":")),
            signal.get("expires_at"),
            created_at,
        ),
    )
    return int(cur.lastrowid or 0)
