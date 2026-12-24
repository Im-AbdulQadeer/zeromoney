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
            "ema_fast": 20,
            "ema_slow": 50,
            "adx_min": 20.0,
            "rsi_long_min": 42.0,
            "rsi_long_max": 62.0,
            "rsi_short_min": 38.0,
            "rsi_short_max": 58.0,
            "atr_sl_mult": 1.5,
            "tp1_rr": 1.5,
            "tp2_rr": 2.5,
        },
    },
    {
        "name": "donchian_breakout_v1",
        "technique_name": "Breakout + Volume Surge",
        "params": {
            "channel_len": 20,
            "adx_min": 22.0,
            "volume_mult_min": 1.5,
            "atr_sl_mult": 1.8,
            "tp1_rr": 1.6,
            "tp2_rr": 3.0,
        },
    },
    {
        "name": "bb_squeeze_momentum_v1",
        "technique_name": "Volatility Squeeze Expansion",
        "params": {
            "bb_len": 20,
            "bb_std": 2.0,
            "kc_len": 20,
            "kc_mult": 1.5,
            "adx_min": 18.0,
            "rsi_mid": 50.0,
            "atr_sl_mult": 1.6,
            "tp1_rr": 1.5,
            "tp2_rr": 2.8,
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
    tp2_rr = max(2.2, min(float(cfg.get("tp2_rr", 2.5)), 4.0))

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


_STRATEGY_EVALUATORS = {
    "mtf_ema_pullback_v1": _eval_mtf_ema_pullback,
    "donchian_breakout_v1": _eval_donchian_breakout,
    "bb_squeeze_momentum_v1": _eval_bb_squeeze_momentum,
}


def evaluate_symbol(
    symbol: str,
    candles_15m: list[dict[str, Any]],
    candles_1h: list[dict[str, Any]],
    candles_4h: list[dict[str, Any]],
    *,
    strategies: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    now_ms: int | None = None,
) -> dict[str, Any] | None:
    """Evaluate closed MTF candles across active strategies and return the best signal or None."""
    ref_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    c15 = drop_unclosed_candles(candles_15m, now_ms=ref_ms)
    c1h = drop_unclosed_candles(candles_1h, now_ms=ref_ms)
    c4h = drop_unclosed_candles(candles_4h, now_ms=ref_ms)

    if len(c15) < 55 or len(c1h) < 55 or len(c4h) < 55:
        return None

    regime_info = classify_regime(c1h, c4h, now_ms=ref_ms)
    regime = str(regime_info["regime"])
    htf_bias = str(regime_info["htf_bias"])

    if regime in {"CHOPPY_RANGE", "HIGH_VOL_SPIKE"} or htf_bias not in {"BULL", "BEAR"}:
        return None

    side = "LONG" if htf_bias == "BULL" else "SHORT"
    opens, highs, lows, closes, volumes = _extract_ohlcv(c15)
    atr_15 = _last_finite(atr(highs, lows, closes, 14))
    entry = float(closes[-1])
    if atr_15 is None or atr_15 <= 0.0 or entry <= 0.0:
        return None

    active_strategies = strategies if strategies is not None else DEFAULT_STRATEGIES
    best: dict[str, Any] | None = None

    for strat in active_strategies:
        strat_name = str(strat.get("name", "")).strip()
        technique = str(strat.get("technique_name", strat_name)).strip()
        params = strat.get("params") or {}
        if not isinstance(params, dict):
            continue

        evaluator = _STRATEGY_EVALUATORS.get(strat_name) or _STRATEGY_EVALUATORS.get(str(params.get("base_strategy", "")))
        if evaluator is None:
            continue

        hit = evaluator(side, opens, highs, lows, closes, volumes, regime_info, params)
        if hit is None:
            continue

        levels = compute_trade_levels(side, entry, atr_15, params)
        if levels is None:
            continue

        score, breakdown = _score_candidate(
            regime_info=regime_info,
            vol_ratio=float(hit["vol_ratio"]),
            timing_points=float(hit["timing_pts"]),
            net_rr_tp2=float(levels["net_rr_tp2"]),
            cm=hit["cm"],
            side=side,
        )
        if score < 65:
            continue

        if (
            score >= 78
            and regime == "STRONG_TREND"
            and float(hit["vol_ratio"]) >= 1.2
            and float(levels["net_rr_tp2"]) >= 2.0
        ):
            tier = "STRONG"
        else:
            tier = "PRACTICE"

        expires_at = (
            datetime.fromtimestamp(ref_ms / 1000.0, tz=timezone.utc) + timedelta(seconds=SIGNAL_TTL_SECONDS)
        ).isoformat(timespec="seconds")

        candidate = {
            "symbol": symbol.upper().strip(),
            "side": side,
            "timeframe": "15m",
            "tier": tier,
            "score": int(score),
            "entry_low": levels["entry_low"],
            "entry_high": levels["entry_high"],
            "stop_loss": levels["stop_loss"],
            "tp1": levels["tp1"],
            "tp2": levels["tp2"],
            "rr": levels["rr"],
            "expires_at": expires_at,
            "strategy_name": strat_name,
            "technique_name": technique,
            "regime": regime,
            "rules_matched": list(hit["rules"]),
            "score_breakdown": {
                **breakdown,
                "net_rr_tp2": levels["net_rr_tp2"],
                "stop_dist_pct": levels["stop_dist_pct"],
                "adx_1h": regime_info["adx_1h"],
                "volume_ratio": round(float(hit["vol_ratio"]), 3),
            },
        }

        if best is None or candidate["score"] > best["score"]:
            best = candidate

    return best


def persist_signal(
    conn: sqlite3.Connection,
    account_id: str,
    signal: dict[str, Any],
    *,
    time_machine: dict[str, Any] | None = None,
) -> int:
    """Insert a signal strictly respecting A/B isolation (rejects PRACTICE for Account B)."""
    acct = account_id.upper().strip()
    if acct not in {"A", "B"}:
        raise ValueError(f"Invalid account_id: {account_id!r}")

    tier = str(signal.get("tier", "")).upper().strip()
    if tier not in {"STRONG", "PRACTICE"}:
        raise ValueError(f"Invalid signal tier: {tier!r}")

    if acct == "B" and tier != "STRONG":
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
