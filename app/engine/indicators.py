"""Anti-loss quantitative technical indicators (TradingView / Wilder math).

Uses numpy float64 only — zero lookahead, closed-candle friendly, minimal RAM.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np


def drop_unclosed_candles(
    candles: list[dict[str, Any]],
    *,
    now_ms: int | None = None,
) -> list[dict[str, Any]]:
    """Return only closed candles where close_time <= now_ms (prevents repainting)."""
    if not candles:
        return []
    ref_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    closed: list[dict[str, Any]] = []
    for candle in candles:
        if not isinstance(candle, dict):
            continue
        raw_ct = candle.get("close_time")
        if raw_ct is None or isinstance(raw_ct, bool):
            continue
        try:
            close_time = int(raw_ct)
        except (TypeError, ValueError):
            continue
        if close_time <= ref_ms:
            closed.append(candle)
    return closed


def ema(values: np.ndarray | list[float], period: int) -> np.ndarray:
    """Standard SMA-seeded Exponential Moving Average matching TradingView."""
    if period < 1:
        raise ValueError(f"EMA period must be >= 1, got {period}")
    arr = np.asarray(values, dtype=np.float64)
    n = arr.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n < period:
        return out

    seed_idx = -1
    for i in range(period - 1, n):
        window = arr[i - period + 1 : i + 1]
        if np.all(np.isfinite(window)):
            out[i] = float(np.mean(window))
            seed_idx = i
            break

    if seed_idx == -1:
        return out

    alpha = 2.0 / (period + 1.0)
    one_minus = 1.0 - alpha
    for i in range(seed_idx + 1, n):
        val = arr[i]
        if math.isfinite(val):
            out[i] = alpha * val + one_minus * out[i - 1]
        else:
            out[i] = out[i - 1]
    return out


def rsi(closes: np.ndarray | list[float], period: int = 14) -> np.ndarray:
    """Wilder-smoothed Relative Strength Index (0..100)."""
    if period < 1:
        raise ValueError(f"RSI period must be >= 1, got {period}")
    arr = np.asarray(closes, dtype=np.float64)
    n = arr.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if n < period + 1:
        return out

    deltas = np.diff(arr)
    gains = np.maximum(deltas, 0.0)
    losses = np.maximum(-deltas, 0.0)

    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))

    def _calc(g: float, loss: float) -> float:
        if g == 0.0 and loss == 0.0:
            return 50.0
        if loss == 0.0:
            return 100.0
        if g == 0.0:
            return 0.0
        rs = g / loss
        return 100.0 - (100.0 / (1.0 + rs))

    out[period] = _calc(avg_gain, avg_loss)
    inv_p = 1.0 / period
    pm1 = period - 1
    for i in range(period, deltas.shape[0]):
        avg_gain = (avg_gain * pm1 + float(gains[i])) * inv_p
        avg_loss = (avg_loss * pm1 + float(losses[i])) * inv_p
        out[i + 1] = _calc(avg_gain, avg_loss)
    return out


def atr(
    highs: np.ndarray | list[float],
    lows: np.ndarray | list[float],
    closes: np.ndarray | list[float],
    period: int = 14,
) -> np.ndarray:
    """Wilder-smoothed Average True Range."""
    if period < 1:
        raise ValueError(f"ATR period must be >= 1, got {period}")
    h = np.asarray(highs, dtype=np.float64)
    lo = np.asarray(lows, dtype=np.float64)
    c = np.asarray(closes, dtype=np.float64)
    n = min(h.shape[0], lo.shape[0], c.shape[0])
    out = np.full(n, np.nan, dtype=np.float64)
    if n < period:
        return out

    tr = np.empty(n, dtype=np.float64)
    tr[0] = max(0.0, float(h[0] - lo[0]))
    if n > 1:
        prev_c = c[:-1]
        hl = h[1:n] - lo[1:n]
        hc = np.abs(h[1:n] - prev_c[: n - 1])
        lc = np.abs(lo[1:n] - prev_c[: n - 1])
        tr[1:n] = np.maximum(hl, np.maximum(hc, lc))

    out[period - 1] = float(np.mean(tr[:period]))
    pm1 = period - 1
    inv_p = 1.0 / period
    for i in range(period, n):
        out[i] = (out[i - 1] * pm1 + float(tr[i])) * inv_p
    return out


def adx(
    highs: np.ndarray | list[float],
    lows: np.ndarray | list[float],
    closes: np.ndarray | list[float],
    period: int = 14,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wilder ADX, +DI, and -DI matching TradingView ta.dmi."""
    if period < 1:
        raise ValueError(f"ADX period must be >= 1, got {period}")
    h = np.asarray(highs, dtype=np.float64)
    lo = np.asarray(lows, dtype=np.float64)
    c = np.asarray(closes, dtype=np.float64)
    n = min(h.shape[0], lo.shape[0], c.shape[0])

    adx_vals = np.full(n, np.nan, dtype=np.float64)
    plus_di = np.full(n, np.nan, dtype=np.float64)
    minus_di = np.full(n, np.nan, dtype=np.float64)
    if n < period + 1:
        return adx_vals, plus_di, minus_di

    tr = np.zeros(n, dtype=np.float64)
    plus_dm = np.zeros(n, dtype=np.float64)
    minus_dm = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        up_move = float(h[i] - h[i - 1])
        down_move = float(lo[i - 1] - lo[i])
        plus_dm[i] = up_move if (up_move > down_move and up_move > 0.0) else 0.0
        minus_dm[i] = down_move if (down_move > up_move and down_move > 0.0) else 0.0
        tr[i] = max(
            float(h[i] - lo[i]),
            abs(float(h[i] - c[i - 1])),
            abs(float(lo[i] - c[i - 1])),
        )

    sm_tr = float(np.sum(tr[1 : period + 1]))
    sm_pdm = float(np.sum(plus_dm[1 : period + 1]))
    sm_mdm = float(np.sum(minus_dm[1 : period + 1]))
    dx = np.full(n, np.nan, dtype=np.float64)

    def _compute_di_dx(idx: int, s_tr: float, s_p: float, s_m: float) -> None:
        if s_tr > 0.0:
            pdi = 100.0 * (s_p / s_tr)
            mdi = 100.0 * (s_m / s_tr)
        else:
            pdi = 0.0
            mdi = 0.0
        plus_di[idx] = pdi
        minus_di[idx] = mdi
        denom = pdi + mdi
        dx[idx] = (100.0 * abs(pdi - mdi) / denom) if denom > 0.0 else 0.0

    _compute_di_dx(period, sm_tr, sm_pdm, sm_mdm)
    inv_p = 1.0 / period
    for i in range(period + 1, n):
        sm_tr = sm_tr - (sm_tr * inv_p) + float(tr[i])
        sm_pdm = sm_pdm - (sm_pdm * inv_p) + float(plus_dm[i])
        sm_mdm = sm_mdm - (sm_mdm * inv_p) + float(minus_dm[i])
        _compute_di_dx(i, sm_tr, sm_pdm, sm_mdm)

    if n < 2 * period:
        return adx_vals, plus_di, minus_di

    first_adx_idx = 2 * period - 1
    adx_vals[first_adx_idx] = float(np.mean(dx[period : first_adx_idx + 1]))
    pm1 = period - 1
    for i in range(first_adx_idx + 1, n):
        adx_vals[i] = (adx_vals[i - 1] * pm1 + float(dx[i])) * inv_p

    return adx_vals, plus_di, minus_di


def bollinger_bands(
    closes: np.ndarray | list[float],
    period: int = 20,
    num_std: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bollinger Bands (ddof=0) returning (upper, mid, lower, width_pct)."""
    if period < 1:
        raise ValueError(f"BB period must be >= 1, got {period}")
    arr = np.asarray(closes, dtype=np.float64)
    n = arr.shape[0]
    upper = np.full(n, np.nan, dtype=np.float64)
    mid = np.full(n, np.nan, dtype=np.float64)
    lower = np.full(n, np.nan, dtype=np.float64)
    width_pct = np.full(n, np.nan, dtype=np.float64)
    if n < period:
        return upper, mid, lower, width_pct

    for i in range(period - 1, n):
        window = arr[i - period + 1 : i + 1]
        m = float(np.mean(window))
        sd = float(np.std(window, ddof=0))
        u = m + num_std * sd
        lo = m - num_std * sd
        mid[i] = m
        upper[i] = u
        lower[i] = lo
        if m > 0.0:
            width_pct[i] = ((u - lo) / m) * 100.0
    return upper, mid, lower, width_pct


def keltner_channels(
    highs: np.ndarray | list[float],
    lows: np.ndarray | list[float],
    closes: np.ndarray | list[float],
    ema_period: int = 20,
    atr_period: int = 10,
    mult: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keltner Channels (EMA mid +/- mult * Wilder ATR)."""
    mid = ema(closes, ema_period)
    atr_vals = atr(highs, lows, closes, atr_period)
    n = min(mid.shape[0], atr_vals.shape[0])
    upper = np.full(n, np.nan, dtype=np.float64)
    lower = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        if math.isfinite(mid[i]) and math.isfinite(atr_vals[i]):
            upper[i] = mid[i] + mult * atr_vals[i]
            lower[i] = mid[i] - mult * atr_vals[i]
    return upper, mid[:n], lower


def donchian_prior(
    highs: np.ndarray | list[float],
    lows: np.ndarray | list[float],
    period: int = 20,
) -> tuple[float | None, float | None]:
    """Return prior (high, low) strictly EXCLUDING the latest signal bar [-1]."""
    if period < 1:
        raise ValueError(f"Donchian period must be >= 1, got {period}")
    h = np.asarray(highs, dtype=np.float64)
    lo = np.asarray(lows, dtype=np.float64)
    if h.shape[0] < period + 1 or lo.shape[0] < period + 1:
        return None, None
    prior_h = float(np.max(h[-period - 1 : -1]))
    prior_l = float(np.min(lo[-period - 1 : -1]))
    if not (math.isfinite(prior_h) and math.isfinite(prior_l)):
        return None, None
    return prior_h, prior_l


def volume_ratio_prior(volumes: np.ndarray | list[float], period: int = 20) -> float | None:
    """Return current bar volume divided by mean of prior period bars (zero lookahead)."""
    if period < 1:
        raise ValueError(f"Volume ratio period must be >= 1, got {period}")
    v = np.asarray(volumes, dtype=np.float64)
    if v.shape[0] < period + 1:
        return None
    cur_vol = float(v[-1])
    prior_mean = float(np.mean(v[-period - 1 : -1]))
    if not (math.isfinite(cur_vol) and math.isfinite(prior_mean)) or prior_mean <= 0.0:
        return None
    return cur_vol / prior_mean


def candle_metrics(open_: float, high: float, low: float, close: float) -> dict[str, float | bool]:
    """Return candle body/wick proportions, absolute range, and direction."""
    o = float(open_)
    h = float(high)
    lo = float(low)
    c = float(close)
    rng = max(0.0, h - lo)
    if rng == 0.0:
        return {
            "body_pct": 0.0,
            "upper_wick_pct": 0.0,
            "lower_wick_pct": 0.0,
            "range_abs": 0.0,
            "is_bull": bool(c >= o),
        }
    body = abs(c - o)
    upper_wick = max(0.0, h - max(o, c))
    lower_wick = max(0.0, min(o, c) - lo)
    return {
        "body_pct": min(1.0, body / rng),
        "upper_wick_pct": min(1.0, upper_wick / rng),
        "lower_wick_pct": min(1.0, lower_wick / rng),
        "range_abs": rng,
        "is_bull": bool(c >= o),
    }
