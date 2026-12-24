"""Time Machine pre-trade historical replay checker (zero lookahead, pessimistic).

Before opening a live paper trade on Account A or B, replays the coin's recent
closed 1h candles with exact fees, slippage, mandatory Stop-Loss, TP1 Profit Lock
(50% partial close + Break-Even fee-covered SL), ATR Trailing Stop, and Time-Stop.

If BOTH Stop-Loss and TP are touched inside the same bar, Stop-Loss is assumed
to hit FIRST (conservative — never inflates win rates).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.engine.indicators import adx, atr, drop_unclosed_candles, ema, rsi

TAKER_FEE_PCT = 0.0005      # 0.05% per leg (Binance USDT-M taker)
SLIPPAGE_PCT = 0.0002       # 0.02% adverse fill slippage per leg
SIM_NOTIONAL_USDT = 100.0   # Normalized fixed notional per simulated trade

MIN_CANDLES_REQUIRED = 80
DEFAULT_LOOKBACK_CANDLES = 150
DEFAULT_MAX_HOLD_BARS = 36
DEFAULT_MIN_TRADES = 4
DEFAULT_MIN_PROFIT_FACTOR = 1.15
DEFAULT_MAX_DRAWDOWN_PCT = 15.0
PROFIT_FACTOR_CAP = 99.0


def _fill_entry(raw_price: float, side: str) -> float:
    return raw_price * (1.0 + SLIPPAGE_PCT) if side == "LONG" else raw_price * (1.0 - SLIPPAGE_PCT)


def _fill_exit(raw_price: float, side: str) -> float:
    return raw_price * (1.0 - SLIPPAGE_PCT) if side == "LONG" else raw_price * (1.0 + SLIPPAGE_PCT)


def _breakeven_stop(entry_fill: float, side: str) -> float:
    buffer_pct = (2.0 * TAKER_FEE_PCT) + SLIPPAGE_PCT
    if side == "LONG":
        return entry_fill * (1.0 + buffer_pct)
    return entry_fill * (1.0 - buffer_pct)


def simulate_single_trade(
    candles: list[dict[str, Any]],
    entry_index: int,
    *,
    side: str,
    stop_dist: float,
    tp1_rr: float = 1.5,
    tp2_rr: float = 2.5,
    partial_close_pct: float = 0.5,
    trail_atr_mult: float = 1.3,
    atr_series: np.ndarray | None = None,
    max_hold_bars: int = DEFAULT_MAX_HOLD_BARS,
    notional: float = SIM_NOTIONAL_USDT,
) -> dict[str, Any] | None:
    """Simulate one trade starting at candles[entry_index]['open'] (next-bar fill).

    Uses pessimistic intra-bar ordering: SL check ALWAYS runs before TP checks.
    """
    if side not in {"LONG", "SHORT"}:
        return None
    if entry_index < 0 or entry_index >= len(candles):
        return None
    if not (math.isfinite(stop_dist) and stop_dist > 0.0 and notional > 0.0):
        return None

    raw_entry = float(candles[entry_index]["open"])
    if not (math.isfinite(raw_entry) and raw_entry > 0.0):
        return None

    entry_fill = _fill_entry(raw_entry, side)
    qty = notional / entry_fill
    remaining_qty = qty
    fees_paid = qty * entry_fill * TAKER_FEE_PCT
    realized_gross = 0.0
    profit_locked = False
    partial_pct = max(0.0, min(0.9, float(partial_close_pct)))

    if side == "LONG":
        stop_loss = entry_fill - stop_dist
        tp1 = entry_fill + tp1_rr * stop_dist
        tp2 = entry_fill + tp2_rr * stop_dist
        if stop_loss <= 0.0:
            return None
    else:
        stop_loss = entry_fill + stop_dist
        tp1 = entry_fill - tp1_rr * stop_dist
        tp2 = entry_fill - tp2_rr * stop_dist
        if tp2 <= 0.0:
            return None

    last_bar = min(len(candles) - 1, entry_index + max(1, int(max_hold_bars)) - 1)
    exit_index = last_bar
    exit_reason = "TIME_STOP"
    exit_fill_last = _fill_exit(float(candles[last_bar]["close"]), side)
    max_adverse_pct = 0.0

    for j in range(entry_index, last_bar + 1):
        bar = candles[j]
        hi = float(bar["high"])
        lo = float(bar["low"])
        cl = float(bar["close"])

        if side == "LONG":
            adverse = max(0.0, (entry_fill - lo) / entry_fill * 100.0)
        else:
            adverse = max(0.0, (hi - entry_fill) / entry_fill * 100.0)
        if adverse > max_adverse_pct:
            max_adverse_pct = adverse

        # 1) PESSIMISTIC STOP-LOSS CHECK FIRST (runs before TP1/TP2!)
        sl_hit = (lo <= stop_loss) if side == "LONG" else (hi >= stop_loss)
        if sl_hit:
            fill = _fill_exit(stop_loss, side)
            if side == "LONG":
                realized_gross += (fill - entry_fill) * remaining_qty
            else:
                realized_gross += (entry_fill - fill) * remaining_qty
            fees_paid += remaining_qty * fill * TAKER_FEE_PCT
            remaining_qty = 0.0
            exit_index = j
            exit_fill_last = fill
            exit_reason = "BREAKEVEN_LOCK" if profit_locked else "STOP_LOSS"
            break

        # 2) TP1 partial close + Profit Lock (Break-Even stop shift)
        if not profit_locked:
            tp1_hit = (hi >= tp1) if side == "LONG" else (lo <= tp1)
            if tp1_hit and partial_pct > 0.0:
                close_qty = remaining_qty * partial_pct
                fill_tp1 = _fill_exit(tp1, side)
                if side == "LONG":
                    realized_gross += (fill_tp1 - entry_fill) * close_qty
                else:
                    realized_gross += (entry_fill - fill_tp1) * close_qty
                fees_paid += close_qty * fill_tp1 * TAKER_FEE_PCT
                remaining_qty = max(0.0, remaining_qty - close_qty)
                profit_locked = True
                be_sl = _breakeven_stop(entry_fill, side)
                if side == "LONG":
                    stop_loss = max(stop_loss, be_sl)
                else:
                    stop_loss = min(stop_loss, be_sl)

        # 3) TP2 runner target
        tp2_hit = (hi >= tp2) if side == "LONG" else (lo <= tp2)
        if tp2_hit and remaining_qty > 0.0:
            fill_tp2 = _fill_exit(tp2, side)
            if side == "LONG":
                realized_gross += (fill_tp2 - entry_fill) * remaining_qty
            else:
                realized_gross += (entry_fill - fill_tp2) * remaining_qty
            fees_paid += remaining_qty * fill_tp2 * TAKER_FEE_PCT
            remaining_qty = 0.0
            exit_index = j
            exit_fill_last = fill_tp2
            exit_reason = "TP2"
            break

        # 4) ATR Trailing Stop update for subsequent bars (only once profit is locked)
        if profit_locked and atr_series is not None and j < len(atr_series):
            atr_val = float(atr_series[j])
            if math.isfinite(atr_val) and atr_val > 0.0:
                if side == "LONG":
                    stop_loss = max(stop_loss, cl - trail_atr_mult * atr_val)
                else:
                    stop_loss = min(stop_loss, cl + trail_atr_mult * atr_val)

    # Close any remaining position at TIME_STOP candle close
    if remaining_qty > 0.0:
        fill = _fill_exit(float(candles[last_bar]["close"]), side)
        if side == "LONG":
            realized_gross += (fill - entry_fill) * remaining_qty
        else:
            realized_gross += (entry_fill - fill) * remaining_qty
        fees_paid += remaining_qty * fill * TAKER_FEE_PCT
        remaining_qty = 0.0
        exit_fill_last = fill
        exit_reason = "TIME_STOP"

    net_pnl = realized_gross - fees_paid
    return {
        "entry_index": entry_index,
        "exit_index": exit_index,
        "side": side,
        "entry_fill": round(entry_fill, 8),
        "exit_fill": round(exit_fill_last, 8),
        "exit_reason": exit_reason,
        "profit_locked": profit_locked,
        "gross_pnl": round(realized_gross, 6),
        "fees": round(fees_paid, 6),
        "net_pnl": round(net_pnl, 6),
        "max_adverse_pct": round(max_adverse_pct, 4),
    }


def evaluate_replay_stats(
    trades: list[dict[str, Any]],
    *,
    min_trades: int = DEFAULT_MIN_TRADES,
    min_profit_factor: float = DEFAULT_MIN_PROFIT_FACTOR,
    max_drawdown_pct: float = DEFAULT_MAX_DRAWDOWN_PCT,
    starting_equity: float = SIM_NOTIONAL_USDT,
) -> dict[str, Any]:
    """Summarize simulated replay trades and apply strict edge pass/fail gate."""
    count = len(trades)
    if count == 0:
        return {
            "passed": True,
            "trades_tested": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "net_pnl": 0.0,
            "total_fees": 0.0,
            "max_drawdown_pct": 0.0,
            "max_adverse_pct": 0.0,
            "reason": "no_prior_samples_neutral",
        }

    wins = 0
    losses = 0
    gross_profit = 0.0
    gross_loss = 0.0
    net_pnl = 0.0
    total_fees = 0.0
    max_adverse = 0.0

    equity = starting_equity
    peak = starting_equity
    max_dd_pct = 0.0

    for t in trades:
        pnl = float(t["net_pnl"])
        net_pnl += pnl
        total_fees += float(t["fees"])
        adv = float(t.get("max_adverse_pct", 0.0))
        if adv > max_adverse:
            max_adverse = adv
        if pnl > 0.0:
            wins += 1
            gross_profit += pnl
        else:
            losses += 1
            gross_loss += abs(pnl)

        equity += pnl
        if equity > peak:
            peak = equity
        if peak > 0.0:
            dd = ((peak - equity) / peak) * 100.0
            if dd > max_dd_pct:
                max_dd_pct = dd

    win_rate = wins / count
    if gross_loss > 0.0:
        profit_factor = min(PROFIT_FACTOR_CAP, gross_profit / gross_loss)
    elif gross_profit > 0.0:
        profit_factor = PROFIT_FACTOR_CAP
    else:
        profit_factor = 0.0

    passed = True
    reason = "edge_confirmed"
    if count >= min_trades:
        if profit_factor < min_profit_factor:
            passed = False
            reason = f"weak_profit_factor_{profit_factor:.2f}"
        elif max_dd_pct > max_drawdown_pct:
            passed = False
            reason = f"excess_drawdown_{max_dd_pct:.2f}pct"
    else:
        reason = "insufficient_samples_neutral"

    return {
        "passed": passed,
        "trades_tested": count,
        "wins": wins,
        "losses": losses,
        "win_rate": round(win_rate, 4),
        "profit_factor": round(profit_factor, 4),
        "net_pnl": round(net_pnl, 4),
        "total_fees": round(total_fees, 4),
        "max_drawdown_pct": round(max_dd_pct, 4),
        "max_adverse_pct": round(max_adverse, 4),
        "reason": reason,
    }


def run_time_machine(
    candles_1h: list[dict[str, Any]],
    *,
    side: str,
    params: dict[str, Any] | None = None,
    lookback: int = DEFAULT_LOOKBACK_CANDLES,
    min_trades: int = DEFAULT_MIN_TRADES,
    min_profit_factor: float = DEFAULT_MIN_PROFIT_FACTOR,
    max_drawdown_pct: float = DEFAULT_MAX_DRAWDOWN_PCT,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Replay recent closed 1h candles strictly forward with zero lookahead."""
    side_u = side.upper().strip()
    if side_u not in {"LONG", "SHORT"}:
        raise ValueError(f"Invalid side: {side!r}")

    closed = drop_unclosed_candles(candles_1h, now_ms=now_ms)
    if len(closed) > lookback:
        closed = closed[-lookback:]

    if len(closed) < MIN_CANDLES_REQUIRED:
        return {
            "passed": False,
            "trades_tested": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "net_pnl": 0.0,
            "total_fees": 0.0,
            "max_drawdown_pct": 0.0,
            "max_adverse_pct": 0.0,
            "reason": "insufficient_history",
        }

    cfg = params or {}
    sl_mult = max(1.5, float(cfg.get("atr_sl_mult", 1.5)))
    tp1_rr = max(1.5, float(cfg.get("tp1_rr", 1.5)))
    tp2_rr = max(2.2, min(float(cfg.get("tp2_rr", 2.5)), 4.0))
    partial_pct = float(cfg.get("partial_close_pct", 0.5))
    trail_mult = max(1.0, float(cfg.get("trail_atr_mult", 1.3)))
    adx_min = max(18.0, float(cfg.get("adx_min", 18.0)))

    opens = np.array([float(c["open"]) for c in closed], dtype=np.float64)
    highs = np.array([float(c["high"]) for c in closed], dtype=np.float64)
    lows = np.array([float(c["low"]) for c in closed], dtype=np.float64)
    closes = np.array([float(c["close"]) for c in closed], dtype=np.float64)

    ema20 = ema(closes, 20)
    ema50 = ema(closes, 50)
    atr_arr = atr(highs, lows, closes, 14)
    rsi_arr = rsi(closes, 14)
    adx_arr, _pdi, _mdi = adx(highs, lows, closes, 14)

    trades: list[dict[str, Any]] = []
    i = 52
    limit = len(closed) - 2  # need bar i+1 to open cleanly

    while i <= limit:
        vals = (ema20[i], ema50[i], atr_arr[i], rsi_arr[i], adx_arr[i])
        if not all(math.isfinite(float(v)) for v in vals):
            i += 1
            continue

        ef = float(ema20[i])
        es = float(ema50[i])
        av = float(atr_arr[i])
        rv = float(rsi_arr[i])
        dx = float(adx_arr[i])
        cl = float(closes[i])
        op = float(opens[i])
        lo = float(lows[i])
        hi = float(highs[i])

        triggered = False
        if dx >= adx_min and av > 0.0:
            if side_u == "LONG":
                trend_ok = ef > es and cl >= ef * 0.996
                pullback_ok = min(lo, float(lows[i - 1])) <= ef * 1.008 and cl >= op
                mom_ok = 40.0 <= rv <= 72.0
                triggered = bool(trend_ok and pullback_ok and mom_ok)
            else:
                trend_ok = ef < es and cl <= ef * 1.004
                pullback_ok = max(hi, float(highs[i - 1])) >= ef * 0.992 and cl <= op
                mom_ok = 28.0 <= rv <= 60.0
                triggered = bool(trend_ok and pullback_ok and mom_ok)

        if not triggered:
            i += 1
            continue

        next_open = float(closed[i + 1]["open"])
        stop_dist = sl_mult * av
        if next_open <= 0.0 or not (0.004 <= stop_dist / next_open <= 0.060):
            i += 1
            continue

        result = simulate_single_trade(
            closed,
            i + 1,
            side=side_u,
            stop_dist=stop_dist,
            tp1_rr=tp1_rr,
            tp2_rr=tp2_rr,
            partial_close_pct=partial_pct,
            trail_atr_mult=trail_mult,
            atr_series=atr_arr,
        )
        if result is None:
            i += 1
            continue

        trades.append(result)
        i = int(result["exit_index"]) + 1  # one trade at a time (no overlap)

    return evaluate_replay_stats(
        trades,
        min_trades=min_trades,
        min_profit_factor=min_profit_factor,
        max_drawdown_pct=max_drawdown_pct,
    )
