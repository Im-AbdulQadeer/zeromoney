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

from app.engine.indicators import adx, atr, bollinger_bands, donchian_prior, drop_unclosed_candles, ema, keltner_channels, rsi

TAKER_FEE_PCT = 0.0005
MAKER_FEE_PCT = 0.0002      # 0.05% per leg (Binance USDT-M taker)
SLIPPAGE_PCT = 0.0002       # 0.02% adverse fill slippage per leg
SIM_NOTIONAL_USDT = 100.0   # Normalized fixed notional per simulated trade

MIN_CANDLES_REQUIRED = 80
DEFAULT_LOOKBACK_CANDLES = 150
DEFAULT_MAX_HOLD_BARS = 24
DEFAULT_MIN_TRADES = 4
DEFAULT_MIN_PROFIT_FACTOR = 1.15
DEFAULT_MAX_DRAWDOWN_PCT = 15.0
PROFIT_FACTOR_CAP = 99.0


def _fill_entry(raw_price: float, side: str, *, maker: bool = False) -> float:
    if maker:
        return raw_price
    return raw_price * (1.0 + SLIPPAGE_PCT) if side == "LONG" else raw_price * (1.0 - SLIPPAGE_PCT)


def _fill_exit(raw_price: float, side: str) -> float:
    return raw_price * (1.0 - SLIPPAGE_PCT) if side == "LONG" else raw_price * (1.0 + SLIPPAGE_PCT)


def _breakeven_stop(entry_fill: float, side: str, *, entry_fee_pct: float = TAKER_FEE_PCT) -> float:
    buffer_pct = entry_fee_pct + TAKER_FEE_PCT + SLIPPAGE_PCT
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
    maker_entry: bool = False,
    gap_stops: bool = False,
    soft_locks: bool = False,
    locked_hold_bars: int | None = None,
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

    entry_fee_pct = MAKER_FEE_PCT if maker_entry else TAKER_FEE_PCT
    entry_fill = _fill_entry(raw_entry, side, maker=maker_entry)
    qty = notional / entry_fill
    remaining_qty = qty
    fees_paid = qty * entry_fill * entry_fee_pct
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
    _hard_cap = last_bar
    if locked_hold_bars:
        _hard_cap = max(last_bar, min(len(candles) - 1, entry_index + int(locked_hold_bars) - 1))
    lock_index: int | None = None
    _sd0 = float(stop_dist)
    _cost_u = entry_fill * (MAKER_FEE_PCT + TAKER_FEE_PCT + SLIPPAGE_PCT)
    exit_index = last_bar
    exit_reason = "TIME_STOP"
    exit_fill_last = _fill_exit(float(candles[last_bar]["close"]), side)
    max_adverse_pct = 0.0

    for j in range(entry_index, _hard_cap + 1):
        if j > last_bar:
            break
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
            _raw_stop = stop_loss
            if gap_stops:
                _bo = float(bar["open"])
                _raw_stop = min(stop_loss, _bo) if side == "LONG" else max(stop_loss, _bo)
            fill = _fill_exit(_raw_stop, side)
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
                be_sl = _breakeven_stop(entry_fill, side, entry_fee_pct=entry_fee_pct)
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

        if soft_locks and _sd0 > 0.0:
            _best = hi if side == "LONG" else lo
            _r = ((_best - entry_fill) if side == "LONG" else (entry_fill - _best)) / _sd0
            _off = None
            if _r >= 3.0:
                _off = max(2.0 * _sd0, _cost_u * 1.4)
            elif _r >= 2.0:
                _off = max(1.0 * _sd0, _cost_u * 1.4)
            elif (not profit_locked) and _r >= 1.0:
                _off = max(0.50 * _sd0, _cost_u * 1.4)
            if _off is not None:
                _soft = (entry_fill + _off) if side == "LONG" else (entry_fill - _off)
                if (side == "LONG" and _soft > stop_loss) or (side == "SHORT" and _soft < stop_loss):
                    stop_loss = _soft

        if profit_locked and locked_hold_bars:
            last_bar = max(last_bar, min(len(candles) - 1, entry_index + int(locked_hold_bars) - 1))
        if lock_index is None and ((side == "LONG" and stop_loss >= entry_fill) or (side == "SHORT" and stop_loss <= entry_fill)):
            lock_index = j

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
        exit_index = last_bar

    net_pnl = realized_gross - fees_paid
    return {
        "entry_index": entry_index,
        "exit_index": exit_index,
        "side": side,
        "entry_fill": round(entry_fill, 8),
        "exit_fill": round(exit_fill_last, 8),
        "exit_reason": exit_reason,
        "profit_locked": profit_locked,
        "lock_index": lock_index,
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
    strict_min_samples: bool = False,
) -> dict[str, Any]:
    """Summarize simulated replay trades and apply strict edge pass/fail gate."""
    count = len(trades)
    if count == 0:
        return {
            "passed": not strict_min_samples, "trades_tested": 0, "wins": 0, "losses": 0,
            "win_rate": 0.0, "profit_factor": 0.0, "net_pnl": 0.0, "total_fees": 0.0,
            "max_drawdown_pct": 0.0, "max_adverse_pct": 0.0,
            "reason": f"insufficient_samples_0_lt_{min_trades}" if strict_min_samples else "no_prior_samples_neutral",
        }
    wins = losses = 0
    gp = gl = net_pnl = total_fees = max_adv = 0.0
    eq = peak = starting_equity
    max_dd = 0.0
    for t in trades:
        p = float(t["net_pnl"])
        net_pnl += p
        total_fees += float(t.get("fees", 0.0))
        max_adv = max(max_adv, float(t.get("max_adverse_pct", 0.0)))
        if p > 0.0:
            wins += 1; gp += p
        else:
            losses += 1; gl += abs(p)
        eq += p
        peak = max(peak, eq)
        if peak > 0.0:
            max_dd = max(max_dd, ((peak - eq) / peak) * 100.0)
    pf = min(PROFIT_FACTOR_CAP, gp / gl) if gl > 0.0 else (PROFIT_FACTOR_CAP if gp > 0.0 else 0.0)
    passed, reason = True, "edge_confirmed"
    if count >= min_trades:
        if pf < min_profit_factor:
            passed, reason = False, f"weak_profit_factor_{pf:.2f}"
        elif max_dd > max_drawdown_pct:
            passed, reason = False, f"excess_drawdown_{max_dd:.2f}pct"
    elif strict_min_samples:
        passed, reason = False, f"insufficient_samples_{count}_lt_{min_trades}"
    elif count >= 2 and net_pnl < 0.0 and pf < 0.75:
        passed, reason = False, f"negative_sample_pf_{pf:.2f}"
    else:
        reason = "insufficient_samples_neutral"
    return {
        "passed": passed, "trades_tested": count, "wins": wins, "losses": losses,
        "win_rate": round(wins / count, 4), "profit_factor": round(pf, 4),
        "net_pnl": round(net_pnl, 4), "total_fees": round(total_fees, 4),
        "max_drawdown_pct": round(max_dd, 4), "max_adverse_pct": round(max_adv, 4),
        "reason": reason,
    }


def _resolve_strategy_family(strategy_name: str | None, params: dict[str, Any] | None) -> str:
    raw = str((params or {}).get("base_strategy") or strategy_name or "").lower()
    if "ema200" in raw:
        return "ema200_trend_pullback_v1"
    if "macd" in raw:
        return "macd_trend_continuation_v1"
    if "turtle_55" in raw:
        return "turtle_55_daily_v1"
    if "wickless" in raw:
        return "wickless_daily_v1"
    if "rsi_bb" in raw:
        return "rsi_bb_mean_reversion_v1"
    if "turtle_55" in raw:
        return "turtle_55_daily_v1"
    if "lnny_adx40" in raw or "lnny" in raw:
        return "lnny_adx40_1h_v1"
    if "donch12" in raw:
        return "donch12_4h_v1"
    if "turtle" in raw:
        return "donchian_4h_turtle_v1"
    if "sweep" in raw or "reclaim" in raw:
        return "liquidity_sweep_reclaim_v1"
    if "donchian" in raw:
        return "donchian_breakout_v1"
    if "squeeze" in raw or "bb_" in raw:
        return "bb_squeeze_momentum_v1"
    if not raw or "ema" in raw or "pullback" in raw:
        return "mtf_ema_pullback_v1"
    return "unsupported"


def _macd_hist_tm(closes: np.ndarray) -> np.ndarray:
    ml = ema(closes, 12) - ema(closes, 26)
    return ml - ema(ml, 9)


def run_time_machine(
    candles_1h: list[dict[str, Any]],
    *,
    side: str,
    params: dict[str, Any] | None = None,
    strategy_name: str | None = None,
    lookback: int = DEFAULT_LOOKBACK_CANDLES,
    min_trades: int = DEFAULT_MIN_TRADES,
    min_profit_factor: float = DEFAULT_MIN_PROFIT_FACTOR,
    max_drawdown_pct: float = DEFAULT_MAX_DRAWDOWN_PCT,
    strict_min_samples: bool = False,
    maker_entry: bool = False,
    max_hold_bars: int = DEFAULT_MAX_HOLD_BARS,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Replay closed candles (1h or 4h) matching the fired strategy with zero lookahead."""
    side_u = side.upper().strip()
    if side_u not in ("LONG", "SHORT"):
        raise ValueError(f"Invalid side: {side!r}")
    family = _resolve_strategy_family(strategy_name, params)
    if family == "unsupported":
        return {"passed": False, "trades_tested": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "profit_factor": 0.0, "avg_pnl_pct": 0.0, "reason": "tm_unsupported_family", "family": family}
    eff_lb = max(lookback, 210) if family in ("ema200_trend_pullback_v1", "macd_trend_continuation_v1", "donchian_4h_turtle_v1") else lookback
    closed = drop_unclosed_candles(candles_1h, now_ms=now_ms)[-eff_lb:]
    if len(closed) < MIN_CANDLES_REQUIRED:
        return {
            "passed": False, "trades_tested": 0, "wins": 0, "losses": 0,
            "win_rate": 0.0, "profit_factor": 0.0, "net_pnl": 0.0,
            "total_fees": 0.0, "max_drawdown_pct": 0.0, "max_adverse_pct": 0.0,
            "strategy_family": family, "reason": "insufficient_history",
        }
    cfg = params or {}
    sl_mult = max(1.5, float(cfg.get("atr_sl_mult", 2.0)))
    tp1_rr = max(1.5, float(cfg.get("tp1_rr", 1.5)))
    tp2_rr = max(2.2, min(float(cfg.get("tp2_rr", 2.6)), 6.5))
    partial_pct = float(cfg.get("partial_close_pct", 0.5))
    trail_mult = max(1.0, float(cfg.get("trail_atr_mult", 1.3)))
    adx_min = max(18.0, float(cfg.get("adx_min", 18.0)))
    ch_len = int(cfg.get("channel_len", cfg.get("sweep_len", 20)))
    bb_len = int(cfg.get("bb_len", 20))
    bb_std = float(cfg.get("bb_std", 2.0))
    kc_len = int(cfg.get("kc_len", 20))
    kc_mult = float(cfg.get("kc_mult", 1.5))

    opens = np.array([float(c["open"]) for c in closed], dtype=np.float64)
    highs = np.array([float(c["high"]) for c in closed], dtype=np.float64)
    lows = np.array([float(c["low"]) for c in closed], dtype=np.float64)
    closes = np.array([float(c["close"]) for c in closed], dtype=np.float64)
    ema20, ema50 = ema(closes, 20), ema(closes, 50)
    ema200 = ema(closes, 200) if len(closed) >= 205 else None
    atr_arr, rsi_arr = atr(highs, lows, closes, 14), rsi(closes, 14)
    adx_arr, _pdi, _mdi = adx(highs, lows, closes, 14)
    bb_u = bb_l = kc_u = kc_l = hist_arr = None
    _tm_adx_arr = None
    _tm_e100 = None
    _tm_e200 = None
    _tm_vols = None
    if family in ("lnny_adx40_1h_v1", "donch12_4h_v1"):
        from app.engine.indicators import adx as _tm_adx_fn
        _tm_adx_arr = _tm_adx_fn(highs, lows, closes, 14)
        _tm_e100 = ema(closes, 100)
        _tm_e200 = ema(closes, 200)
        _tm_vols = np.array([float(c.get("quote_volume") or c.get("volume") or 0.0) for c in closed], dtype=np.float64)
    if family == "bb_squeeze_momentum_v1":
        bb_u, _bm, bb_l, _bw = bollinger_bands(closes, bb_len, bb_std)
        kc_u, _km, kc_l = keltner_channels(highs, lows, closes, kc_len, 10, kc_mult)
    elif family == "macd_trend_continuation_v1":
        hist_arr = _macd_hist_tm(closes)

    trades: list[dict[str, Any]] = []
    i, limit = 52, len(closed) - 2
    while i <= limit:
        vals = (ema20[i], ema50[i], atr_arr[i], rsi_arr[i], adx_arr[i])
        if not all(math.isfinite(float(v)) for v in vals):
            i += 1
            continue
        ef, es, av, rv, dx = float(ema20[i]), float(ema50[i]), float(atr_arr[i]), float(rsi_arr[i]), float(adx_arr[i])
        cl, op, lo, hi = float(closes[i]), float(opens[i]), float(lows[i]), float(highs[i])
        e200_v = float(ema200[i]) if (ema200 is not None and math.isfinite(float(ema200[i]))) else None
        triggered = False
        if (dx >= adx_min or family in ('rsi_bb_mean_reversion_v1', 'turtle_55_daily_v1', 'wickless_daily_v1')) and av > 0.0:
            if family == "ema200_trend_pullback_v1" and e200_v is not None:
                if side_u == "LONG":
                    triggered = bool(ef > es > e200_v and min(lo, float(lows[i - 1])) <= ef * 1.006 and cl >= ef and cl >= op and 42.0 <= rv <= 64.0)
                else:
                    triggered = bool(ef < es < e200_v and max(hi, float(highs[i - 1])) >= ef * 0.994 and cl <= ef and cl <= op and 36.0 <= rv <= 58.0)
            elif family == "macd_trend_continuation_v1" and hist_arr is not None and e200_v is not None and i >= 2:
                hp, hn = float(hist_arr[i - 1]), float(hist_arr[i])
                if math.isfinite(hp) and math.isfinite(hn):
                    if side_u == "LONG":
                        triggered = bool(cl > e200_v and ef > es and hp <= 0.0 < hn and cl >= op)
                    else:
                        triggered = bool(cl < e200_v and ef < es and hp >= 0.0 > hn and cl <= op)
            elif family == "turtle_55_daily_v1":
                ph, pl = donchian_prior(highs[: i + 1], lows[: i + 1], period=55)
                if ph is not None and pl is not None:
                    triggered = bool(cl > ph) if side_u == "LONG" else bool(cl < pl)
            elif family == "wickless_daily_v1" and i >= 51:
                rng = max(1e-12, hi - lo)
                triggered = bool(cl > op and (min(op, cl) - lo) / rng <= 0.05 and cl > es) if side_u == "LONG" else bool(cl < op and (hi - max(op, cl)) / rng <= 0.05 and cl < es)
            elif family == "rsi_bb_mean_reversion_v1":
                _bu, _bm, _bl, _bw = bollinger_bands(closes, bb_len, bb_std)
                if math.isfinite(float(_bu[i])) and math.isfinite(float(_bl[i])):
                    _rl, _rh, _amax = float(cfg.get("rsi_low", 34.0)), float(cfg.get("rsi_high", 66.0)), float(cfg.get("adx_max", 24.0))
                    if dx <= _amax:
                        triggered = bool(lo <= float(_bl[i]) and cl > float(_bl[i]) and rv <= _rl and cl >= op) if side_u == "LONG" else bool(hi >= float(_bu[i]) and cl < float(_bu[i]) and rv >= _rh and cl <= op)
            elif family == "donchian_4h_turtle_v1":
                ph, pl = donchian_prior(highs[: i + 1], lows[: i + 1], period=ch_len)
                if ph is not None and pl is not None:
                    if side_u == "LONG":
                        triggered = bool((e200_v is None or cl > e200_v) and ef > es and cl > ph and cl >= op)
                    else:
                        triggered = bool((e200_v is None or cl < e200_v) and ef < es and cl < pl and cl <= op)
            elif family == "liquidity_sweep_reclaim_v1":
                ph, pl = donchian_prior(highs[: i + 1], lows[: i + 1], period=ch_len)
                rng = max(1e-12, hi - lo)
                if ph is not None and pl is not None:
                    if side_u == "LONG":
                        triggered = bool(ef > es and lo < pl and cl > pl and cl >= op and (min(op, cl) - lo) / rng >= 0.35)
                    else:
                        triggered = bool(ef < es and hi > ph and cl < ph and cl <= op and (hi - max(op, cl)) / rng >= 0.35)
            elif family == "lnny_adx40_1h_v1":
                if i >= 205 and _tm_adx_arr is not None and _tm_e200 is not None and _tm_vols is not None:
                    _ts_r = float(closed[i].get("open_time_ms") or closed[i].get("open_time") or closed[i].get("timestamp") or 0.0)
                    _hr_ok = True
                    if _ts_r > 0.0:
                        from datetime import datetime as _dt_tm, timezone as _tz_tm
                        _hr = _dt_tm.fromtimestamp((_ts_r / 1000.0) if _ts_r > 1e11 else _ts_r, tz=_tz_tm.utc).hour
                        _hr_ok = 8 <= _hr <= 22
                    _adx_v = _tm_adx_arr[i]
                    _e200_l = _tm_e200[i]
                    _vsma = float(np.mean(_tm_vols[i - 20 : i]))
                    ph, pl = donchian_prior(highs[: i + 1], lows[: i + 1], period=20)
                    _adx_min = float(cfg.get("adx_min", 40.0))
                    _vol_m = float(cfg.get("vol_mult", 1.8))
                    if _hr_ok and ph is not None and pl is not None and np.isfinite(_adx_v) and np.isfinite(_e200_l) and _vsma > 0.0 and float(_adx_v) >= _adx_min and float(_tm_vols[i]) >= _vol_m * _vsma:
                        triggered = bool(cl > ph and cl > float(_e200_l)) if side_u == "LONG" else bool(cl < pl and cl < float(_e200_l))
            elif family == "donch12_4h_v1":
                if i >= 105 and _tm_adx_arr is not None and _tm_e100 is not None and _tm_vols is not None:
                    _adx_v = _tm_adx_arr[i]
                    _e100_l = _tm_e100[i]
                    _vsma = float(np.mean(_tm_vols[i - 20 : i]))
                    _clen = int(cfg.get("channel_len", 12))
                    ph, pl = donchian_prior(highs[: i + 1], lows[: i + 1], period=_clen)
                    _adx_min = float(cfg.get("adx_min", 30.0))
                    _vol_m = float(cfg.get("vol_mult", 1.5))
                    if ph is not None and pl is not None and np.isfinite(_adx_v) and np.isfinite(_e100_l) and _vsma > 0.0 and float(_adx_v) >= _adx_min and float(_tm_vols[i]) >= _vol_m * _vsma:
                        triggered = bool(cl > ph and cl > float(_e100_l)) if side_u == "LONG" else bool(cl < pl and cl < float(_e100_l))
            elif family == "donchian_breakout_v1":
                ph, pl = donchian_prior(highs[: i + 1], lows[: i + 1], period=ch_len)
                if ph is not None and pl is not None:
                    triggered = bool(cl > ph and cl >= op and 48.0 <= rv <= 76.0) if side_u == "LONG" else bool(cl < pl and cl <= op and 24.0 <= rv <= 52.0)
            elif family == "bb_squeeze_momentum_v1" and bb_u is not None and bb_l is not None and kc_u is not None and kc_l is not None:
                sq = any(
                    (i - b >= 0 and all(math.isfinite(float(a[i - b])) for a in (bb_u, bb_l, kc_u, kc_l))
                     and bb_u[i - b] <= kc_u[i - b] and bb_l[i - b] >= kc_l[i - b])
                    for b in range(1, 6)
                )
                if sq and math.isfinite(float(bb_u[i])) and math.isfinite(float(bb_l[i])):
                    triggered = bool(cl > float(bb_u[i]) and cl >= op and rv > 50.0) if side_u == "LONG" else bool(cl < float(bb_l[i]) and cl <= op and rv < 50.0)
            else:
                if side_u == "LONG":
                    triggered = bool(ef > es and cl >= ef * 0.996 and min(lo, float(lows[i - 1])) <= ef * 1.008 and cl >= op and 40.0 <= rv <= 72.0)
                else:
                    triggered = bool(ef < es and cl <= ef * 1.004 and max(hi, float(highs[i - 1])) >= ef * 0.992 and cl <= op and 28.0 <= rv <= 60.0)
        if not triggered:
            i += 1
            continue
        next_open = float(closed[i + 1]["open"])
        stop_dist = sl_mult * av
        if next_open <= 0.0 or not (0.004 <= stop_dist / next_open <= 0.080):
            i += 1
            continue
        res = simulate_single_trade(
            closed, i + 1, side=side_u, stop_dist=stop_dist,
            tp1_rr=tp1_rr, tp2_rr=tp2_rr, partial_close_pct=partial_pct,
            trail_atr_mult=trail_mult, atr_series=atr_arr,
            max_hold_bars=max(2, int(max_hold_bars, gap_stops=True, soft_locks=True)), maker_entry=maker_entry,
        )
        if res is None:
            i += 1
            continue
        trades.append(res)
        i = int(res["exit_index"]) + 1
    stats = evaluate_replay_stats(
        trades, min_trades=min_trades, min_profit_factor=min_profit_factor,
        max_drawdown_pct=max_drawdown_pct, strict_min_samples=strict_min_samples,
    )
    stats["strategy_family"] = family
    return stats
