"""Offline unit tests for Step 06 Time Machine pre-trade validator."""

from __future__ import annotations

import math

import pytest

from app.engine.time_machine import (
    SLIPPAGE_PCT,
    evaluate_replay_stats,
    run_time_machine,
    simulate_single_trade,
)

NOW_MS = 1_766_560_000_000


def _bar(i: int, o: float, h: float, lo: float, c: float, interval_ms: int = 3_600_000) -> dict[str, float | int]:
    ot = NOW_MS - (200 - i) * interval_ms
    return {
        "open_time": ot,
        "open": o,
        "high": h,
        "low": lo,
        "close": c,
        "volume": 1000.0,
        "close_time": ot + interval_ms - 1,
    }


def test_insufficient_history_rejected() -> None:
    short = [_bar(i, 100.0, 101.0, 99.0, 100.5) for i in range(30)]
    res = run_time_machine(short, side="LONG", now_ms=NOW_MS)
    assert res["passed"] is False
    assert res["reason"] == "insufficient_history"
    assert res["trades_tested"] == 0


def test_pessimistic_sl_wins_tie_in_same_candle() -> None:
    candles = [
        _bar(0, 100.0, 105.0, 97.0, 104.0),  # touches BOTH SL (98) and TP1 (103)
    ]
    t = simulate_single_trade(candles, 0, side="LONG", stop_dist=2.0, tp1_rr=1.5, tp2_rr=2.5)
    assert t is not None
    assert t["exit_reason"] == "STOP_LOSS"
    assert t["net_pnl"] < 0.0
    assert t["profit_locked"] is False


def test_zero_lookahead_next_bar_open_fill() -> None:
    candles = [
        _bar(0, 100.0, 101.0, 99.0, 100.0),
        _bar(1, 102.0, 109.0, 101.5, 108.5),  # must fill at open=102 (+slippage), NOT 100!
    ]
    t = simulate_single_trade(candles, 1, side="LONG", stop_dist=2.0, tp1_rr=1.5, tp2_rr=2.5)
    assert t is not None
    assert math.isclose(t["entry_fill"], 102.0 * (1.0 + SLIPPAGE_PCT), rel_tol=1e-6)
    assert t["exit_reason"] == "TP2"
    assert t["net_pnl"] > 0.0 and t["fees"] > 0.0


def test_profit_lock_breakeven_prevents_loss_reversal() -> None:
    candles = [
        _bar(0, 100.0, 103.5, 99.5, 102.5),  # hits TP1 (103.0), locks BE stop!
        _bar(1, 102.0, 102.2, 97.0, 97.5),   # crashes through old SL (98), must exit at BE lock!
    ]
    t = simulate_single_trade(candles, 0, side="LONG", stop_dist=2.0, tp1_rr=1.5, tp2_rr=3.0)
    assert t is not None
    assert t["profit_locked"] is True
    assert t["exit_reason"] == "BREAKEVEN_LOCK"
    assert t["net_pnl"] > 0.0


def test_short_direction_profit_and_loss() -> None:
    win_bars = [_bar(0, 100.0, 100.5, 93.0, 94.0)]
    tw = simulate_single_trade(win_bars, 0, side="SHORT", stop_dist=2.0, tp1_rr=1.5, tp2_rr=2.5)
    assert tw is not None
    assert tw["entry_fill"] < 100.0
    assert tw["exit_reason"] == "TP2"
    assert tw["net_pnl"] > 0.0

    loss_bars = [_bar(0, 100.0, 103.0, 99.5, 102.5)]
    tl = simulate_single_trade(loss_bars, 0, side="SHORT", stop_dist=2.0, tp1_rr=1.5, tp2_rr=2.5)
    assert tl is not None
    assert tl["exit_reason"] == "STOP_LOSS"
    assert tl["net_pnl"] < 0.0


def test_replay_stats_blocks_weak_edge_and_drawdown() -> None:
    losing_trades = [
        {"net_pnl": -2.0, "fees": 0.1, "max_adverse_pct": 2.0},
        {"net_pnl": -2.0, "fees": 0.1, "max_adverse_pct": 2.1},
        {"net_pnl": 1.5, "fees": 0.1, "max_adverse_pct": 0.5},
        {"net_pnl": -1.0, "fees": 0.1, "max_adverse_pct": 1.2},
    ]
    bad = evaluate_replay_stats(losing_trades)
    assert bad["passed"] is False
    assert bad["trades_tested"] == 4
    assert bad["profit_factor"] < 1.15
    assert bad["reason"].startswith("weak_profit_factor_")

    heavy_dd = [
        {"net_pnl": -20.0, "fees": 0.1, "max_adverse_pct": 4.0},
        {"net_pnl": 10.0, "fees": 0.1, "max_adverse_pct": 0.5},
        {"net_pnl": 10.0, "fees": 0.1, "max_adverse_pct": 0.5},
        {"net_pnl": 5.0, "fees": 0.1, "max_adverse_pct": 0.5},
    ]
    dd = evaluate_replay_stats(heavy_dd, max_drawdown_pct=15.0)
    assert dd["passed"] is False
    assert dd["reason"].startswith("excess_drawdown_")

    good_trades = [
        {"net_pnl": 3.0, "fees": 0.1, "max_adverse_pct": 0.4},
        {"net_pnl": -1.0, "fees": 0.1, "max_adverse_pct": 1.0},
        {"net_pnl": 2.5, "fees": 0.1, "max_adverse_pct": 0.3},
        {"net_pnl": 2.0, "fees": 0.1, "max_adverse_pct": 0.6},
    ]
    good = evaluate_replay_stats(good_trades)
    assert good["passed"] is True
    assert good["profit_factor"] > 1.15
    assert good["reason"] == "edge_confirmed"


def test_run_time_machine_drops_unclosed_and_validates_side() -> None:
    candles: list[dict[str, float | int]] = []
    price = 100.0
    for i in range(140):
        # Smooth uptrend with gentle pullback every 12 bars
        step = -0.006 if (i > 40 and i % 12 == 0) else 0.005
        op = price
        cl = price * (1.0 + step)
        hi = max(op, cl) * 1.004
        lo = min(op, cl) * 0.996
        candles.append(_bar(i, op, hi, lo, cl))
        price = cl

    # Append unclosed future bar that would otherwise crash simulation
    candles.append(
        {
            "open_time": NOW_MS + 1000,
            "open": price,
            "high": price * 2.0,
            "low": price * 0.1,
            "close": price * 0.5,
            "volume": 99999.0,
            "close_time": NOW_MS + 3_600_000,
        }
    )

    res = run_time_machine(candles, side="LONG", now_ms=NOW_MS)
    assert isinstance(res["passed"], bool)
    assert res["trades_tested"] >= 0
    if res["trades_tested"] > 0:
        assert res["total_fees"] > 0.0

    with pytest.raises(ValueError, match="Invalid side"):
        run_time_machine(candles, side="INVALID", now_ms=NOW_MS)
