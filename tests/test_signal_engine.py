"""Offline unit tests for Step 05 anti-loss indicators, regime filter, and signal engine."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from app.core.config import Settings
from app.core.database import get_connection, init_db, transaction
from app.core.seed import seed_defaults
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
from app.engine.signal_engine import (
    classify_regime,
    compute_trade_levels,
    evaluate_symbol,
    persist_signal,
)

NOW_MS = 1_766_560_000_000


def _make_trend_candles(
    n: int,
    *,
    start: float = 100.0,
    pct_step: float = 0.006,
    spread: float = 0.008,
    vol: float = 1000.0,
    interval_ms: int = 3_600_000,
    end_ms: int = NOW_MS,
) -> list[dict[str, float | int]]:
    out: list[dict[str, float | int]] = []
    price = start
    t0 = end_ms - n * interval_ms
    for i in range(n):
        open_p = price
        close_p = price * (1.0 + pct_step)
        high_p = max(open_p, close_p) * (1.0 + spread * 0.4)
        low_p = min(open_p, close_p) * (1.0 - spread * 0.4)
        ot = t0 + i * interval_ms
        out.append(
            {
                "open_time": ot,
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "volume": vol * (1.0 + (i % 3) * 0.05),
                "close_time": ot + interval_ms - 1,
            }
        )
        price = close_p
    return out


def _make_chop_candles(
    n: int = 120,
    *,
    center: float = 100.0,
    interval_ms: int = 3_600_000,
) -> list[dict[str, float | int]]:
    out: list[dict[str, float | int]] = []
    t0 = NOW_MS - n * interval_ms
    for i in range(n):
        delta = 0.25 if (i % 2 == 0) else -0.25
        open_p = center - delta * 0.5
        close_p = center + delta * 0.5
        high_p = max(open_p, close_p) + 0.15
        low_p = min(open_p, close_p) - 0.15
        ot = t0 + i * interval_ms
        out.append(
            {
                "open_time": ot,
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "volume": 1000.0,
                "close_time": ot + interval_ms - 1,
            }
        )
    return out


def test_drop_unclosed_candles_and_short_arrays() -> None:
    candles = _make_trend_candles(5, end_ms=NOW_MS)
    candles.append(
        {
            "open_time": NOW_MS + 1,
            "open": 105.0,
            "high": 106.0,
            "low": 104.0,
            "close": 105.5,
            "volume": 500.0,
            "close_time": NOW_MS + 60_000,
        }
    )
    closed = drop_unclosed_candles(candles, now_ms=NOW_MS)
    assert len(closed) == 5
    assert closed[-1]["close_time"] <= NOW_MS

    short = [100.0, 101.0, 102.0]
    assert np.all(np.isnan(ema(short, 20)))
    assert np.all(np.isnan(rsi(short, 14)))
    assert np.all(np.isnan(atr(short, short, short, 14)))
    adx_s, pdi_s, mdi_s = adx(short, short, short, 14)
    assert np.all(np.isnan(adx_s)) and np.all(np.isnan(pdi_s)) and np.all(np.isnan(mdi_s))
    assert donchian_prior(short, short, 20) == (None, None)
    assert volume_ratio_prior(short, 20) is None


def test_indicators_ranges_and_zero_lookahead_donchian() -> None:
    cs = _make_trend_candles(120, pct_step=0.005, spread=0.01)
    h = np.array([float(c["high"]) for c in cs])
    lo = np.array([float(c["low"]) for c in cs])
    c = np.array([float(c["close"]) for c in cs])
    v = np.array([float(c["volume"]) for c in cs])

    r = rsi(c, 14)
    a = atr(h, lo, c, 14)
    dx, pdi, mdi = adx(h, lo, c, 14)
    bbu, bbm, bbl, bbw = bollinger_bands(c, 20, 2.0)
    kcu, kcm, kcl = keltner_channels(h, lo, c, 20, 10, 1.5)

    assert 0.0 <= float(r[-1]) <= 100.0 and float(r[-1]) > 60.0
    assert float(a[-1]) > 0.0
    assert float(dx[-1]) >= 0.0 and float(pdi[-1]) > float(mdi[-1])
    assert float(bbu[-1]) > float(bbm[-1]) > float(bbl[-1]) and float(bbw[-1]) > 0.0
    assert float(kcu[-1]) > float(kcm[-1]) > float(kcl[-1])

    h_spike = h.copy()
    h_spike[-1] = float(h[-1]) * 10.0
    prior_h, prior_l = donchian_prior(h_spike, lo, period=20)
    assert prior_h is not None and prior_l is not None
    assert math.isclose(prior_h, float(np.max(h[-21:-1])))
    assert prior_h < h_spike[-1]

    v_spike = v.copy()
    v_spike[-1] = float(np.mean(v[-21:-1])) * 3.0
    assert math.isclose(volume_ratio_prior(v_spike, 20) or 0.0, 3.0, rel_tol=1e-6)

    cm = candle_metrics(100.0, 110.0, 99.0, 108.0)
    assert cm["is_bull"] is True and float(cm["body_pct"]) > 0.7


def test_chop_and_high_vol_spike_block_signals() -> None:
    chop_1h = _make_chop_candles(120, interval_ms=3_600_000)
    chop_4h = _make_chop_candles(120, interval_ms=14_400_000)
    chop_15m = _make_chop_candles(120, interval_ms=900_000)

    reg = classify_regime(chop_1h, chop_4h, now_ms=NOW_MS)
    assert reg["regime"] == "CHOPPY_RANGE"
    assert evaluate_symbol("BTCUSDT", chop_15m, chop_1h, chop_4h, now_ms=NOW_MS) is None

    spike_1h = _make_trend_candles(120, pct_step=0.005, spread=0.006, interval_ms=3_600_000)
    trend_4h = _make_trend_candles(120, pct_step=0.008, spread=0.006, interval_ms=14_400_000)
    last = dict(spike_1h[-1])
    last["high"] = float(last["open"]) * 1.15
    last["low"] = float(last["open"]) * 0.90
    last["close"] = float(last["open"]) * 1.01
    spike_1h[-1] = last

    reg_spike = classify_regime(spike_1h, trend_4h, now_ms=NOW_MS)
    assert reg_spike["regime"] == "HIGH_VOL_SPIKE"
    assert evaluate_symbol("BTCUSDT", spike_1h, spike_1h, trend_4h, now_ms=NOW_MS) is None


def test_counter_trend_setup_rejected() -> None:
    bear_4h = _make_trend_candles(120, start=200.0, pct_step=-0.007, spread=0.006, interval_ms=14_400_000)
    bull_1h = _make_trend_candles(120, start=100.0, pct_step=0.006, spread=0.006, interval_ms=3_600_000)
    bull_15m = _make_trend_candles(120, start=100.0, pct_step=0.005, spread=0.006, interval_ms=900_000)

    reg = classify_regime(bull_1h, bear_4h, now_ms=NOW_MS)
    assert reg["regime"] == "CHOPPY_RANGE"
    assert reg["reason"] == "htf_bias_conflict"
    assert evaluate_symbol("ETHUSDT", bull_15m, bull_1h, bear_4h, now_ms=NOW_MS) is None


def test_stop_distance_sanity_bounds() -> None:
    assert compute_trade_levels("LONG", 100.0, 0.1, {"atr_sl_mult": 1.5}) is None
    assert compute_trade_levels("LONG", 100.0, 5.0, {"atr_sl_mult": 1.5}) is None

    lvl = compute_trade_levels("LONG", 100.0, 1.0, {"atr_sl_mult": 1.5, "tp1_rr": 1.5, "tp2_rr": 2.5})
    assert lvl is not None
    assert lvl["stop_loss"] < lvl["entry_low"] < 100.0 < lvl["entry_high"] < lvl["tp1"] < lvl["tp2"]
    assert 0.0 < lvl["net_rr_tp2"] < lvl["rr"]


def test_valid_strong_uptrend_pullback_signal_and_account_b_guard(tmp_path: Path) -> None:
    h4 = _make_trend_candles(210, start=100.0, pct_step=0.008, spread=0.006, interval_ms=14_400_000)
    h1 = _make_trend_candles(210, start=100.0, pct_step=0.005, spread=0.006, interval_ms=3_600_000)

    m15 = _make_trend_candles(140, start=100.0, pct_step=0.003, spread=0.008, vol=1000.0, interval_ms=900_000)
    closes_15 = np.array([float(c["close"]) for c in m15], dtype=np.float64)
    ema20_prev = float(ema(closes_15[:-2], 20)[-1])
    t_prev = int(m15[-2]["open_time"])
    t_last = int(m15[-1]["open_time"])

    dip_open = float(closes_15[-3])
    dip_close = ema20_prev * 0.999
    m15[-2] = {
        "open_time": t_prev,
        "open": dip_open,
        "high": dip_open * 1.002,
        "low": ema20_prev * 0.998,
        "close": dip_close,
        "volume": 1000.0,
        "close_time": t_prev + 899_999,
    }
    bounce_open = dip_close
    bounce_close = ema20_prev * 1.003
    m15[-1] = {
        "open_time": t_last,
        "open": bounce_open,
        "high": bounce_close * 1.0005,
        "low": bounce_open * 0.9995,
        "close": bounce_close,
        "volume": 2000.0,
        "close_time": t_last + 899_999,
    }

    reg = classify_regime(h1, h4, now_ms=NOW_MS)
    assert reg["regime"] == "STRONG_TREND"
    assert reg["htf_bias"] == "BULL"

    sig = evaluate_symbol("SOLUSDT", m15, h1, h4, now_ms=NOW_MS)
    assert sig is not None
    assert sig["symbol"] == "SOLUSDT"
    assert sig["side"] == "LONG"
    assert isinstance(sig["score"], int) and 65 <= sig["score"] <= 100
    assert sig["stop_loss"] < sig["entry_low"] <= sig["entry_high"] < sig["tp1"] < sig["tp2"]
    assert sig["score_breakdown"]["net_rr_tp2"] > 0.0
    assert sig["strategy_name"] == "mtf_ema_pullback_v1"

    db_file = tmp_path / "sig.db"
    init_db(db_file)
    seed_defaults(db_file, settings=Settings(db_path=str(db_file)))

    practice_sig = {**sig, "tier": "PRACTICE", "score": 70}
    with transaction(db_file) as conn:
        assert persist_signal(conn, "A", practice_sig) > 0
        with pytest.raises(ValueError, match="STRONG signals only"):
            persist_signal(conn, "B", practice_sig)

    strong_sig = {**sig, "tier": "STRONG", "score": 85}
    with transaction(db_file) as conn:
        assert persist_signal(conn, "B", strong_sig) > 0

    with get_connection(db_file) as conn:
        assert conn.execute("SELECT COUNT(*) FROM signals WHERE account_id='A';").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM signals WHERE account_id='B';").fetchone()[0] == 1
