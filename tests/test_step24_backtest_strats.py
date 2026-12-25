"""Offline unit tests for Step 24: 7 Strategy Families, Walk-Forward Backtester & Shadow Maker."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

import app.main as main_mod
from app.agents.company import create_daily_shadow_candidate
from app.core.auth import hash_password, login_limiter
from app.core.config import Settings, reset_settings_cache
from app.core.database import get_connection, init_db, transaction
from app.core.seed import seed_defaults
from app.engine.backtester import run_walk_forward_backtest, save_backtest_run
from app.engine.shadow_engine import open_shadow_trade, register_shadow_strategy
from app.engine.signal_engine import (
    DEFAULT_STRATEGIES,
    _eval_btc_relative_strength,
    _eval_funding_mean_reversion,
    _eval_liquidity_sweep_reclaim,
    _eval_oi_divergence_continuation,
)

NOW = datetime(2026, 12, 25, 10, 45, 0, tzinfo=timezone.utc)
NOW_MS = int(NOW.timestamp() * 1000)


def _wave_bars(n: int = 320, iv: int = 3_600_000) -> list[dict]:
    out, p, t0 = [], 100.0, NOW_MS - n * iv
    for i in range(n):
        step = 0.008 if (i % 14 in (0, 1, 2, 3, 4, 5, 6, 7)) else -0.005
        op, cl = p, p * (1.0 + step)
        out.append({
            "open_time": t0 + i * iv, "open": op,
            "high": max(op, cl) * 1.006, "low": min(op, cl) * 0.994,
            "close": cl, "volume": 1200.0 + (i % 5) * 200.0, "close_time": t0 + (i + 1) * iv - 1,
        })
        p = cl
    return out


def _db(tmp_path: Path) -> Path:
    db = tmp_path / "s24.db"
    init_db(db)
    seed_defaults(db, settings=Settings(db_path=str(db)))
    return db


def test_seven_strategy_families_registered() -> None:
    names = {s["name"] for s in DEFAULT_STRATEGIES}
    assert len(DEFAULT_STRATEGIES) == 7
    assert {"liquidity_sweep_reclaim_v1", "funding_mean_reversion_v1", "oi_divergence_continuation_v1", "btc_relative_strength_v1"}.issubset(names)


def test_liquidity_sweep_reclaim_triggers() -> None:
    n = 40
    closes = np.linspace(100.0, 102.0, n)
    opens = closes - 0.1
    highs = closes + 0.3
    lows = closes - 0.3
    vols = np.full(n, 1000.0)
    prior_l = float(np.min(lows[-21:-1]))
    opens[-1], lows[-1], closes[-1], highs[-1], vols[-1] = prior_l + 0.2, prior_l - 0.8, prior_l + 0.6, prior_l + 0.7, 2000.0
    hit = _eval_liquidity_sweep_reclaim("LONG", opens, highs, lows, closes, vols, {"adx_1h": 25.0}, None)
    assert hit is not None and "liquidity_sweep_low" in hit["rules"]


def test_funding_oi_and_btc_rs_evaluators() -> None:
    n = 40
    closes = np.linspace(100.0, 105.0, n)
    opens, highs, lows, vols = closes - 0.2, closes + 0.3, closes - 0.3, np.full(n, 1000.0)
    assert _eval_oi_divergence_continuation("LONG", opens, highs, lows, closes, vols, {"adx_1h": 25.0}, None, intel=None) is None
    assert _eval_oi_divergence_continuation("LONG", opens, highs, lows, closes, vols, {"adx_1h": 25.0}, None, intel={"oi_change_pct": 2.0, "taker_buy_sell_ratio": 1.2}) is not None

    btc = [{"close": 100.0} for _ in range(n)]
    assert _eval_btc_relative_strength("LONG", opens, highs, lows, closes, vols, {"adx_1h": 25.0}, None, btc_candles_15m=None) is None
    assert _eval_btc_relative_strength("LONG", opens, highs, lows, closes, vols, {"adx_1h": 25.0}, None, btc_candles_15m=btc) is not None

    # Funding mean reversion triggers on BB lower band reclaim + negative funding
    c_mr = np.full(n, 100.0)
    c_mr[-5:-1] = [100.5, 99.5, 100.2, 99.8]
    o_mr, h_mr, l_mr, v_mr = c_mr.copy(), c_mr + 0.2, c_mr - 0.2, np.full(n, 1000.0)
    o_mr[-1], l_mr[-1], c_mr[-1], h_mr[-1] = 99.2, 97.5, 99.9, 100.0
    assert _eval_funding_mean_reversion("LONG", o_mr, h_mr, l_mr, c_mr, v_mr, {"adx_1h": 22.0}, None, intel={"funding_rate": -0.0005}) is not None


def test_walk_forward_backtest_maker_vs_taker_and_save(tmp_path: Path) -> None:
    db = _db(tmp_path)
    bars = _wave_bars(320)
    funding = [{"fundingTime": bars[100]["open_time"], "fundingRate": "0.0002"}]
    res = run_walk_forward_backtest("SOLUSDT", bars, strategy_name="mtf_ema_pullback_v1", funding_rows=funding)
    assert res["split_index"] == int(320 * 0.70)
    assert res["maker_oos"]["total_fees"] <= res["taker_oos"]["total_fees"]
    with transaction(db) as conn:
        rid = save_backtest_run(conn, res, promote_shadow=False)
        assert rid > 0
        assert conn.execute("SELECT COUNT(*) FROM backtest_runs;").fetchone()[0] == 1


def test_shadow_maker_has_zero_slip_and_lower_fee(tmp_path: Path) -> None:
    db = _db(tmp_path)
    sig = {"symbol": "SOLUSDT", "side": "LONG", "stop_loss": 98.0, "tp1": 103.0, "tp2": 106.0}
    with transaction(db) as conn:
        sid_t = register_shadow_strategy(conn, name="taker_s", technique_name="T", params={}, exec_mode="TAKER")
        sid_m = register_shadow_strategy(conn, name="maker_s", technique_name="M", params={}, exec_mode="MAKER")
        rt = open_shadow_trade(conn, sid_t, sig, market_price=100.0)
        rm = open_shadow_trade(conn, sid_m, sig, market_price=100.0)
        assert rt["opened"] and rm["opened"] and rm["entry_price"] == 100.0 and rt["entry_price"] > 100.0
        ft = float(conn.execute("SELECT fees FROM shadow_trades WHERE id = ?;", (rt["shadow_trade_id"],)).fetchone()[0])
        fm = float(conn.execute("SELECT fees FROM shadow_trades WHERE id = ?;", (rm["shadow_trade_id"],)).fetchone()[0])
        assert fm < ft


def test_strategies_maker_sets_exec_mode(tmp_path: Path) -> None:
    db = _db(tmp_path)
    with transaction(db) as conn:
        c = create_daily_shadow_candidate(conn, now_dt=NOW)
        row = conn.execute("SELECT exec_mode FROM shadow_strategies WHERE id = ?;", (c["strategy_id"],)).fetchone()
        assert row is not None and row["exec_mode"] in ("TAKER", "MAKER")


def test_owner_backtests_api_concealed_from_viewer(monkeypatch, tmp_path: Path) -> None:
    login_limiter.reset()
    db = tmp_path / "bt_api.db"
    monkeypatch.setenv("DB_PATH", str(db))
    monkeypatch.setenv("ENABLE_LIVE_FEEDS", "0")
    monkeypatch.setenv("ADMIN_SLUG", "s24-hidden-888")
    monkeypatch.setenv("OWNER_EMAIL", "o24@test.local")
    monkeypatch.setenv("OWNER_PASSWORD", "OwnerPass24!")
    reset_settings_cache()
    init_db(db); seed_defaults(db)
    with transaction(db) as conn:
        conn.execute("INSERT INTO users (email, password_hash, role, is_active, created_at) VALUES ('v24@test.local', ?, 'VIEWER', 1, ?);", (hash_password("Viewer24!"), NOW.isoformat()))
    anon, viewer, owner = TestClient(main_mod.app), TestClient(main_mod.app), TestClient(main_mod.app)
    assert anon.get("/api/owner/backtests").status_code == 401
    assert viewer.post("/api/auth/login", json={"email": "v24@test.local", "password": "Viewer24!"}).status_code == 200
    assert viewer.get("/api/owner/backtests").status_code == 404
    assert owner.post("/ctrl-s24-hidden-888/api/login", json={"email": "o24@test.local", "password": "OwnerPass24!"}).status_code == 200
    r = owner.get("/api/owner/backtests")
    assert r.status_code == 200 and "runs" in r.json()
    reset_settings_cache()
