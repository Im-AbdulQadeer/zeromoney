"""Offline unit tests for Step 25: Deep Diagnostics + 4 Discovery Families + 4h Lab."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_mod
from app.agents.researcher import run_deep_diagnostics
from app.core.auth import hash_password, login_limiter
from app.core.config import Settings, reset_settings_cache
from app.core.database import init_db, transaction
from app.core.seed import seed_defaults
from app.engine.backtester import DISCOVERY_FAMILIES, run_walk_forward_backtest

NOW = datetime(2026, 12, 25, 11, 0, 0, tzinfo=timezone.utc)
NOW_MS = int(NOW.timestamp() * 1000)


def _bars(n: int = 380, iv: int = 14_400_000, mode: str = "trend") -> list[dict]:
    out, p, t0 = [], 100.0, NOW_MS - n * iv
    for i in range(n):
        if mode == "range":
            step = 0.015 if (i % 6 in (0, 1, 2)) else -0.0148
        else:
            step = 0.008 if (i % 10 in (0, 1, 2, 3, 4, 5, 6)) else -0.006
        op, cl = p, p * (1.0 + step)
        out.append({
            "open_time": t0 + i * iv, "open": op,
            "high": max(op, cl) * 1.008, "low": min(op, cl) * 0.992,
            "close": cl, "volume": 1500.0, "close_time": t0 + (i + 1) * iv - 1,
        })
        p = cl
    return out


def _db(tmp_path: Path) -> Path:
    db = tmp_path / "s25.db"
    init_db(db)
    seed_defaults(db, settings=Settings(db_path=str(db)))
    return db


def test_diagnostics_groups_and_flags_toxic_coin_hour_and_dedups(tmp_path: Path) -> None:
    db = _db(tmp_path)
    with transaction(db) as conn:
        for i in range(5):
            t_op = (NOW - timedelta(hours=i * 24)).isoformat(timespec="seconds")
            conn.execute(
                """INSERT INTO trades (account_id, symbol, side, status, qty, remaining_qty, entry_price, stop_loss, initial_stop_loss, realized_pnl, fees_paid, profit_locked, strategy_name, regime, exit_reason, opened_at, closed_at)
                   VALUES ('A', 'BADUSDT', 'LONG', 'CLOSED', 1.0, 0.0, 100.0, 98.0, 98.0, -5.0, 1.5, 0, 'bad_strat', 'STRONG_TREND', 'STOP_LOSS', ?, ?);""",
                (t_op, t_op),
            )
        d1 = run_deep_diagnostics(conn, account_id="A", create_proposals=True)
        d2 = run_deep_diagnostics(conn, account_id="A", create_proposals=True)
        assert d1["overall"]["trades"] == 5
        assert "BADUSDT" in d1["alerts"]["toxic_coins"]
        assert d1["alerts"]["high_fee_drag"] is True
        assert d1["proposals_created"] >= 2
        assert d2["proposals_created"] == 0  # deduplicated!


def test_diagnostics_by_pkt_hour_and_exit_reason(tmp_path: Path) -> None:
    db = _db(tmp_path)
    with transaction(db) as conn:
        conn.execute(
            """INSERT INTO trades (account_id, symbol, side, status, qty, remaining_qty, entry_price, stop_loss, initial_stop_loss, realized_pnl, fees_paid, profit_locked, strategy_name, regime, exit_reason, opened_at, closed_at)
               VALUES ('A', 'ETHUSDT', 'SHORT', 'CLOSED', 1.0, 0.0, 100.0, 102.0, 102.0, 8.0, 0.2, 1, 'ema200_trend_pullback_v1', 'STRONG_TREND', 'TP2', '2026-12-25T05:00:00+00:00', '2026-12-25T09:00:00+00:00');"""
        )
        d = run_deep_diagnostics(conn, account_id="A", create_proposals=False)
        assert "10:00" in d["by_pkt_hour"] and "TP2" in d["by_exit_reason"]
        assert d["by_side"]["SHORT"]["wins"] == 1


def test_discovery_families_present_and_4h_walk_forward() -> None:
    names = {f[0] for f in DISCOVERY_FAMILIES}
    assert names == {"ema200_trend_pullback_v1", "rsi_bb_mean_reversion_v1", "donchian_4h_turtle_v1", "macd_trend_continuation_v1"}
    bars_4h = _bars(380, iv=14_400_000, mode="trend")
    for sname, _lbl, sp in DISCOVERY_FAMILIES:
        res = run_walk_forward_backtest("BTCUSDT", bars_4h, strategy_name=sname, params=sp, interval="4h")
        assert res["interval"] == "4h" and res["split_index"] == int(380 * 0.70)
        assert "maker_oos" in res and "taker_oos" in res


def test_range_mean_reversion_runs_cleanly_on_chop() -> None:
    bars = _bars(360, iv=14_400_000, mode="range")
    sp = dict(DISCOVERY_FAMILIES[1][2])
    res = run_walk_forward_backtest("ETHUSDT", bars, strategy_name="rsi_bb_mean_reversion_v1", params=sp, interval="4h")
    assert res["family"] == "rsi_bb_mean_reversion_v1" and isinstance(res["passed"], bool)


def test_turtle_no_partial_param_supported() -> None:
    bars = _bars(380, iv=14_400_000, mode="trend")
    sp = dict(DISCOVERY_FAMILIES[2][2])
    assert sp["partial_close_pct"] == 0.0
    res = run_walk_forward_backtest("SOLUSDT", bars, strategy_name="donchian_4h_turtle_v1", params=sp, interval="4h")
    assert res["bars"] == 380


def test_ema200_and_macd_backtests_return_maker_stats() -> None:
    bars = _bars(380, iv=14_400_000, mode="trend")
    r1 = run_walk_forward_backtest("BTCUSDT", bars, strategy_name="ema200_trend_pullback_v1", params=dict(DISCOVERY_FAMILIES[0][2]), interval="4h")
    r2 = run_walk_forward_backtest("BTCUSDT", bars, strategy_name="macd_trend_continuation_v1", params=dict(DISCOVERY_FAMILIES[3][2]), interval="4h")
    assert r1["maker_oos"]["total_fees"] <= r1["taker_oos"]["total_fees"]
    assert r2["maker_oos"]["total_fees"] <= r2["taker_oos"]["total_fees"]


def test_owner_diagnostics_endpoint_concealed_from_viewer(monkeypatch, tmp_path: Path) -> None:
    login_limiter.reset()
    db = tmp_path / "diag_api.db"
    monkeypatch.setenv("DB_PATH", str(db))
    monkeypatch.setenv("ENABLE_LIVE_FEEDS", "0")
    monkeypatch.setenv("ADMIN_SLUG", "s25-hidden-777")
    monkeypatch.setenv("OWNER_EMAIL", "o25@test.local")
    monkeypatch.setenv("OWNER_PASSWORD", "OwnerPass25!")
    reset_settings_cache()
    init_db(db); seed_defaults(db)
    with transaction(db) as conn:
        conn.execute("INSERT INTO users (email, password_hash, role, is_active, created_at) VALUES ('v25@test.local', ?, 'VIEWER', 1, ?);", (hash_password("Viewer25!"), NOW.isoformat()))
    anon, viewer, owner = TestClient(main_mod.app), TestClient(main_mod.app), TestClient(main_mod.app)
    assert anon.get("/api/owner/research/diagnostics").status_code == 401
    assert viewer.post("/api/auth/login", json={"email": "v25@test.local", "password": "Viewer25!"}).status_code == 200
    assert viewer.get("/api/owner/research/diagnostics").status_code == 404
    assert owner.post("/ctrl-s25-hidden-777/api/login", json={"email": "o25@test.local", "password": "OwnerPass25!"}).status_code == 200
    r = owner.get("/api/owner/research/diagnostics")
    assert r.status_code == 200 and "by_coin" in r.json() and "alerts" in r.json()
    reset_settings_cache()
