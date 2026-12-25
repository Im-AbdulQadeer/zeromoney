"""Offline unit tests for Step 26: Live 4h/MAKER Execution + Quant Lab Concealment."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_mod
from app.core.auth import hash_password, login_limiter
from app.core.config import Settings, reset_settings_cache
from app.core.database import init_db, transaction
from app.core.seed import seed_defaults
from app.engine.shadow_engine import get_promoted_strategies, register_shadow_strategy
from app.engine.signal_engine import _STRATEGY_EVALUATORS
from app.engine.trade_manager import manage_open_trades, open_paper_trade

NOW = datetime(2026, 12, 25, 11, 0, 0, tzinfo=timezone.utc)


def _db(tmp_path: Path) -> Path:
    db = tmp_path / "s26.db"
    init_db(db)
    seed_defaults(db, settings=Settings(db_path=str(db)))
    with transaction(db) as conn:
        conn.executemany(
            "INSERT INTO coins (symbol, status, is_eligible, tick_size, step_size, min_qty, min_notional, updated_at) VALUES (?, 'TRADING', 1, 0.01, 0.01, 0.01, 5.0, ?);",
            [(s, NOW.isoformat()) for s in ("SOLUSDT", "ETHUSDT")],
        )
    return db


def test_step26_evaluators_registered() -> None:
    for name in ("ema200_trend_pullback_v1", "donchian_4h_turtle_v1", "macd_trend_continuation_v1"):
        assert name in _STRATEGY_EVALUATORS


def test_maker_paper_trade_zero_slip_lower_fee_and_reconciles(tmp_path: Path) -> None:
    db = _db(tmp_path)
    sig_t = {"symbol": "SOLUSDT", "side": "LONG", "tier": "STRONG", "stop_loss": 98.0, "tp1": 103.0, "tp2": 106.0, "strategy_name": "ema200_trend_pullback_v1"}
    sig_m = {**sig_t, "symbol": "ETHUSDT"}
    with transaction(db) as conn:
        rt = open_paper_trade(conn, "A", sig_t, market_price=100.0, exec_mode="TAKER", now_dt=NOW, tz_name="UTC")
        rm = open_paper_trade(conn, "A", sig_m, market_price=100.0, exec_mode="MAKER", now_dt=NOW, tz_name="UTC")
        assert rt["opened"] and rm["opened"]
        assert rm["entry_price"] == 100.0 and rt["entry_price"] > 100.0
        assert rm["entry_fee"] < rt["entry_fee"]
        acc = conn.execute("SELECT start_balance, cash FROM accounts WHERE id = 'A';").fetchone()
        s = float(conn.execute("SELECT COALESCE(SUM(realized_pnl), 0.0) FROM trades WHERE account_id = 'A';").fetchone()[0])
        assert abs(float(acc["cash"]) - (float(acc["start_balance"]) + s)) < 1e-5


def test_4h_turtle_trade_gets_72h_hold_window(tmp_path: Path) -> None:
    db = _db(tmp_path)
    with transaction(db) as conn:
        op_4h = open_paper_trade(conn, "A", {"symbol": "SOLUSDT", "side": "LONG", "tier": "STRONG", "stop_loss": 98.0, "tp1": 103.0, "tp2": 106.0, "strategy_name": "wf_donchian_4h_turtle_4h_solusdt_maker"}, market_price=100.0, exec_mode="MAKER", now_dt=NOW, tz_name="UTC")
        op_1h = open_paper_trade(conn, "A", {"symbol": "ETHUSDT", "side": "LONG", "tier": "STRONG", "stop_loss": 98.0, "tp1": 103.0, "tp2": 106.0, "strategy_name": "mtf_ema_pullback_v1"}, market_price=100.0, now_dt=NOW, tz_name="UTC")
        assert op_4h["opened"] and op_1h["opened"]
        evs = manage_open_trades(conn, "A", {"SOLUSDT": 100.2, "ETHUSDT": 100.2}, now_dt=NOW + timedelta(hours=30))
        closed_syms = {e["symbol"] for e in evs if e.get("event") == "CLOSED"}
        assert "ETHUSDT" in closed_syms and "SOLUSDT" not in closed_syms


def test_get_promoted_strategies_includes_exec_mode(tmp_path: Path) -> None:
    db = _db(tmp_path)
    with transaction(db) as conn:
        sid = register_shadow_strategy(conn, name="wf_test_4h_maker", technique_name="WF", params={}, exec_mode="MAKER")
        conn.execute("UPDATE shadow_strategies SET status = 'PROMOTED' WHERE id = ?;", (sid,))
        p = [x for x in get_promoted_strategies(conn) if x["name"] == "wf_test_4h_maker"]
        assert len(p) == 1 and p[0]["exec_mode"] == "MAKER"


def test_owner_quant_page_concealed_from_viewer(monkeypatch, tmp_path: Path) -> None:
    login_limiter.reset()
    db = tmp_path / "qp.db"
    monkeypatch.setenv("DB_PATH", str(db))
    monkeypatch.setenv("ENABLE_LIVE_FEEDS", "0")
    monkeypatch.setenv("ADMIN_SLUG", "s26-hidden-555")
    monkeypatch.setenv("OWNER_EMAIL", "o26@test.local")
    monkeypatch.setenv("OWNER_PASSWORD", "OwnerPass26!")
    reset_settings_cache()
    init_db(db); seed_defaults(db)
    with transaction(db) as conn:
        conn.execute("INSERT INTO users (email, password_hash, role, is_active, created_at) VALUES ('v26@test.local', ?, 'VIEWER', 1, ?);", (hash_password("Viewer26!"), NOW.isoformat()))
    anon, viewer, owner = TestClient(main_mod.app), TestClient(main_mod.app), TestClient(main_mod.app)
    assert anon.get("/owner/quant").status_code == 404
    assert viewer.post("/api/auth/login", json={"email": "v26@test.local", "password": "Viewer26!"}).status_code == 200
    assert viewer.get("/owner/quant").status_code == 404
    assert "/owner/quant" not in viewer.get("/").text
    assert "Quant Lab" not in viewer.get("/").text
    assert owner.post("/ctrl-s26-hidden-555/api/login", json={"email": "o26@test.local", "password": "OwnerPass26!"}).status_code == 200
    assert owner.get("/owner/quant").status_code == 200
    assert "Quant Lab" in owner.get("/").text
    reset_settings_cache()
