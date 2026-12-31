"""Offline unit tests for Step 23: Intel, BTC Gate, Time Machine, Margin/Heat & Funding."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as main_mod
from app.core.auth import hash_password, login_limiter
from app.core.config import Settings, reset_settings_cache
from app.core.database import get_connection, init_db, transaction
from app.core.seed import seed_defaults
from app.engine.intel import (
    compute_btc_gate,
    count_crossed_funding_windows,
    evaluate_intel_adjustment,
    prune_old_intel_history,
    save_intel_snapshot,
)
from app.engine.risk_engine import evaluate_order_risk
from app.engine.signal_engine import evaluate_symbol_with_reason
from app.engine.time_machine import run_time_machine, simulate_single_trade
from app.engine.trade_manager import manage_open_trades, open_paper_trade

NOW = datetime(2026, 12, 25, 8, 5, 0, tzinfo=timezone.utc)
NOW_MS = int(NOW.timestamp() * 1000)


def _bars(n: int, *, start: float = 100.0, step: float = 0.005, spread: float = 0.008, iv: int = 3_600_000) -> list[dict]:
    out, p, t0 = [], start, NOW_MS - n * iv
    for i in range(n):
        op, cl = p, p * (1.0 + step)
        out.append({
            "open_time": t0 + i * iv, "open": op,
            "high": max(op, cl) * (1.0 + spread * 0.4),
            "low": min(op, cl) * (1.0 - spread * 0.4),
            "close": cl, "volume": 1000.0, "close_time": t0 + (i + 1) * iv - 1,
        })
        p = cl
    return out


def _setup_db(tmp_path: Path) -> Path:
    db = tmp_path / "s23.db"
    init_db(db)
    seed_defaults(db, settings=Settings(db_path=str(db)))
    with transaction(db) as conn:
        conn.executemany(
            "INSERT INTO coins (symbol, status, is_eligible, tick_size, step_size, min_qty, min_notional, updated_at) VALUES (?, 'TRADING', 1, 0.01, 0.01, 0.01, 5.0, ?);",
            [(s, NOW.isoformat()) for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT")],
        )
    return db


def _sig(sym: str = "SOLUSDT", side: str = "LONG", sl: float = 98.0, tp1: float = 103.0, tp2: float = 106.0) -> dict:
    return {"symbol": sym, "side": side, "tier": "STRONG", "stop_loss": sl, "tp1": tp1, "tp2": tp2, "strategy_name": "mtf_ema_pullback_v1", "technique_name": "EMA", "regime": "STRONG_TREND"}


def test_btc_leader_gate_dump_pump_and_neutral() -> None:
    b15, b1h = _bars(20, step=0.001), _bars(70, step=0.001)
    assert compute_btc_gate(b15, b1h, now_ms=NOW_MS)["block_alt_long"] is False

    dump15 = list(b15)
    dump15[-1] = {**dump15[-1], "open": 100.0, "close": 98.2, "low": 98.0, "high": 100.1}
    g = compute_btc_gate(dump15, b1h, now_ms=NOW_MS)
    assert g["block_alt_long"] is True and g["btc_regime"] == "STRONG_DUMP"

    pump15 = list(b15)
    pump15[-1] = {**pump15[-1], "open": 100.0, "close": 101.8, "low": 99.9, "high": 102.0}
    gp = compute_btc_gate(pump15, b1h, now_ms=NOW_MS)
    assert gp["block_alt_short"] is True and gp["btc_regime"] == "STRONG_PUMP"


def test_intel_vetoes_and_positive_scoring() -> None:
    ok, veto, _d, _t = evaluate_intel_adjustment("LONG", {"funding_rate": 0.0012})
    assert ok is False and "extreme_long_funding" in str(veto)
    ok2, veto2, _d2, _t2 = evaluate_intel_adjustment("LONG", {"spread_pct": 0.25})
    assert ok2 is False and "wide_spread" in str(veto2)
    ok3, veto3, _d3, _t3 = evaluate_intel_adjustment("LONG", {"taker_buy_sell_ratio": 0.5, "orderbook_imbalance": -0.5})
    assert ok3 is False and veto3 is not None
    ok4, veto4, delta, tags = evaluate_intel_adjustment(
        "LONG", {"funding_rate": -0.0002, "oi_change_pct": 2.5, "whale_ls_ratio": 1.4, "retail_ls_ratio": 0.8, "taker_buy_sell_ratio": 1.25, "orderbook_imbalance": 0.3}
    )
    assert ok4 is True and veto4 is None and delta > 0 and "oi_expansion_confirm" in tags


def test_signal_engine_btc_gate_vetoes_alt_only() -> None:
    h4, h1, m15 = _bars(210, step=0.008, iv=14_400_000), _bars(210, step=0.005, iv=3_600_000), _bars(140, step=0.003, iv=900_000)
    sig, veto = evaluate_symbol_with_reason("SOLUSDT", m15, h1, h4, now_ms=NOW_MS, btc_gate={"block_alt_long": True, "reason": "btc_dump"})
    assert sig is None and str(veto).startswith("btc_gate:")


def test_time_machine_strict_samples_and_maker_fees() -> None:
    bars = _bars(120, step=0.004)
    res_strict = run_time_machine(bars, side="LONG", strategy_name="donchian_breakout_v1", strict_min_samples=True, now_ms=NOW_MS)
    assert res_strict["strategy_family"] == "donchian_breakout_v1"
    if res_strict["trades_tested"] < 4:
        assert res_strict["passed"] is False and res_strict["reason"].startswith("insufficient_samples_")

    t_bars = [
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5},
        {"open": 102.0, "high": 109.0, "low": 101.5, "close": 108.5},
    ]
    taker = simulate_single_trade(t_bars, 1, side="LONG", stop_dist=2.0, maker_entry=False)
    maker = simulate_single_trade(t_bars, 1, side="LONG", stop_dist=2.0, maker_entry=True)
    assert taker is not None and maker is not None and maker["fees"] < taker["fees"]


def test_portfolio_heat_and_margin_guards_with_be_unlock(tmp_path: Path) -> None:
    db = _setup_db(tmp_path)
    with transaction(db) as conn:
        assert open_paper_trade(conn, "A", _sig("BTCUSDT", side="LONG"), market_price=100.0, now_dt=NOW, tz_name="UTC")["opened"] is True
        assert open_paper_trade(conn, "A", _sig("ETHUSDT", side="LONG"), market_price=100.0, now_dt=NOW, tz_name="UTC")["opened"] is True
        assert open_paper_trade(conn, "A", _sig("SOLUSDT", side="SHORT", sl=102.0, tp1=97.0, tp2=94.0), market_price=100.0, now_dt=NOW, tz_name="UTC")["opened"] is True
        # Verify portfolio_heat_cap_reached fires cleanly (3x0.5%=~1.5% > temp 1.4% cap)
        from dataclasses import replace as _dc_rep
        from app.engine.risk_engine import RISK_PROFILES as _RP
        _orig_a = _RP["A"]
        _RP["A"] = _dc_rep(_orig_a, max_portfolio_heat_pct=0.014)
        try:
            r4 = evaluate_order_risk(conn, "A", _sig("XRPUSDT", side="SHORT", sl=102.0, tp1=97.0, tp2=94.0), entry_price=100.0, now_dt=NOW)
            assert r4["approved"] is False and r4["reason"] == "portfolio_heat_cap_reached"
        finally:
            _RP["A"] = _orig_a
        # Account B ($20, 1.5%=$0.30): 2 trades at 0.8% SL use ~$12+ margin (~60%+); 3rd exceeds 80% cap!
        assert open_paper_trade(conn, "B", _sig("BTCUSDT", sl=99.2, tp1=101.2, tp2=102.4), market_price=100.0, vault_approved=True, now_dt=NOW, tz_name="UTC")["opened"] is True
        assert open_paper_trade(conn, "B", _sig("ETHUSDT", sl=99.2, tp1=101.2, tp2=102.4), market_price=100.0, vault_approved=True, now_dt=NOW, tz_name="UTC")["opened"] is True
        r3b = open_paper_trade(conn, "B", _sig("SOLUSDT", sl=99.2, tp1=101.2, tp2=102.4), market_price=100.0, vault_approved=True, now_dt=NOW, tz_name="UTC")
        assert r3b["opened"] is False and r3b["reason"] == "portfolio_margin_cap_reached"


def test_funding_settlement_idempotent_and_reconciles(tmp_path: Path) -> None:
    p, slot = count_crossed_funding_windows(datetime(2026, 12, 25, 7, 50, tzinfo=timezone.utc), NOW)
    assert p == 1 and slot == datetime(2026, 12, 25, 8, 0, tzinfo=timezone.utc)
    db = _setup_db(tmp_path)
    opened_at = datetime(2026, 12, 25, 7, 50, tzinfo=timezone.utc)
    with transaction(db) as conn:
        op_a = open_paper_trade(conn, "A", _sig("SOLUSDT", side="LONG"), market_price=100.0, now_dt=opened_at, tz_name="UTC")
        op_b = open_paper_trade(conn, "B", _sig("ETHUSDT", side="SHORT", sl=105.0, tp1=92.5, tp2=88.0), market_price=100.0, vault_approved=True, now_dt=opened_at, tz_name="UTC")
        assert op_a["opened"] and op_b["opened"]
        ev1 = manage_open_trades(conn, "A", {"SOLUSDT": 100.0}, funding_map={"SOLUSDT": 0.0005}, now_dt=NOW)
        ev2 = manage_open_trades(conn, "A", {"SOLUSDT": 100.0}, funding_map={"SOLUSDT": 0.0005}, now_dt=NOW + timedelta(minutes=5))
        manage_open_trades(conn, "B", {"ETHUSDT": 100.0}, funding_map={"ETHUSDT": 0.0005}, now_dt=NOW)
        assert any(e["event"] == "FUNDING_SETTLED" for e in ev1)
        assert not any(e["event"] == "FUNDING_SETTLED" for e in ev2)
        fp_a = float(conn.execute("SELECT funding_paid FROM trades WHERE id = ?;", (op_a["trade_id"],)).fetchone()[0])
        fp_b = float(conn.execute("SELECT funding_paid FROM trades WHERE id = ?;", (op_b["trade_id"],)).fetchone()[0])
        assert fp_a > 0.0 and fp_b < 0.0
        for acct in ("A", "B"):
            acc = conn.execute("SELECT start_balance, cash FROM accounts WHERE id = ?;", (acct,)).fetchone()
            s = float(conn.execute("SELECT COALESCE(SUM(realized_pnl), 0.0) FROM trades WHERE account_id = ?;", (acct,)).fetchone()[0])
            assert abs(float(acc["cash"]) - (float(acc["start_balance"]) + s)) < 1e-5


def test_intel_history_archive_and_prune(tmp_path: Path) -> None:
    db = _setup_db(tmp_path)
    with transaction(db) as conn:
        save_intel_snapshot(conn, {"symbol": "SOLUSDT", "funding_rate": 0.0001, "oi_change_pct": 2.1, "fear_greed": 55, "recorded_at": "2020-01-01T00:00:00+00:00"})
        save_intel_snapshot(conn, {"symbol": "SOLUSDT", "funding_rate": 0.0002, "oi_change_pct": 3.2, "fear_greed": 60, "recorded_at": NOW.isoformat()})
        assert prune_old_intel_history(conn, keep_days=180) == 1
        assert conn.execute("SELECT COUNT(*) FROM market_intel_history;").fetchone()[0] == 1


def test_owner_intel_endpoint_concealed_from_viewer(monkeypatch, tmp_path: Path) -> None:
    login_limiter.reset()
    db = tmp_path / "intel_api.db"
    monkeypatch.setenv("DB_PATH", str(db))
    monkeypatch.setenv("ENABLE_LIVE_FEEDS", "0")
    monkeypatch.setenv("ADMIN_SLUG", "s23-hidden-999")
    monkeypatch.setenv("OWNER_EMAIL", "o23@test.local")
    monkeypatch.setenv("OWNER_PASSWORD", "OwnerPass23!")
    reset_settings_cache()
    init_db(db)
    seed_defaults(db)
    with transaction(db) as conn:
        conn.execute("INSERT INTO users (email, password_hash, role, is_active, created_at) VALUES ('v23@test.local', ?, 'VIEWER', 1, ?);", (hash_password("Viewer23!"), NOW.isoformat()))
    anon, viewer, owner = TestClient(main_mod.app), TestClient(main_mod.app), TestClient(main_mod.app)
    assert anon.get("/api/owner/intel").status_code == 401
    assert viewer.post("/api/auth/login", json={"email": "v23@test.local", "password": "Viewer23!"}).status_code == 200
    assert viewer.get("/api/owner/intel").status_code == 404
    assert owner.post("/ctrl-s23-hidden-999/api/login", json={"email": "o23@test.local", "password": "OwnerPass23!"}).status_code == 200
    r = owner.get("/api/owner/intel")
    assert r.status_code == 200 and "history" in r.json() and "status" in r.json()
    reset_settings_cache()
