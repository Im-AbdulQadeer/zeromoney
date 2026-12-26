"""Strict security tests for Step 31: hide internal exit techniques from Viewers across all APIs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_mod
from app.core.auth import hash_password, login_limiter
from app.core.config import reset_settings_cache
from app.core.database import init_db, transaction
from app.core.seed import seed_defaults

NOW = datetime(2026, 12, 25, 10, 0, 0, tzinfo=timezone.utc)
FORBIDDEN_TOKENS = (
    "TRAILING_STOP", "MOMENTUM_DECAY", "STOP_LOSS", "BREAKEVEN_LOCK", "TIME_STOP",
    "dynamic ATR", "trailing stop", "stalled intraday", "after 10h", "mandatory Stop-Loss", "Profit Lock",
)


def _setup(monkeypatch, tmp_path: Path):
    login_limiter.reset()
    db = tmp_path / "s31.db"
    monkeypatch.setenv("DB_PATH", str(db))
    monkeypatch.setenv("ENABLE_LIVE_FEEDS", "0")
    monkeypatch.setenv("ADMIN_SLUG", "s31-hidden-311")
    monkeypatch.setenv("OWNER_EMAIL", "o31@test.local")
    monkeypatch.setenv("OWNER_PASSWORD", "OwnerPass31!")
    reset_settings_cache()
    init_db(db)
    seed_defaults(db)
    with transaction(db) as conn:
        conn.execute(
            "INSERT INTO users (email, password_hash, role, is_active, created_at) VALUES ('v31@test.local', ?, 'VIEWER', 1, ?);",
            (hash_password("Viewer31!"), NOW.isoformat()),
        )
        conn.execute(
            "INSERT INTO coins (symbol, status, is_eligible, tick_size, step_size, min_qty, min_notional, last_price, volume_24h, updated_at) "
            "VALUES ('ENAUSDT', 'TRADING', 1, 0.001, 0.1, 0.1, 5.0, 1.2, 50000000.0, ?);",
            (NOW.isoformat(),),
        )
        rows = [
            ("ENAUSDT", 20.59, "TRAILING_STOP", "2026-12-25T07:18:00+00:00"),
            ("STRKUSDT", -6.64, "MOMENTUM_DECAY", "2026-12-25T07:18:00+00:00"),
            ("WLDUSDT", -10.75, "STOP_LOSS", "2026-12-25T00:14:00+00:00"),
        ]
        for sym, pnl, reason, closed_at in rows:
            conn.execute(
                "INSERT INTO trades (account_id, symbol, side, status, qty, remaining_qty, entry_price, exit_price, stop_loss, initial_stop_loss, realized_pnl, fees_paid, profit_locked, strategy_name, technique_name, regime, exit_reason, opened_at, closed_at) "
                "VALUES ('A', ?, 'LONG', 'CLOSED', 10, 0, 1.0, 1.1, 0.9, 0.9, ?, 0.3, 1, 'wf_ema_4h_maker', 'EMA', 'STRONG_TREND', ?, '2026-12-24T20:00:00+00:00', ?);",
                (sym, pnl, reason, closed_at),
            )
        payload = {
            "report_date": "2026-12-25",
            "account_id": "A",
            "public_summary": {
                "total_trades": 3,
                "best_trade": {"symbol": "ENAUSDT", "realized_pnl": 20.59, "exit_reason": "TRAILING_STOP", "reason": "Locked profit captured by dynamic ATR trailing stop."},
                "worst_trade": {"symbol": "WLDUSDT", "realized_pnl": -10.75, "exit_reason": "STOP_LOSS", "reason": "Cut cleanly by mandatory Stop-Loss to protect capital."},
            },
        }
        conn.execute(
            "INSERT INTO reports (report_date, account_id, payload_json, created_at) VALUES ('2026-12-25', 'A', ?, ?);",
            (json.dumps(payload), NOW.isoformat()),
        )
    return db


def _clients(monkeypatch, tmp_path: Path):
    _setup(monkeypatch, tmp_path)
    viewer, owner = TestClient(main_mod.app), TestClient(main_mod.app)
    assert viewer.post("/api/auth/login", json={"email": "v31@test.local", "password": "Viewer31!"}).status_code == 200
    assert owner.post("/ctrl-s31-hidden-311/api/login", json={"email": "o31@test.local", "password": "OwnerPass31!"}).status_code == 200
    return viewer, owner


def test_trades_and_history_mask_exit_reason_for_viewer(monkeypatch, tmp_path: Path) -> None:
    try:
        viewer, owner = _clients(monkeypatch, tmp_path)
        vt = viewer.get("/api/trades?status=CLOSED")
        assert vt.status_code == 200
        for bad in FORBIDDEN_TOKENS:
            assert bad not in vt.text, f"Leaked {bad} to Viewer on /api/trades"
        reasons = {r["symbol"]: r["exit_reason"] for r in vt.json()["trades"]}
        assert reasons["ENAUSDT"] == "CLOSED_PROFIT"
        assert reasons["STRKUSDT"] == "CLOSED_LOSS"
        assert reasons["WLDUSDT"] == "CLOSED_LOSS"

        ot = owner.get("/api/trades?status=CLOSED").json()["trades"]
        oreasons = {r["symbol"]: r["exit_reason"] for r in ot}
        assert oreasons == {"ENAUSDT": "TRAILING_STOP", "STRKUSDT": "MOMENTUM_DECAY", "WLDUSDT": "STOP_LOSS"}
    finally:
        reset_settings_cache()


def test_coin_detail_masks_exit_reason_for_viewer(monkeypatch, tmp_path: Path) -> None:
    try:
        viewer, owner = _clients(monkeypatch, tmp_path)
        vc = viewer.get("/api/coin/ENAUSDT")
        assert vc.status_code == 200
        assert "TRAILING_STOP" not in vc.text
        assert vc.json()["closed_trades"][0]["exit_reason"] == "CLOSED_PROFIT"
        assert owner.get("/api/coin/ENAUSDT").json()["closed_trades"][0]["exit_reason"] == "TRAILING_STOP"
    finally:
        reset_settings_cache()


def test_daily_report_masks_exit_reason_and_explanation_for_viewer(monkeypatch, tmp_path: Path) -> None:
    try:
        viewer, owner = _clients(monkeypatch, tmp_path)
        vr = viewer.get("/api/reports/daily?day=2026-12-25")
        assert vr.status_code == 200
        for bad in FORBIDDEN_TOKENS:
            assert bad not in vr.text, f"Leaked {bad} to Viewer on /api/reports/daily"
        or_ = owner.get("/api/reports/daily?day=2026-12-25")
        assert "TRAILING_STOP" in or_.text and "MOMENTUM_DECAY" in or_.text and "dynamic ATR" in or_.text
    finally:
        reset_settings_cache()


def test_midnight_public_reports_masks_best_worst_for_viewer(monkeypatch, tmp_path: Path) -> None:
    try:
        viewer, owner = _clients(monkeypatch, tmp_path)
        vr = viewer.get("/api/reports")
        assert vr.status_code == 200
        for bad in FORBIDDEN_TOKENS:
            assert bad not in vr.text, f"Leaked {bad} to Viewer on /api/reports"
        s = vr.json()["reports"][0]["summary"]
        assert s["best_trade"]["exit_reason"] == "CLOSED_PROFIT"
        assert s["worst_trade"]["exit_reason"] == "CLOSED_LOSS"
        assert "TRAILING_STOP" in owner.get("/api/reports").text
    finally:
        reset_settings_cache()
