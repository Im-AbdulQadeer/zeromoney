"""Offline unit tests for Step 30: /history close-time sort & /api/reports/daily Viewer safety."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_mod
from app.core.auth import hash_password, login_limiter
from app.core.config import Settings, reset_settings_cache
from app.core.database import init_db, transaction
from app.core.seed import seed_defaults
from app.engine.reports import build_live_day_snapshot, explain_exit_reason

NOW = datetime(2026, 12, 25, 10, 0, 0, tzinfo=timezone.utc)


def _setup_api(monkeypatch, tmp_path: Path):
    login_limiter.reset()
    db = tmp_path / "s30.db"
    monkeypatch.setenv("DB_PATH", str(db))
    monkeypatch.setenv("ENABLE_LIVE_FEEDS", "0")
    monkeypatch.setenv("ADMIN_SLUG", "s30-hidden-303")
    monkeypatch.setenv("OWNER_EMAIL", "o30@test.local")
    monkeypatch.setenv("OWNER_PASSWORD", "OwnerPass30!")
    reset_settings_cache()
    init_db(db)
    seed_defaults(db)
    with transaction(db) as conn:
        conn.execute(
            "INSERT INTO users (email, password_hash, role, is_active, created_at) VALUES ('v30@test.local', ?, 'VIEWER', 1, ?);",
            (hash_password("Viewer30!"), NOW.isoformat()),
        )
        # Trade 1: opened earlier, closed LATER (25 Dec 05:00 PKT = 00:00 UTC)
        conn.execute(
            "INSERT INTO trades (account_id, symbol, side, status, qty, remaining_qty, entry_price, exit_price, stop_loss, initial_stop_loss, realized_pnl, fees_paid, profit_locked, strategy_name, technique_name, regime, exit_reason, opened_at, closed_at) "
            "VALUES ('A', 'ENAUSDT', 'LONG', 'CLOSED', 10, 0, 1.0, 1.2, 0.9, 0.9, 20.0, 0.5, 1, 'wf_mtf_ema_4h_enausdt_maker', 'EMA', 'STRONG_TREND', 'TRAILING_STOP', '2026-12-24T10:00:00+00:00', '2026-12-25T00:00:00+00:00');"
        )
        # Trade 2: opened later, closed EARLIER (24 Dec 23:00 PKT = 18:00 UTC)
        conn.execute(
            "INSERT INTO trades (account_id, symbol, side, status, qty, remaining_qty, entry_price, exit_price, stop_loss, initial_stop_loss, realized_pnl, fees_paid, profit_locked, strategy_name, technique_name, regime, exit_reason, opened_at, closed_at) "
            "VALUES ('A', 'ZILUSDT', 'LONG', 'CLOSED', 10, 0, 1.0, 0.9, 0.9, 0.9, -10.0, 0.3, 0, 'legacy_taker', 'EMA', 'STRONG_TREND', 'MOMENTUM_DECAY', '2026-12-24T12:00:00+00:00', '2026-12-24T18:00:00+00:00');"
        )
    return db


def test_momentum_decay_exit_reason_explained() -> None:
    msg = explain_exit_reason("MOMENTUM_DECAY")
    assert "10h" in msg or "stalled" in msg.lower()


def test_history_api_sorts_by_closed_at_desc(monkeypatch, tmp_path: Path) -> None:
    _setup_api(monkeypatch, tmp_path)
    try:
        viewer = TestClient(main_mod.app)
        assert viewer.post("/api/auth/login", json={"email": "v30@test.local", "password": "Viewer30!"}).status_code == 200
        rows = viewer.get("/api/trades?status=CLOSED").json()["trades"]
        assert len(rows) == 2
        assert rows[0]["symbol"] == "ENAUSDT"
        assert rows[1]["symbol"] == "ZILUSDT"
    finally:
        reset_settings_cache()


def test_daily_reports_pkt_day_boundaries(tmp_path: Path) -> None:
    db = tmp_path / "s30_pkt.db"
    init_db(db)
    seed_defaults(db, settings=Settings(db_path=str(db)))
    with transaction(db) as conn:
        # 2026-12-24T19:30:00+00:00 == 2026-12-25 00:30 AM PKT!
        conn.execute(
            "INSERT INTO trades (account_id, symbol, side, status, qty, remaining_qty, entry_price, exit_price, stop_loss, initial_stop_loss, realized_pnl, fees_paid, profit_locked, strategy_name, regime, exit_reason, opened_at, closed_at) "
            "VALUES ('A', 'SOLUSDT', 'LONG', 'CLOSED', 1, 0, 100, 110, 95, 95, 10.0, 0.2, 1, 'wf_maker', 'STRONG_TREND', 'TP2', '2026-12-24T15:00:00+00:00', '2026-12-24T19:30:00+00:00');"
        )
        d24 = build_live_day_snapshot(conn, "2026-12-24", now_utc=NOW)
        d25 = build_live_day_snapshot(conn, "2026-12-25", now_utc=NOW)
    assert d24["accounts"]["A"]["summary"]["closed_count"] == 0
    assert d25["accounts"]["A"]["summary"]["closed_count"] == 1
    assert d25["accounts"]["A"]["summary"]["realized_pnl"] == 10.0


def test_daily_reports_conceals_owner_details_from_viewer(monkeypatch, tmp_path: Path) -> None:
    _setup_api(monkeypatch, tmp_path)
    try:
        anon, viewer, owner = TestClient(main_mod.app), TestClient(main_mod.app), TestClient(main_mod.app)
        assert anon.get("/api/reports/daily?day=2026-12-25").status_code == 401
        assert viewer.post("/api/auth/login", json={"email": "v30@test.local", "password": "Viewer30!"}).status_code == 200
        vr = viewer.get("/api/reports/daily?day=2026-12-25")
        assert vr.status_code == 200
        v_txt = vr.text
        assert "owner_details" not in v_txt and "wf_mtf_ema_4h_enausdt_maker" not in v_txt and "MAKER" not in v_txt
        assert vr.json()["accounts"]["A"]["summary"]["closed_count"] == 1

        assert owner.post("/ctrl-s30-hidden-303/api/login", json={"email": "o30@test.local", "password": "OwnerPass30!"}).status_code == 200
        or_ = owner.get("/api/reports/daily?day=2026-12-25")
        assert or_.status_code == 200
        t0 = or_.json()["accounts"]["A"]["closed_trades"][0]
        assert t0["owner_details"]["exec_mode"] == "MAKER"
    finally:
        reset_settings_cache()


def test_daily_reports_rejects_bad_date(monkeypatch, tmp_path: Path) -> None:
    _setup_api(monkeypatch, tmp_path)
    try:
        viewer = TestClient(main_mod.app)
        assert viewer.post("/api/auth/login", json={"email": "v30@test.local", "password": "Viewer30!"}).status_code == 200
        assert viewer.get("/api/reports/daily?day=not-a-date").status_code == 400
    finally:
        reset_settings_cache()
