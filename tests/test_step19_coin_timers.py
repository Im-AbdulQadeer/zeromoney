"""Tests for Step 19 timers, 6 chart timeframes, live RAM quote endpoint & Coin closed trades."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_mod
from app.core.auth import hash_password, login_limiter
from app.core.config import reset_settings_cache
from app.core.database import init_db, transaction, utc_now_iso
from app.core.seed import seed_defaults
from app.engine.market_data import KLINE_TTL_SECONDS


def test_six_timeframes_supported_and_coin_timers_isolated(monkeypatch, tmp_path: Path) -> None:
    assert {"1m", "5m", "15m", "1h", "4h", "1d"}.issubset(KLINE_TTL_SECONDS.keys())

    login_limiter.reset()
    db_file = tmp_path / "step19.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("ENABLE_LIVE_FEEDS", "0")
    reset_settings_cache()
    init_db(db_file)
    seed_defaults(db_file)
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat(timespec="seconds")
    future_iso = (now + timedelta(minutes=25)).isoformat(timespec="seconds")

    with transaction(db_file) as conn:
        conn.execute(
            "INSERT INTO users (email, password_hash, role, is_active, created_at) VALUES ('v19@test.local', ?, 'VIEWER', 1, ?);",
            (hash_password("Viewer19!"), now_iso),
        )
        conn.execute(
            "INSERT INTO coins (symbol, status, is_eligible, last_price, change_24h_pct, volume_24h, updated_at) VALUES ('BTCUSDT', 'TRADING', 1, 96000.0, 2.4, 900000000, ?);",
            (now_iso,),
        )
        conn.execute(
            """
            INSERT INTO signals (
                account_id, symbol, side, timeframe, tier, score,
                entry_low, entry_high, stop_loss, tp1, tp2, rr, status,
                strategy_name, technique_name, regime, expires_at, created_at
            ) VALUES ('A', 'BTCUSDT', 'LONG', '1h', 'STRONG', 86, 95500, 96200, 94000, 98500, 101000, 2.5, 'PENDING',
                      'SECRET_S19', 'SECRET_T19', 'STRONG_TREND', ?, ?);
            """,
            (future_iso, now_iso),
        )
        conn.execute(
            """
            INSERT INTO trades (
                account_id, symbol, side, status, qty, remaining_qty,
                entry_price, stop_loss, initial_stop_loss, exit_price, realized_pnl, fees_paid,
                exit_reason, opened_at, closed_at
            ) VALUES ('A', 'BTCUSDT', 'LONG', 'CLOSED', 0.01, 0.0, 94000, 93000, 93000, 95500, 14.5, 0.2,
                      'TP2', ?, ?);
            """,
            (now_iso, now_iso),
        )

    with TestClient(main_mod.app) as client:
        assert client.get("/api/coin/BTCUSDT/quote").status_code == 401
        assert client.post("/api/auth/login", json={"email": "v19@test.local", "password": "Viewer19!"}).status_code == 200

        q = client.get("/api/coin/BTCUSDT/quote")
        assert q.status_code == 200 and q.json()["last_price"] == 96000.0

        for tf in ("1m", "5m", "15m", "1h", "4h", "1d"):
            detail = client.get(f"/api/coin/BTCUSDT?interval={tf}")
            assert detail.status_code == 200
            body = detail.json()
            assert body["interval"] == tf
            assert len(body["closed_trades"]) == 1
            assert body["latest_signal"]["confirmed"] is False
            assert body["latest_signal"]["confirm_hint"]
            assert "SECRET_S19" not in detail.text
            assert "SECRET_T19" not in detail.text

        html = client.get("/coin/BTCUSDT").text
        for item in ("EMA", "RSI", "MACD", "Fullscreen", "1m", "5m", "1d"):
            assert item in html
        assert "Owner Entry Reason" not in html  # strictly hidden from Viewer!
    reset_settings_cache()
