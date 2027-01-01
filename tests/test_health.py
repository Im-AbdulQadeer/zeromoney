"""Tests for the Step 12 /health endpoint and disabled API docs."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_mod
from app.core.config import reset_settings_cache


def test_health_returns_200_and_expected_payload(monkeypatch, tmp_path: Path) -> None:
    """GET /health returns 200 with DB/WS/scheduler metadata, and docs stay disabled."""
    test_db = tmp_path / "health.db"
    monkeypatch.setenv("DB_PATH", str(test_db))
    monkeypatch.setenv("ENABLE_LIVE_FEEDS", "0")
    monkeypatch.setenv("OWNER_EMAIL", "")
    monkeypatch.setenv("OWNER_PASSWORD", "")
    reset_settings_cache()
    try:
        with TestClient(main_mod.app) as client:
            response = client.get("/health")
            assert response.status_code == 200
            assert response.json() == {
                "status": "ok",
                "version": "v2-step65",
                "mode": "paper",
                "db": "ok",
                "ws_connected": False,
                "coins_count": 0,
                "scheduler_running": False,
                "price_feed_fresh": False,
                "monitor_age_sec": None,
            }
            assert client.get("/docs").status_code == 404
            assert client.get("/redoc").status_code == 404
            assert client.get("/openapi.json").status_code == 404
    finally:
        reset_settings_cache()
