"""Isolate pytest from real server .env (e.g. APP_ENV=production)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from app.core.config import reset_settings_cache


@pytest.fixture(autouse=True)
def _isolate_from_server_dotenv(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("ENABLE_LIVE_FEEDS", "0")
    monkeypatch.setenv("OWNER_EMAIL", "")
    monkeypatch.setenv("OWNER_PASSWORD", "")
    monkeypatch.setenv("ADMIN_SLUG", "")
    reset_settings_cache()
    try:
        yield
    finally:
        reset_settings_cache()
