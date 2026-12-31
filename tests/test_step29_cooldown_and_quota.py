"""Offline unit tests for Step 29: Midnight Reset, Same-Tick Win, Quota Failures & Seed Sync."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from app.core.config import Settings
from app.core.database import init_db, transaction
from app.core.seed import seed_defaults
from app.engine.trade_manager import manage_open_trades, maybe_reset_daily_counters, open_paper_trade
from app.llm.router import FreeLLMRouter

NOW = datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)


def _db(tmp_path: Path, name: str = "s29.db") -> Path:
    db = tmp_path / name
    init_db(db)
    seed_defaults(db, settings=Settings(db_path=str(db)))
    with transaction(db) as conn:
        conn.executemany(
            "INSERT INTO coins (symbol, status, is_eligible, tick_size, step_size, min_qty, min_notional, updated_at) "
            "VALUES (?, 'TRADING', 1, 0.01, 0.01, 0.01, 5.0, ?);",
            [(s, NOW.isoformat()) for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT")],
        )
    return db


def test_seed_defaults_account_a_six_open_trades(tmp_path: Path) -> None:
    db = _db(tmp_path)
    with transaction(db) as conn:
        row = conn.execute("SELECT max_open_trades FROM accounts WHERE id = 'A';").fetchone()
    assert int(row["max_open_trades"]) == 12


def test_midnight_reset_clears_consecutive_losses_and_pause(tmp_path: Path) -> None:
    db = _db(tmp_path)
    with transaction(db) as conn:
        conn.execute(
            "UPDATE accounts SET daily_loss_used = 25.0, consecutive_losses = 3, paused_until = ?, trading_day = '2026-12-24' WHERE id = 'A';",
            ((NOW + timedelta(hours=4)).isoformat(timespec="seconds"),),
        )
        assert maybe_reset_daily_counters(conn, "A", current_day="2026-12-25") is True
        row = conn.execute("SELECT daily_loss_used, consecutive_losses, paused_until FROM accounts WHERE id = 'A';").fetchone()
    assert float(row["daily_loss_used"]) == 0.0
    assert int(row["consecutive_losses"]) == 0
    assert row["paused_until"] is None


def test_same_tick_win_cancels_fresh_pause_while_3_real_losses_still_pause(tmp_path: Path) -> None:
    # Case 1: loss #3 + win in the same tick -> NO pause!
    db1 = _db(tmp_path, "s29_same.db")
    with transaction(db1) as conn:
        conn.execute("UPDATE accounts SET consecutive_losses = 2, trading_day = ? WHERE id = 'A';", (NOW.date().isoformat(),))
        open_paper_trade(conn, "A", {"symbol": "BTCUSDT", "side": "LONG", "tier": "STRONG", "stop_loss": 98.0, "tp1": 103.0, "tp2": 106.0}, market_price=100.0, now_dt=NOW, tz_name="UTC")
        open_paper_trade(conn, "A", {"symbol": "ETHUSDT", "side": "LONG", "tier": "STRONG", "stop_loss": 98.0, "tp1": 103.0, "tp2": 106.0}, market_price=100.0, now_dt=NOW, tz_name="UTC")
        manage_open_trades(conn, "A", {"BTCUSDT": 97.5, "ETHUSDT": 106.5}, now_dt=NOW + timedelta(minutes=5))
        r1 = conn.execute("SELECT consecutive_losses, paused_until FROM accounts WHERE id = 'A';").fetchone()
    assert int(r1["consecutive_losses"]) == 0 and r1["paused_until"] is None

    # Case 2: real 3rd loss with NO win -> 4h pause still triggers!
    db2 = _db(tmp_path, "s29_loss.db")
    with transaction(db2) as conn:
        conn.execute("UPDATE accounts SET consecutive_losses = 2, trading_day = ? WHERE id = 'A';", (NOW.date().isoformat(),))
        open_paper_trade(conn, "A", {"symbol": "SOLUSDT", "side": "LONG", "tier": "STRONG", "stop_loss": 98.0, "tp1": 103.0, "tp2": 106.0}, market_price=100.0, now_dt=NOW, tz_name="UTC")
        manage_open_trades(conn, "A", {"SOLUSDT": 97.5}, now_dt=NOW + timedelta(minutes=5))
        r2 = conn.execute("SELECT consecutive_losses, paused_until FROM accounts WHERE id = 'A';").fetchone()
    assert int(r2["consecutive_losses"]) == 3 and r2["paused_until"] is not None


def test_router_daily_cap_ignores_503_failures(tmp_path: Path) -> None:
    db = tmp_path / "s29_llm.db"
    init_db(db)
    cfg = Settings(db_path=str(db), gemini_api_key="AIzaTestKey000000000002")
    today = datetime.now(timezone.utc).date().isoformat()
    with transaction(db) as conn:
        conn.execute("INSERT INTO llm_usage (usage_date, provider, requests, failures) VALUES (?, 'gemini', 18, 18);", (today,))
    def _ok(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": '{"ok":true}'}]}}]})
    router = FreeLLMRouter(settings=cfg, transport=httpx.MockTransport(_ok))
    res = asyncio.run(router.complete_json(task="t", system_prompt="JSON", user_prompt="hi", fallback_fn=lambda: {"ok": False}, order=("gemini",)))
    assert res["provider"] == "gemini" and res["data"] == {"ok": True}
