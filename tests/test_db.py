"""Comprehensive tests for config, SQLite WAL DB, seeding, and A/B isolation."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest

from app.core.config import Settings, load_settings, reset_settings_cache
from app.core.database import (
    check_db_health,
    get_connection,
    init_db,
    transaction,
    utc_now_iso,
)
from app.core.seed import seed_defaults

EXPECTED_TABLES = {
    "accounts",
    "users",
    "sessions",
    "audit_logs",
    "coins",
    "signals",
    "trades",
    "equity_snapshots",
    "follow_pins",
    "shadow_strategies",
    "shadow_trades",
    "knowledge_vault",
    "research_notes",
    "agent_runs",
    "agent_messages",
    "issues_tickets",
    "fix_proposals",
    "reports",
    "notifications",
    "push_subscriptions",
    "llm_usage",
    "settings",
}


def test_config_handles_blank_env_and_hides_secrets(tmp_path: Path) -> None:
    """Blank .env values fall back cleanly and secrets are omitted from repr()."""
    keys = ("PORT", "BACKUP_RETENTION_DAYS", "DEFAULT_USD_PKR_RATE", "SECRET_KEY", "ENABLE_LIVE_FEEDS")
    saved = {k: os.environ.get(k) for k in keys}
    env_file = tmp_path / ".env"
    env_file.write_text(
        "PORT=\nBACKUP_RETENTION_DAYS=\nDEFAULT_USD_PKR_RATE=\nENABLE_LIVE_FEEDS=\nSECRET_KEY=topsecret123\n",
        encoding="utf-8",
    )
    try:
        for key in keys:
            os.environ.pop(key, None)
        reset_settings_cache()
        cfg = load_settings(env_path=env_file)
        assert cfg.host == "127.0.0.1"
        assert cfg.port == 8000
        assert cfg.timezone == "Asia/Karachi"
        assert cfg.enable_live_feeds is True
        assert cfg.backup_retention_days == 14
        assert cfg.default_usd_pkr_rate == 278.0
        assert cfg.contact_email == "work.abdul.qadeer@gmail.com"
        assert cfg.portfolio_url == "abdulqadeer.me"
        assert cfg.secret_key == "topsecret123"
        assert "topsecret123" not in repr(cfg)
    finally:
        for key, prev in saved.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev
        reset_settings_cache()


def test_pragmas_and_complete_schema(tmp_path: Path) -> None:
    """WAL mode, memory cap, foreign_keys, busy_timeout, and all 22 tables are active."""
    db_file = tmp_path / "zeromoney.db"
    assert check_db_health(db_file) is False
    assert not db_file.exists()

    init_db(db_file)
    assert check_db_health(db_file) is True

    with get_connection(db_file) as conn:
        journal = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        busy_timeout = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        foreign_keys = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        cache_size = conn.execute("PRAGMA cache_size;").fetchone()[0]
        synchronous = conn.execute("PRAGMA synchronous;").fetchone()[0]

        assert str(journal).lower() == "wal"
        assert busy_timeout == 5000
        assert foreign_keys == 1
        assert cache_size == -4000
        assert synchronous == 1  # NORMAL

        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
            ).fetchall()
        }
        assert EXPECTED_TABLES.issubset(tables)

        indexes = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND name LIKE 'idx_%';"
            ).fetchall()
        }
        assert {
            "idx_trades_account_status",
            "idx_signals_account_status",
            "idx_signals_symbol_created",
            "idx_trades_symbol_opened",
            "idx_shadow_trades_strategy_status",
            "idx_reports_date_account",
        }.issubset(indexes)


def test_seed_defaults_idempotent_and_exact_limits(tmp_path: Path) -> None:
    """Seeding creates exact A/B limits, PKR fallback, and 3 promoted strategies without overwriting."""
    db_file = tmp_path / "seed.db"
    init_db(db_file)
    isolated_settings = Settings(db_path=str(db_file))

    first = seed_defaults(db_file, settings=isolated_settings)
    assert first == {"accounts": 2, "settings": 1, "strategies": 3, "owners": 0}

    with transaction(db_file) as conn:
        conn.execute("UPDATE accounts SET cash=987.5, equity=990.0 WHERE id='A';")
        conn.execute("UPDATE settings SET value='280.50' WHERE key='usd_pkr_rate';")

    second = seed_defaults(db_file, settings=isolated_settings)
    assert second == {"accounts": 0, "settings": 0, "strategies": 0, "owners": 0}

    with get_connection(db_file) as conn:
        acc_a = dict(conn.execute("SELECT * FROM accounts WHERE id='A';").fetchone())
        acc_b = dict(conn.execute("SELECT * FROM accounts WHERE id='B';").fetchone())

        assert acc_a["start_balance"] == 1000.0
        assert acc_a["daily_loss_limit"] == 30.0
        assert acc_a["max_open_trades"] == 12
        assert acc_a["cash"] == 987.5
        assert acc_a["equity"] == 990.0

        assert acc_b["start_balance"] == 20.0
        assert acc_b["cash"] == 20.0
        assert acc_b["equity"] == 20.0
        assert acc_b["daily_loss_limit"] == 1.0
        assert acc_b["max_open_trades"] == 3

        rate = conn.execute("SELECT value FROM settings WHERE key='usd_pkr_rate';").fetchone()["value"]
        assert rate == "280.50"

        strategies = conn.execute(
            "SELECT name, status, params_json FROM shadow_strategies ORDER BY name;"
        ).fetchall()
        assert len(strategies) == 3
        for row in strategies:
            assert row["status"] == "PROMOTED"
            params = json.loads(row["params_json"])
            assert "atr_sl_mult" in params
            assert params.get("breakeven_after_tp1") is True


def test_check_constraints_reject_invalid_account_id_and_enums(tmp_path: Path) -> None:
    """SQLite CHECK constraints reject account_id='C', invalid enums, and bad foreign keys."""
    db_file = tmp_path / "checks.db"
    init_db(db_file)
    seed_defaults(db_file, settings=Settings(db_path=str(db_file)))
    now = utc_now_iso()

    with pytest.raises(sqlite3.IntegrityError):
        with transaction(db_file) as conn:
            conn.execute(
                """
                INSERT INTO accounts (
                    id, name, start_balance, cash, equity,
                    daily_loss_limit, max_open_trades, trading_day, updated_at
                ) VALUES ('C', 'Invalid', 100, 100, 100, 5, 1, '2026-12-24', ?)
                """,
                (now,),
            )

    with pytest.raises(sqlite3.IntegrityError):
        with transaction(db_file) as conn:
            conn.execute(
                """
                INSERT INTO trades (
                    account_id, symbol, side, status, qty, remaining_qty,
                    entry_price, stop_loss, initial_stop_loss, opened_at
                ) VALUES ('C', 'BTCUSDT', 'LONG', 'OPEN', 1.0, 1.0, 100000, 99000, 99000, ?)
                """,
                (now,),
            )

    with pytest.raises(sqlite3.IntegrityError):
        with transaction(db_file) as conn:
            conn.execute(
                """
                INSERT INTO trades (
                    account_id, symbol, side, status, qty, remaining_qty,
                    entry_price, stop_loss, initial_stop_loss, opened_at
                ) VALUES ('A', 'BTCUSDT', 'LONG', 'OPEN', 1.0, 1.5, 100000, 99000, 99000, ?)
                """,
                (now,),
            )

    with pytest.raises(sqlite3.IntegrityError):
        with transaction(db_file) as conn:
            conn.execute(
                """
                INSERT INTO signals (
                    account_id, symbol, side, timeframe, tier, score,
                    entry_low, entry_high, stop_loss, created_at
                ) VALUES ('A', 'ETHUSDT', 'LONG', '15m', 'INVALID', 80, 3000, 3010, 2950, ?)
                """,
                (now,),
            )

    with pytest.raises(sqlite3.IntegrityError):
        with transaction(db_file) as conn:
            conn.execute(
                """
                INSERT INTO trades (
                    account_id, signal_id, symbol, side, status, qty, remaining_qty,
                    entry_price, stop_loss, initial_stop_loss, opened_at
                ) VALUES ('A', 99999, 'BTCUSDT', 'LONG', 'OPEN', 1.0, 1.0, 100000, 99000, 99000, ?)
                """,
                (now,),
            )


def test_strict_account_isolation_and_rollback(tmp_path: Path) -> None:
    """Trades, signals, and balance updates in A never leak into B; errors roll back."""
    db_file = tmp_path / "isolation.db"
    init_db(db_file)
    seed_defaults(db_file, settings=Settings(db_path=str(db_file)))
    now = utc_now_iso()

    with transaction(db_file) as conn:
        sig_cur = conn.execute(
            """
            INSERT INTO signals (
                account_id, symbol, side, timeframe, tier, score,
                entry_low, entry_high, stop_loss, tp1, tp2, rr, created_at
            ) VALUES ('A', 'SOLUSDT', 'LONG', '15m', 'PRACTICE', 72, 180, 181, 175, 188, 195, 1.6, ?)
            """,
            (now,),
        )
        signal_id = sig_cur.lastrowid
        conn.execute(
            """
            INSERT INTO trades (
                account_id, signal_id, symbol, side, status, qty, remaining_qty,
                entry_price, stop_loss, initial_stop_loss, tp1, tp2, opened_at
            ) VALUES ('A', ?, 'SOLUSDT', 'LONG', 'OPEN', 2.0, 2.0, 180.5, 175.0, 175.0, 188.0, 195.0, ?)
            """,
            (signal_id, now),
        )
        conn.execute("UPDATE accounts SET cash=639.0 WHERE id='A';")

    with get_connection(db_file) as conn:
        trades_a = conn.execute("SELECT * FROM trades WHERE account_id='A';").fetchall()
        trades_b = conn.execute("SELECT * FROM trades WHERE account_id='B';").fetchall()
        signals_b = conn.execute("SELECT * FROM signals WHERE account_id='B';").fetchall()
        cash_b = conn.execute("SELECT cash FROM accounts WHERE id='B';").fetchone()["cash"]

        assert len(trades_a) == 1
        assert trades_a[0]["symbol"] == "SOLUSDT"
        assert trades_b == []
        assert signals_b == []
        assert cash_b == 20.0

    with pytest.raises(RuntimeError):
        with transaction(db_file) as conn:
            conn.execute("UPDATE accounts SET cash=1.0 WHERE id='B';")
            raise RuntimeError("force rollback")

    with get_connection(db_file) as conn:
        cash_b_after = conn.execute("SELECT cash FROM accounts WHERE id='B';").fetchone()["cash"]
        assert cash_b_after == 20.0


def test_foreign_key_cascade_on_sessions(tmp_path: Path) -> None:
    """Deleting a user cascades to sessions when PRAGMA foreign_keys=ON."""
    db_file = tmp_path / "fk.db"
    init_db(db_file)
    now = utc_now_iso()

    with transaction(db_file) as conn:
        u_id = conn.execute(
            "INSERT INTO users (email, password_hash, role, created_at) VALUES (?, ?, 'VIEWER', ?)",
            ("viewer@example.com", "hashed", now),
        ).lastrowid
        conn.execute(
            "INSERT INTO sessions (user_id, token_hash, created_at, last_seen) VALUES (?, 'tok123', ?, ?)",
            (u_id, now, now),
        )

    with transaction(db_file) as conn:
        conn.execute("DELETE FROM users WHERE id=?;", (u_id,))

    with get_connection(db_file) as conn:
        remaining = conn.execute("SELECT COUNT(*) FROM sessions;").fetchone()[0]
        assert remaining == 0
