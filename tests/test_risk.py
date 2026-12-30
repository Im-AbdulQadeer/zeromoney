"""Offline unit tests for Step 07 Risk Engine, Profit Lock, Trailing Stop & exact PnL."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.database import get_connection, init_db, transaction
from app.core.seed import seed_defaults
from app.engine.risk_engine import evaluate_order_risk, round_step_down
from app.engine.trade_manager import manage_open_trades, open_paper_trade

NOW = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)


def _setup_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "risk.db"
    init_db(db_file)
    seed_defaults(db_file, settings=Settings(db_path=str(db_file)))
    with transaction(db_file) as conn:
        conn.executemany(
            """
            INSERT INTO coins (
                symbol, status, is_eligible, tick_size, step_size, min_qty, min_notional, updated_at
            ) VALUES (?, 'TRADING', 1, 0.01, ?, ?, ?, ?)
            """,
            [
                ("SOLUSDT", 0.01, 0.01, 5.0, NOW.isoformat()),
                ("ETHUSDT", 0.001, 0.001, 5.0, NOW.isoformat()),
                ("BTCUSDT", 0.001, 0.001, 5.0, NOW.isoformat()),
                ("ADAUSDT", 1.0, 1.0, 5.0, NOW.isoformat()),
                ("BIGMINUSDT", 0.001, 0.001, 20.0, NOW.isoformat()),
            ],
        )
    return db_file


def _sig(symbol: str = "SOLUSDT", side: str = "LONG", tier: str = "STRONG", sl: float = 98.0, tp1: float = 103.0, tp2: float = 106.0) -> dict:
    return {
        "symbol": symbol,
        "side": side,
        "tier": tier,
        "stop_loss": sl,
        "tp1": tp1,
        "tp2": tp2,
        "strategy_name": "mtf_ema_pullback_v1",
        "technique_name": "EMA Pullback",
        "regime": "STRONG_TREND",
    }


def test_decimal_step_down_never_rounds_up() -> None:
    assert round_step_down(1.2399, 0.01) == 1.23
    assert round_step_down(0.0099, 0.01) == 0.0
    assert round_step_down(15.9, 1.0) == 15.0
    assert round_step_down(-1.0, 0.01) == 0.0


def test_account_b_strict_guards(tmp_path: Path) -> None:
    db_file = _setup_db(tmp_path)
    with transaction(db_file) as conn:
        # PRACTICE rejected on B
        r1 = open_paper_trade(conn, "B", _sig(tier="PRACTICE"), market_price=100.0, vault_approved=True, now_dt=NOW, tz_name="UTC")
        assert r1 == {"opened": False, "reason": "tier_practice_not_allowed_for_B"}

        # Missing Knowledge Vault approval rejected on B
        r2 = open_paper_trade(conn, "B", _sig(tier="STRONG"), market_price=100.0, vault_approved=False, now_dt=NOW, tz_name="UTC")
        assert r2 == {"opened": False, "reason": "vault_approval_required"}

        # Coin with min_notional=20 and 5% SL forces $1.00 risk > B's $0.30 cap -> REJECTED!
        r3 = open_paper_trade(
            conn, "B", _sig(symbol="BIGMINUSDT", sl=95.0, tp1=107.5, tp2=112.5),
            market_price=100.0, vault_approved=True, now_dt=NOW, tz_name="UTC",
        )
        assert r3["opened"] is False
        assert r3["reason"] == "below_min_notional"

        # Fee-drag check: tiny stop/TP1 where round-trip fees eat >20% of TP1 profit -> REJECTED
        r4 = open_paper_trade(
            conn, "B", _sig(symbol="SOLUSDT", sl=99.5, tp1=100.4, tp2=102.0),
            market_price=100.0, vault_approved=True, now_dt=NOW, tz_name="UTC",
        )
        assert r4["opened"] is False
        assert r4["reason"].startswith("excess_fee_drag_")

        # Max 3 open trades on B
        for sym in ("SOLUSDT", "ETHUSDT", "BTCUSDT"):
            ok = open_paper_trade(conn, "B", _sig(symbol=sym, sl=95.0, tp1=107.5, tp2=112.5), market_price=100.0, vault_approved=True, now_dt=NOW, tz_name="UTC")
            assert ok["opened"] is True
            assert ok["risk_usd"] <= 0.37

        fourth = open_paper_trade(conn, "B", _sig(symbol="ADAUSDT"), market_price=100.0, vault_approved=True, now_dt=NOW, tz_name="UTC")
        assert fourth == {"opened": False, "reason": "max_open_trades_reached"}


def test_duplicate_symbol_blocked_but_a_and_b_isolated(tmp_path: Path) -> None:
    db_file = _setup_db(tmp_path)
    with transaction(db_file) as conn:
        ra1 = open_paper_trade(conn, "A", _sig(tier="PRACTICE"), market_price=100.0, now_dt=NOW, tz_name="UTC")
        assert ra1["opened"] is True
        ra_dup = open_paper_trade(conn, "A", _sig(tier="STRONG"), market_price=100.0, now_dt=NOW, tz_name="UTC")
        assert ra_dup == {"opened": False, "reason": "duplicate_open_symbol"}

        # Account B can independently hold the same symbol SOLUSDT
        rb = open_paper_trade(conn, "B", _sig(tier="STRONG"), market_price=100.0, vault_approved=True, now_dt=NOW, tz_name="UTC")
        assert rb["opened"] is True


def test_profit_lock_breakeven_and_exact_cash_reconciliation(tmp_path: Path) -> None:
    db_file = _setup_db(tmp_path)
    with transaction(db_file) as conn:
        opened = open_paper_trade(conn, "A", _sig(sl=98.0, tp1=103.0, tp2=106.0), market_price=100.0, now_dt=NOW, tz_name="UTC")
        assert opened["opened"] is True

        # TP1 hit -> partial 50% close + Break-Even Profit Lock
        ev1 = manage_open_trades(conn, "A", {"SOLUSDT": 103.2}, now_dt=NOW + timedelta(minutes=15))
        assert any(e["event"] == "PROFIT_LOCKED" for e in ev1)

        row = conn.execute("SELECT * FROM trades WHERE id = ?;", (opened["trade_id"],)).fetchone()
        assert row["status"] == "PARTIAL"
        assert row["profit_locked"] == 1
        assert row["stop_loss"] > row["entry_price"]

        # Price crashes below original SL (98.0) -> exits at Break-Even Lock, total trade STILL PROFITABLE!
        ev2 = manage_open_trades(conn, "A", {"SOLUSDT": 100.05}, now_dt=NOW + timedelta(minutes=30))
        closed = [e for e in ev2 if e["event"] == "CLOSED"]
        assert len(closed) == 1
        assert closed[0]["exit_reason"] == "BREAKEVEN_LOCK"
        assert closed[0]["realized_pnl"] > 0.0

        # Exact penny reconciliation: cash == start_balance + SUM(realized_pnl)
        acc = conn.execute("SELECT start_balance, cash FROM accounts WHERE id = 'A';").fetchone()
        pnl_sum = float(conn.execute("SELECT COALESCE(SUM(realized_pnl), 0.0) FROM trades WHERE account_id = 'A';").fetchone()[0])
        assert math.isclose(float(acc["cash"]), float(acc["start_balance"]) + pnl_sum, abs_tol=1e-6)


def test_atr_trailing_stop_ratchets_forward_only(tmp_path: Path) -> None:
    db_file = _setup_db(tmp_path)
    with transaction(db_file) as conn:
        opened = open_paper_trade(conn, "A", _sig(sl=98.0, tp1=103.0, tp2=115.0), market_price=100.0, now_dt=NOW, tz_name="UTC")
        assert opened["opened"] is True

        # Lock profit at 103.2 with ATR=1.0 -> candidate trail = 101.9 > BE
        ev1 = manage_open_trades(conn, "A", {"SOLUSDT": 103.2}, atr_map={"SOLUSDT": 1.0}, now_dt=NOW + timedelta(minutes=10))
        assert any(e["event"] == "PROFIT_LOCKED" for e in ev1)
        assert any(e["event"] == "TRAIL_UPDATED" for e in ev1)
        sl_after_up = float(conn.execute("SELECT stop_loss FROM trades WHERE id = ?;", (opened["trade_id"],)).fetchone()[0])
        assert math.isclose(sl_after_up, 101.9, abs_tol=0.05)

        # Price moves to 102.5 (lower) -> trailing stop MUST NOT loosen!
        manage_open_trades(conn, "A", {"SOLUSDT": 102.5}, atr_map={"SOLUSDT": 1.0}, now_dt=NOW + timedelta(minutes=20))
        sl_after_pull = float(conn.execute("SELECT stop_loss FROM trades WHERE id = ?;", (opened["trade_id"],)).fetchone()[0])
        assert sl_after_pull == sl_after_up

        # Price hits trailing stop -> closes as TRAILING_STOP with positive profit
        ev3 = manage_open_trades(conn, "A", {"SOLUSDT": 101.5}, atr_map={"SOLUSDT": 1.0}, now_dt=NOW + timedelta(minutes=25))
        closed = [e for e in ev3 if e["event"] == "CLOSED"]
        assert len(closed) == 1 and closed[0]["exit_reason"] == "TRAILING_STOP"
        assert closed[0]["realized_pnl"] > 0.0


def test_daily_loss_limits_cooldown_and_time_stop(tmp_path: Path) -> None:
    db_file = _setup_db(tmp_path)
    with transaction(db_file) as conn:
        # 2 consecutive losses on B -> cooldown triggered
        for i, sym in enumerate(("SOLUSDT", "ETHUSDT")):
            op = open_paper_trade(conn, "B", _sig(symbol=sym), market_price=100.0, vault_approved=True, now_dt=NOW + timedelta(minutes=i), tz_name="UTC")
            assert op["opened"] is True
            ev = manage_open_trades(conn, "B", {sym: 97.5}, now_dt=NOW + timedelta(minutes=i + 5))
            assert any(e["event"] == "CLOSED" and e["exit_reason"] == "STOP_LOSS" for e in ev)

        blocked_cd = open_paper_trade(conn, "B", _sig(symbol="BTCUSDT"), market_price=100.0, vault_approved=True, now_dt=NOW + timedelta(minutes=10), tz_name="UTC")
        assert blocked_cd == {"opened": False, "reason": "cooldown_active"}

        # Account A daily loss limit hit -> blocks entries until next day rollover
        conn.execute("UPDATE accounts SET daily_loss_used = 30.0, trading_day = '2026-12-24' WHERE id = 'A';")
        r_lim = evaluate_order_risk(conn, "A", _sig(), entry_price=100.0, now_dt=NOW)
        assert r_lim == {"approved": False, "reason": "daily_loss_limit_reached"}

        # Next UTC day resets daily_loss_used and allows trading again
        next_day = NOW + timedelta(days=1)
        r_next = open_paper_trade(conn, "A", _sig(), market_price=100.0, now_dt=next_day, tz_name="UTC")
        assert r_next["opened"] is True

        # Time-Stop closes stale trade past 36h
        ev_time = manage_open_trades(conn, "A", {"SOLUSDT": 100.5}, now_dt=next_day + timedelta(hours=37))
        assert any(e["event"] == "CLOSED" and e["exit_reason"] == "TIME_STOP" for e in ev_time)
