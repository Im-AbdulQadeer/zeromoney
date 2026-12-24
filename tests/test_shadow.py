"""Offline unit tests for Step 08 Shadow Arena & One-Way Knowledge Vault (A -> B)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.database import init_db, transaction
from app.core.seed import seed_defaults
from app.engine.knowledge_vault import (
    get_vault_summary,
    is_pattern_approved_for_b,
    record_account_a_closed_trade,
)
from app.engine.shadow_engine import (
    evaluate_shadow_promotions,
    get_promoted_strategies,
    manage_shadow_trades,
    open_shadow_trade,
    register_shadow_strategy,
)

NOW = datetime(2026, 12, 24, 14, 0, 0, tzinfo=timezone.utc)


def _setup_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "shadow.db"
    init_db(db_file)
    seed_defaults(db_file, settings=Settings(db_path=str(db_file)))
    return db_file


def _sig(symbol: str = "SOLUSDT", side: str = "LONG", sl: float = 98.0, tp1: float = 103.0, tp2: float = 106.0) -> dict:
    return {"symbol": symbol, "side": side, "stop_loss": sl, "tp1": tp1, "tp2": tp2}


def test_shadow_isolation_and_partial_profit_lock(tmp_path: Path) -> None:
    db_file = _setup_db(tmp_path)
    with transaction(db_file) as conn:
        sid = register_shadow_strategy(
            conn,
            name="cand_ema_test_v2",
            technique_name="Tuned EMA Pullback",
            params={"atr_sl_mult": 1.6, "tp1_rr": 1.5, "tp2_rr": 2.6},
        )
        assert sid > 0

        opened = open_shadow_trade(conn, sid, _sig(), market_price=100.0, now_dt=NOW)
        assert opened["opened"] is True

        # Duplicate open on same (strategy, symbol) blocked
        dup = open_shadow_trade(conn, sid, _sig(), market_price=100.0, now_dt=NOW)
        assert dup == {"opened": False, "reason": "duplicate_shadow_symbol"}

        # TP1 hit -> PARTIAL Profit Lock + BE stop shift
        ev1 = manage_shadow_trades(conn, {"SOLUSDT": 103.5}, now_dt=NOW + timedelta(minutes=15))
        assert any(e["event"] == "PROFIT_LOCKED" for e in ev1)

        # Price crashes below original SL (98.0) -> exits at BE Lock with positive net PnL
        ev2 = manage_shadow_trades(conn, {"SOLUSDT": 97.0}, now_dt=NOW + timedelta(minutes=30))
        closed = [e for e in ev2 if e["event"] == "CLOSED"]
        assert len(closed) == 1
        assert closed[0]["exit_reason"] == "BREAKEVEN_LOCK"
        assert closed[0]["pnl"] > 0.0

        # Account A & B completely untouched!
        acc_a = conn.execute("SELECT cash, equity FROM accounts WHERE id = 'A';").fetchone()
        acc_b = conn.execute("SELECT cash, equity FROM accounts WHERE id = 'B';").fetchone()
        assert acc_a["cash"] == 1000.0 and acc_a["equity"] == 1000.0
        assert acc_b["cash"] == 10.0 and acc_b["equity"] == 10.0
        assert conn.execute("SELECT COUNT(*) FROM trades;").fetchone()[0] == 0


def test_shadow_auto_promotion_and_archival(tmp_path: Path) -> None:
    db_file = _setup_db(tmp_path)
    with transaction(db_file) as conn:
        win_id = register_shadow_strategy(
            conn, name="win_candidate", technique_name="Winner Tech", params={"atr_sl_mult": 1.5}
        )
        lose_id = register_shadow_strategy(
            conn, name="lose_candidate", technique_name="Loser Tech", params={"atr_sl_mult": 1.5}
        )

        # 25 closed trades for winner: 17 wins (+4), 8 losses (-2) -> ROI > 0, PF > 4, DD < 10%
        for i in range(25):
            pnl = 4.0 if i % 3 != 0 else -2.0
            ts = (NOW + timedelta(minutes=i)).isoformat(timespec="seconds")
            conn.execute(
                """
                INSERT INTO shadow_trades (
                    strategy_id, symbol, side, entry_price, stop_loss, qty, pnl, fees, status, opened_at, closed_at
                ) VALUES (?, 'BTCUSDT', 'LONG', 100.0, 98.0, 1.0, ?, 0.1, 'CLOSED', ?, ?);
                """,
                (win_id, pnl, ts, ts),
            )

        # 25 closed trades for loser: mostly losses
        for i in range(25):
            pnl = -3.0 if i % 4 != 0 else 1.5
            ts = (NOW + timedelta(minutes=i)).isoformat(timespec="seconds")
            conn.execute(
                """
                INSERT INTO shadow_trades (
                    strategy_id, symbol, side, entry_price, stop_loss, qty, pnl, fees, status, opened_at, closed_at
                ) VALUES (?, 'ETHUSDT', 'LONG', 100.0, 98.0, 1.0, ?, 0.1, 'CLOSED', ?, ?);
                """,
                (lose_id, pnl, ts, ts),
            )

        res = evaluate_shadow_promotions(conn, now_dt=NOW)
        assert [p["name"] for p in res["promoted"]] == ["win_candidate"]
        assert [a["name"] for a in res["archived"]] == ["lose_candidate"]

        promoted_names = {s["name"] for s in get_promoted_strategies(conn)}
        assert "win_candidate" in promoted_names
        assert "lose_candidate" not in promoted_names

        notes = conn.execute("SELECT source FROM research_notes;").fetchall()
        sources = {n["source"] for n in notes}
        assert {"shadow_promotion", "shadow_archived"}.issubset(sources)


def test_knowledge_vault_one_way_bridge_and_blacklist(tmp_path: Path) -> None:
    db_file = _setup_db(tmp_path)
    with transaction(db_file) as conn:
        # Initially unapproved for Account B
        ok, reason = is_pattern_approved_for_b(
            conn, symbol="AVAXUSDT", regime="STRONG_TREND", strategy_name="mtf_ema_pullback_v1"
        )
        assert ok is False and reason == "awaiting_account_a_proof"

        # Account B trades strictly rejected from entering Knowledge Vault
        with pytest.raises(ValueError, match="Account A closed trades"):
            record_account_a_closed_trade(
                conn,
                {
                    "account_id": "B",
                    "status": "CLOSED",
                    "symbol": "BTCUSDT",
                    "regime": "STRONG_TREND",
                    "strategy_name": "mtf_ema_pullback_v1",
                    "technique_name": "EMA Pullback",
                },
            )

        # Insert 5 winning closed Account A trades across coins -> graduates AGG key to B!
        for i, sym in enumerate(("BTCUSDT", "ETHUSDT", "SOLUSDT", "BTCUSDT", "ETHUSDT")):
            ts = (NOW + timedelta(minutes=i)).isoformat(timespec="seconds")
            conn.execute(
                """
                INSERT INTO trades (
                    account_id, symbol, side, status, qty, remaining_qty,
                    entry_price, stop_loss, initial_stop_loss, realized_pnl, fees_paid,
                    strategy_name, technique_name, regime, opened_at, closed_at
                ) VALUES ('A', ?, 'LONG', 'CLOSED', 1.0, 0.0, 100.0, 98.0, 98.0, ?, 0.1,
                          'mtf_ema_pullback_v1', 'EMA Pullback', 'STRONG_TREND', ?, ?);
                """,
                (sym, 12.0 if i != 2 else -4.0, ts, ts),
            )
            row = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT 1;").fetchone()
            record_account_a_closed_trade(conn, row)

        ok2, reason2 = is_pattern_approved_for_b(
            conn, symbol="AVAXUSDT", regime="STRONG_TREND", strategy_name="mtf_ema_pullback_v1"
        )
        assert ok2 is True and reason2 == "strategy_regime_approved"

        # Now insert 3 losing trades on BADUSDT -> auto-blacklists BADUSDT for B!
        for i in range(3):
            ts = (NOW + timedelta(minutes=30 + i)).isoformat(timespec="seconds")
            conn.execute(
                """
                INSERT INTO trades (
                    account_id, symbol, side, status, qty, remaining_qty,
                    entry_price, stop_loss, initial_stop_loss, realized_pnl, fees_paid,
                    strategy_name, technique_name, regime, opened_at, closed_at
                ) VALUES ('A', 'BADUSDT', 'LONG', 'CLOSED', 1.0, 0.0, 100.0, 98.0, 98.0, -5.0, 0.1,
                          'mtf_ema_pullback_v1', 'EMA Pullback', 'STRONG_TREND', ?, ?);
                """,
                (ts, ts),
            )
            row = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT 1;").fetchone()
            record_account_a_closed_trade(conn, row)

        ok_bad, reason_bad = is_pattern_approved_for_b(
            conn, symbol="BADUSDT", regime="STRONG_TREND", strategy_name="mtf_ema_pullback_v1"
        )
        assert ok_bad is False and reason_bad == "coin_blacklisted_in_vault"

        summary = get_vault_summary(conn)
        assert summary["approved_count"] >= 1
        assert summary["blacklisted_count"] == 1
