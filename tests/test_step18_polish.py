"""Tests for Step 18: safe coins filter, same-side cap, live PnL, and /history."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

import app.main as main_mod
from app.core.auth import hash_password, login_limiter
from app.core.config import Settings, reset_settings_cache
from app.core.database import init_db, transaction, utc_now_iso
from app.core.seed import seed_defaults
from app.engine.market_data import classify_symbol
from app.engine.risk_engine import evaluate_order_risk
from app.engine.trade_manager import open_paper_trade

NOW = datetime(2026, 12, 24, 15, 0, 0, tzinfo=timezone.utc)


def test_meme_and_thin_coins_blocked() -> None:
    now_ms = int(time.time() * 1000)

    def _s(sym: str, base: str):
        return {
            "symbol": sym,
            "baseAsset": base,
            "quoteAsset": "USDT",
            "contractType": "PERPETUAL",
            "status": "TRADING",
            "underlyingType": "COIN",
            "onboardDate": now_ms - 180 * 86_400 * 1000,
        }

    assert classify_symbol(_s("USELESSUSDT", "USELESS"), volume_24h=80_000_000.0, now_ms=now_ms) == (
        False,
        "meme_risky",
    )
    assert classify_symbol(_s("PEPEUSDT", "PEPE"), volume_24h=100_000_000.0, now_ms=now_ms) == (
        False,
        "meme_risky",
    )
    assert classify_symbol(_s("THINUSDT", "THIN"), volume_24h=12_000_000.0, now_ms=now_ms) == (
        False,
        "low_volume",
    )
    assert classify_symbol(_s("SOLUSDT", "SOL"), volume_24h=45_000_000.0, now_ms=now_ms) == (True, None)


def test_account_a_max_two_same_direction_guard(tmp_path: Path) -> None:
    db_file = tmp_path / "dir.db"
    init_db(db_file)
    seed_defaults(db_file, settings=Settings(db_path=str(db_file)))
    with transaction(db_file) as conn:
        for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "BNBUSDT", "DOGEUSDT", "XRPUSDT"):
            conn.execute(
                "INSERT INTO coins (symbol, status, is_eligible, tick_size, step_size, min_qty, min_notional, updated_at) VALUES (?, 'TRADING', 1, 0.01, 0.01, 0.01, 5.0, ?);",
                (sym, NOW.isoformat()),
            )

        def _sig(s, side="LONG"):
            sl, tp1, tp2 = (98.0, 103.0, 106.0) if side == "LONG" else (102.0, 97.0, 94.0)
            return {"symbol": s, "side": side, "tier": "STRONG", "stop_loss": sl, "tp1": tp1, "tp2": tp2}

        assert open_paper_trade(conn, "A", _sig("BTCUSDT", "LONG"), market_price=100.0, now_dt=NOW, tz_name="UTC")["opened"] is True
        assert open_paper_trade(conn, "A", _sig("ETHUSDT", "LONG"), market_price=100.0, now_dt=NOW, tz_name="UTC")["opened"] is True
        assert open_paper_trade(conn, "A", _sig("SOLUSDT", "LONG"), market_price=100.0, now_dt=NOW, tz_name="UTC")["opened"] is True
        assert open_paper_trade(conn, "A", _sig("ADAUSDT", "LONG"), market_price=100.0, now_dt=NOW, tz_name="UTC")["opened"] is True
        assert open_paper_trade(conn, "A", _sig("BNBUSDT", "LONG"), market_price=100.0, now_dt=NOW, tz_name="UTC")["opened"] is True
        assert open_paper_trade(conn, "A", _sig("DOGEUSDT", "LONG"), market_price=100.0, now_dt=NOW, tz_name="UTC")["opened"] is True
        # 7th simultaneous LONG on Account A must be blocked (Step 49 max_same_side_open=6)!
        fourth = evaluate_order_risk(conn, "A", _sig("XRPUSDT", "LONG"), entry_price=100.0, now_dt=NOW)
        assert fourth == {"approved": False, "reason": "max_same_direction_reached"}
        # Once 1 winner locks Break-Even ($0 heat), SHORT diversification on a fresh coin is allowed!
        conn.execute("UPDATE trades SET profit_locked = 1 WHERE account_id = 'A' AND symbol = 'BTCUSDT';")
        assert open_paper_trade(conn, "A", _sig("XRPUSDT", "SHORT"), market_price=100.0, now_dt=NOW, tz_name="UTC")["opened"] is True


def test_live_floating_pnl_today_pnl_and_history_page(monkeypatch, tmp_path: Path) -> None:
    login_limiter.reset()
    db_file = tmp_path / "livepnl.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("ENABLE_LIVE_FEEDS", "0")
    monkeypatch.setenv("OWNER_EMAIL", "")
    monkeypatch.setenv("OWNER_PASSWORD", "")
    reset_settings_cache()
    init_db(db_file)
    seed_defaults(db_file)
    now = utc_now_iso()

    with transaction(db_file) as conn:
        conn.execute(
            "INSERT INTO users (email, password_hash, role, is_active, created_at) VALUES ('v@test.local', ?, 'VIEWER', 1, ?);",
            (hash_password("Viewer123!"), now),
        )
        conn.execute(
            "INSERT INTO coins (symbol, status, is_eligible, last_price, change_24h_pct, volume_24h, updated_at) VALUES ('SOLUSDT', 'TRADING', 1, 105.0, 5.0, 50000000, ?);",
            (now,),
        )
        conn.execute(
            """
            INSERT INTO trades (
                account_id, symbol, side, status, qty, remaining_qty,
                entry_price, stop_loss, initial_stop_loss, tp1, tp2, realized_pnl, fees_paid, opened_at
            ) VALUES ('A', 'SOLUSDT', 'LONG', 'OPEN', 2.0, 2.0, 100.0, 98.0, 98.0, 103.0, 106.0, -0.10, 0.10, ?);
            """,
            (now,),
        )

    with TestClient(main_mod.app) as client:
        # Inject live price 105.0 into in-memory market_data cache
        main_mod.app.state.market_data._coins["SOLUSDT"] = type(
            "C",
            (),
            {
                "last_price": 105.0,
                "change_24h_pct": 5.0,
                "volume_24h": 50_000_000.0,
                "is_eligible": 1,
                "block_reason": None,
                "updated_at": now,
            },
        )()

        assert client.post("/api/auth/login", json={"email": "v@test.local", "password": "Viewer123!"}).status_code == 200
        trades = client.get("/api/trades?status=ACTIVE").json()["trades"]
        assert len(trades) == 1
        assert trades[0]["live_price"] == 105.0
        assert trades[0]["unrealized_pnl"] == 10.0
        assert trades[0]["total_pnl"] == 9.9  # +10 unrealized - 0.10 entry fee!

        accts = client.get("/api/accounts").json()["accounts"]
        acc_a = next(a for a in accts if a["id"] == "A")
        assert acc_a["unrealized_pnl"] == 10.0
        assert acc_a["today_pnl"] == 9.9
        assert acc_a["invested"] == 40.0  # (2 * 100) / 5x

        assert client.get("/api/coins/scores").status_code == 200
        hist = client.get("/history")
        assert hist.status_code == 200
        assert "/owner/" not in hist.text
    reset_settings_cache()
