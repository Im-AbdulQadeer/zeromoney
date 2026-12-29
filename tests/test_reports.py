"""Offline unit tests for Step 11 Midnight PKT Reports and Autonomous Scheduler."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.core.config import Settings
from app.core.database import get_connection, init_db, transaction
from app.core.seed import seed_defaults
from app.engine.indicators import ema
from app.engine.reports import explain_exit_reason, generate_midnight_reports, pkt_day_bounds_utc_iso
from app.engine.scheduler import AutonomousScheduler
from app.llm.router import FreeLLMRouter


def _setup_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "sched.db"
    init_db(db_file)
    seed_defaults(db_file, settings=Settings(db_path=str(db_file)))
    return db_file


def test_pkt_day_bounds_and_reason_text() -> None:
    s_iso, e_iso = pkt_day_bounds_utc_iso("2026-12-23")
    assert s_iso == "2026-12-22T19:00:00+00:00"
    assert e_iso == "2026-12-23T19:00:00+00:00"
    assert "Profit Lock" in explain_exit_reason("BREAKEVEN_LOCK")
    assert "Stop-Loss" in explain_exit_reason("STOP_LOSS")


def test_midnight_report_separates_a_b_and_pk_window(tmp_path: Path) -> None:
    db_file = _setup_db(tmp_path)
    with transaction(db_file) as conn:
        # Inside 2026-12-23 PKT window (UTC 2026-12-22T19:00 .. 2026-12-23T19:00)
        conn.executemany(
            """
            INSERT INTO trades (
                account_id, symbol, side, status, qty, remaining_qty,
                entry_price, stop_loss, initial_stop_loss, realized_pnl, fees_paid,
                exit_reason, strategy_name, opened_at, closed_at
            ) VALUES (?, ?, 'LONG', 'CLOSED', 1.0, 0.0, 100.0, 98.0, 98.0, ?, 0.1, ?, 'mtf_ema_pullback_v1', ?, ?);
            """,
            [
                ("A", "SOLUSDT", 25.0, "TP2", "2026-12-23T01:00:00+00:00", "2026-12-23T05:00:00+00:00"),
                ("A", "ETHUSDT", -8.0, "STOP_LOSS", "2026-12-23T06:00:00+00:00", "2026-12-23T09:00:00+00:00"),
                ("A", "OLDUSDT", 99.0, "TP2", "2026-12-23T19:00:00+00:00", "2026-12-23T20:00:00+00:00"),  # NEXT PKT day!
                ("B", "BTCUSDT", 1.2, "TRAILING_STOP", "2026-12-23T02:00:00+00:00", "2026-12-23T08:00:00+00:00"),
            ],
        )
        res = generate_midnight_reports(conn, report_date_str="2026-12-23", usd_pkr_rate=280.0)

    pa = res["A"]["public_summary"]
    pb = res["B"]["public_summary"]
    assert pa["total_trades"] == 2
    assert pa["wins"] == 1 and pa["losses"] == 1
    assert pa["net_pnl_usdt"] == 17.0
    assert pa["net_pnl_pkr"] == 4760.0
    assert pa["best_trade"]["symbol"] == "SOLUSDT"
    assert pa["worst_trade"]["symbol"] == "ETHUSDT"

    assert pb["total_trades"] == 1
    assert pb["net_pnl_usdt"] == 1.2
    assert pb["net_pnl_pkr"] == 336.0

    with get_connection(db_file) as conn:
        notifs = conn.execute("SELECT account_id, ntype FROM notifications;").fetchall()
        assert {(r["account_id"], r["ntype"]) for r in notifs} == {
            ("A", "midnight_report"),
            ("B", "midnight_report"),
        }
        stored = conn.execute("SELECT payload_json FROM reports WHERE report_date='2026-12-23' AND account_id='A';").fetchone()
        assert json.loads(stored["payload_json"])["owner_details"]["strategy_breakdown"]["mtf_ema_pullback_v1"]["trades"] == 2


class _FakeMarketData:
    def __init__(self, m15, h1, h4, px: float) -> None:
        self._m15, self._h1, self._h4, self._px = m15, h1, h4, px

    async def fetch_klines(self, symbol: str, interval: str, limit: int = 200):
        del symbol, limit
        return {"15m": self._m15, "1h": self._h1, "4h": self._h4}.get(interval, [])

    def get_live_quotes(self, symbols: list[str]):
        return {s: {"last_price": self._px} for s in symbols}

    def get_status(self):
        return {"ws_connected": True, "total_coins": 1}


def _pullback_mtf():
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    def _tb(n, pct_step, spread, iv):
        out, p, t0 = [], 100.0, now_ms - n * iv
        for i in range(n):
            op, cl = p, p * (1.0 + pct_step)
            ot = t0 + i * iv
            out.append({"open_time": ot, "open": op, "high": max(op, cl) * (1 + spread * 0.4), "low": min(op, cl) * (1 - spread * 0.4), "close": cl, "volume": 1000.0, "close_time": ot + iv - 1})
            p = cl
        return out

    h4 = _tb(210, 0.008, 0.006, 14_400_000)
    h1 = _tb(210, 0.005, 0.006, 3_600_000)
    m15 = _tb(140, 0.003, 0.008, 900_000)
    cl15 = np.array([float(c["close"]) for c in m15], dtype=np.float64)
    ef = float(ema(cl15[:-2], 20)[-1])
    tp, tl = int(m15[-2]["open_time"]), int(m15[-1]["open_time"])
    m15[-2] = {"open_time": tp, "open": float(cl15[-3]), "high": float(cl15[-3]) * 1.002, "low": ef * 0.998, "close": ef * 0.999, "volume": 1000.0, "close_time": tp + 899_999}
    m15[-1] = {"open_time": tl, "open": ef * 0.999, "high": ef * 1.0035, "low": ef * 0.9985, "close": ef * 1.003, "volume": 2000.0, "close_time": tl + 899_999}
    return m15, h1, h4


def test_scheduler_scan_oversight_and_midnight_idempotency(tmp_path: Path) -> None:
    db_file = _setup_db(tmp_path)
    cfg = Settings(db_path=str(db_file), enable_live_feeds=False)
    m15, h1, h4 = _pullback_mtf()
    px = float(m15[-1]["close"])

    with transaction(db_file) as conn:
        conn.execute(
            """
            INSERT INTO coins (
                symbol, status, is_eligible, tick_size, step_size, min_qty, min_notional,
                last_price, volume_24h, updated_at
            ) VALUES ('SOLUSDT', 'TRADING', 1, 0.01, 0.01, 0.01, 5.0, ?, 50000000.0, '2026-12-24T00:00:00+00:00');
            """,
            (px,),
        )

    sched = AutonomousScheduler(
        market_data=_FakeMarketData(m15, h1, h4, px),  # type: ignore[arg-type]
        llm_router=FreeLLMRouter(settings=cfg),
        settings=cfg,
    )

    scan = asyncio.run(sched.run_scan_cycle(symbols=["SOLUSDT"], inter_delay=0.0))
    assert scan["scanned"] == 1
    assert scan["opened_a"] == 1
    assert scan["opened_b"] == 0  # Account B waits for Vault proof!

    hr = asyncio.run(sched.run_hourly_cycle())
    assert "promotions" in hr and "oversight" in hr

    now_utc = datetime(2026, 12, 24, 19, 1, 0, tzinfo=timezone.utc)  # 00:01 AM PKT next day
    first = asyncio.run(sched.maybe_run_midnight_pk_job(now_dt=now_utc))
    assert first is not None and first["today_pkt"] == "2026-12-25"
    second = asyncio.run(sched.maybe_run_midnight_pk_job(now_dt=now_utc))
    assert second is None  # idempotent!
