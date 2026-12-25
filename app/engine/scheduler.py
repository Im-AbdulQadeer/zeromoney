"""Lightweight 24/7 asyncio autonomous scheduler (1 GB RAM Azure VM safe).

Cadences:
- Every 20s: Open trade management (SL, Profit Lock, ATR Trail, Time-Stop, Shadow).
- Every 10m: Polite rotating scan of top 25 liquid eligible coins -> Signal -> Time
             Machine -> Shadow testing -> Vault -> CRO -> Paper Trade Execution.
- Every 60m: Meta-Supervisor, Internal Auditor, Issues Researcher, Shadow Promotion.
- Daily 00:00 PKT: Daily loss reset + Midnight Dual-Account Report + AI Strategy Board.

Never holds a SQLite transaction open during async HTTP klines fetches.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import math
import time
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from typing import Any

from app.agents.company import (
    process_signal_pipeline,
    run_ai_agent_briefs,
    run_daily_strategy_board,
    run_hourly_oversight,
    run_trade_management_step,
)
from app.core.config import Settings, get_settings
from app.core.database import get_connection, transaction, utc_now_iso
from app.core.backup import create_backup
from app.core.push import dispatch_pending_notifications
from app.engine.indicators import atr, drop_unclosed_candles
from app.engine.intel import MarketIntelService, compute_btc_gate, save_intel_snapshot
from app.engine.market_data import MarketDataService, read_usd_pkr_rate_from_db
from app.engine.reports import generate_midnight_reports, get_tz
from app.engine.shadow_engine import (
    evaluate_shadow_promotions,
    get_promoted_strategies,
    manage_shadow_trades,
    open_shadow_trade,
)
from app.engine.signal_engine import evaluate_symbol
from app.engine.trade_manager import maybe_reset_daily_counters
from app.llm.router import FreeLLMRouter

logger = logging.getLogger(__name__)

FAST_MONITOR_SECONDS = 20.0
SCAN_INTERVAL_SECONDS = 600.0        # 10 minutes
OVERSIGHT_INTERVAL_SECONDS = 3600.0  # 1 hour
EQUITY_SNAPSHOT_INTERVAL_SECONDS = 300.0
SCAN_BATCH_SIZE = 25
SCAN_INTER_COIN_DELAY_SECONDS = 0.35


def _insert_notification(
    conn,
    *,
    account_id: str | None,
    audience: str,
    ntype: str,
    title: str,
    body: str,
    sentiment: str,
) -> None:
    conn.execute(
        """
        INSERT INTO notifications (account_id, audience, ntype, title, body, sentiment, is_read, created_at)
        VALUES (?, ?, ?, ?, ?, ?, 0, ?);
        """,
        (account_id, audience, ntype, title[:140], body[:400], sentiment, utc_now_iso()),
    )


def _compute_atr_15m(candles_15m: list[dict[str, Any]]) -> float | None:
    closed = drop_unclosed_candles(candles_15m)
    if len(closed) < 20:
        return None
    hi = [float(c["high"]) for c in closed]
    lo = [float(c["low"]) for c in closed]
    cl = [float(c["close"]) for c in closed]
    vals = atr(hi, lo, cl, 14)
    if len(vals) == 0:
        return None
    last = float(vals[-1])
    return last if (math.isfinite(last) and last > 0.0) else None


class AutonomousScheduler:
    """Single low-RAM async loop coordinating trading, Shadow R&D, oversight & reports."""

    def __init__(
        self,
        *,
        market_data: MarketDataService,
        llm_router: FreeLLMRouter,
        settings: Settings | None = None,
    ) -> None:
        self._settings_override = settings
        self._market = market_data
        self._llm = llm_router
        self._task: asyncio.Task[None] | None = None
        self._scan_offset = 0
        self._last_scan_mono = 0.0
        self._last_oversight_mono = 0.0
        self._last_snapshot_mono = 0.0
        self._last_scan_at: str | None = None
        self._atr_map: dict[str, float] = {}
        self._intel = MarketIntelService()

    def _cfg(self) -> Settings:
        return self._settings_override if self._settings_override is not None else get_settings()

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def get_status(self) -> dict[str, Any]:
        return {
            "scheduler_running": self.is_running,
            "last_scan_at": self._last_scan_at,
            "intel": self._intel.get_status(),
        }

    def start(self) -> None:
        if self.is_running:
            return
        self._task = asyncio.create_task(self._main_loop(), name="autonomous-scheduler")
        logger.info("AutonomousScheduler started.")

    async def stop(self) -> None:
        task = self._task
        self._task = None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        logger.info("AutonomousScheduler stopped.")

    def _pick_scan_symbols(self) -> list[str]:
        db_file = self._cfg().db_file
        if not db_file.is_file():
            return []
        with get_connection(db_file, ensure_wal=False) as conn:
            rows = conn.execute(
                """
                SELECT symbol FROM coins
                WHERE is_eligible = 1 AND last_price IS NOT NULL AND last_price > 0
                ORDER BY COALESCE(volume_24h, 0.0) DESC, symbol ASC
                LIMIT 150;
                """
            ).fetchall()
        syms = [str(r["symbol"]) for r in rows]
        if not syms:
            return []
        start = self._scan_offset % len(syms)
        batch = syms[start : start + SCAN_BATCH_SIZE]
        if len(batch) < SCAN_BATCH_SIZE and len(syms) > SCAN_BATCH_SIZE:
            batch.extend(syms[: SCAN_BATCH_SIZE - len(batch)])
        self._scan_offset = (start + SCAN_BATCH_SIZE) % len(syms)
        return batch

    def _collect_open_symbols(self) -> list[str]:
        db_file = self._cfg().db_file
        if not db_file.is_file():
            return []
        with get_connection(db_file, ensure_wal=False) as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT symbol FROM trades WHERE status IN ('OPEN', 'PARTIAL')
                UNION
                SELECT DISTINCT symbol FROM shadow_trades WHERE status IN ('OPEN', 'PARTIAL');
                """
            ).fetchall()
        return [str(r["symbol"]) for r in rows]

    def _emit_trade_events_notifications(self, conn, events: list[dict[str, Any]]) -> None:
        for ev in events:
            acct = ev.get("account_id")
            sym = ev.get("symbol", "")
            etype = ev.get("event")
            if etype == "PROFIT_LOCKED":
                _insert_notification(
                    conn,
                    account_id=acct,
                    audience="ALL",
                    ntype="profit_locked",
                    title=f"[{acct}] Profit Locked: {sym}",
                    body=f"TP1 hit! 50% closed, Stop-Loss shifted to Break-Even ({ev.get('new_stop_loss')}).",
                    sentiment="PROFIT",
                )
            elif etype == "CLOSED":
                pnl = float(ev.get("realized_pnl", 0.0))
                sentiment = "PROFIT" if pnl > 0 else ("LOSS" if pnl < 0 else "INFO")
                sign = "+" if pnl > 0 else ""
                _insert_notification(
                    conn,
                    account_id=acct,
                    audience="ALL",
                    ntype="trade_closed",
                    title=f"[{acct}] Trade Closed: {sym} ({'PROFIT' if pnl > 0 else 'LOSS'})",
                    body=f"PnL: {sign}{pnl:.4f} USDT | Reason: {ev.get('exit_reason')}",
                    sentiment=sentiment,
                )
                if ev.get("cooldown_triggered"):
                    _insert_notification(
                        conn,
                        account_id=acct,
                        audience="ALL",
                        ntype="daily_limit",
                        title=f"[{acct}] Cooldown Triggered",
                        body="Consecutive loss limit reached; new entries paused temporarily.",
                        sentiment="LOSS",
                    )

    async def run_fast_monitor(self) -> dict[str, Any]:
        """Manage open trades & Shadow positions using live in-memory WS quotes."""
        open_syms = await asyncio.to_thread(self._collect_open_symbols)
        quotes = self._market.get_live_quotes(open_syms) if open_syms else {}
        live_prices = {
            sym: float(q["last_price"])
            for sym, q in quotes.items()
            if q.get("last_price") is not None and float(q["last_price"]) > 0.0
        }
        now_mono = time.monotonic()
        record_snap = (now_mono - self._last_snapshot_mono) >= EQUITY_SNAPSHOT_INTERVAL_SECONDS
        if record_snap:
            self._last_snapshot_mono = now_mono

        def _work() -> dict[str, Any]:
            ev_a = []
            ev_b = []
            ev_s = []
            with transaction(self._cfg().db_file) as conn:
                ev_a = run_trade_management_step(
                    conn, "A", live_prices, atr_map=self._atr_map, funding_map=(self._intel.get_funding_map() if self._cfg().enable_live_feeds else None), record_snapshot=record_snap
                )
                ev_b = run_trade_management_step(
                    conn, "B", live_prices, atr_map=self._atr_map, funding_map=(self._intel.get_funding_map() if self._cfg().enable_live_feeds else None), record_snapshot=record_snap
                )
                ev_s = manage_shadow_trades(conn, live_prices)
                self._emit_trade_events_notifications(conn, ev_a + ev_b)
                dispatch_pending_notifications(conn)
            return {"A_events": len(ev_a), "B_events": len(ev_b), "shadow_events": len(ev_s)}

        return await asyncio.to_thread(_work)

    async def run_scan_cycle(
        self, *, symbols: list[str] | None = None, inter_delay: float = SCAN_INTER_COIN_DELAY_SECONDS
    ) -> dict[str, Any]:
        """Scan eligible coins with BTC Leader Gate + lazy derivatives intel fetch."""
        batch = symbols if symbols is not None else await asyncio.to_thread(self._pick_scan_symbols)
        if not batch:
            return {"scanned": 0, "signals": 0, "opened_a": 0, "opened_b": 0, "opened_shadow": 0}

        cfg = self._cfg()
        with get_connection(cfg.db_file, ensure_wal=False) as conn:
            promoted_strats = get_promoted_strategies(conn)
            testing_rows = conn.execute(
                "SELECT id, name, technique_name, params_json FROM shadow_strategies WHERE status = 'TESTING';"
            ).fetchall()

        import json as _json
        testing_strats: list[dict[str, Any]] = []
        for r in testing_rows:
            try:
                p = _json.loads(r["params_json"]) if r["params_json"] else {}
            except ValueError:
                p = {}
            testing_strats.append({"id": int(r["id"]), "name": str(r["name"]), "technique_name": str(r["technique_name"]), "params": p})

        # Global funding + Fear & Greed (1 call / 5m) & BTC Leader Gate (1 call / scan)
        btc_gate = None
        b15 = None
        if cfg.enable_live_feeds:
            try:
                await self._intel.refresh_global()
            except Exception as exc:
                logger.debug("Intel global refresh skipped: %s", exc)
            try:
                b15 = await self._market.fetch_klines("BTCUSDT", "15m", limit=20)
                b1h = await self._market.fetch_klines("BTCUSDT", "1h", limit=60)
                btc_gate = compute_btc_gate(b15, b1h)
                self._intel.set_btc_gate(btc_gate)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("BTC gate skipped: %s", exc)

        quotes = self._market.get_live_quotes(batch)
        signals_found = opened_a = opened_b = opened_shadow = 0

        for sym in batch:
            try:
                c15 = await self._market.fetch_klines(sym, "15m", limit=160)
                c1h = await self._market.fetch_klines(sym, "1h", limit=210)
                c4h = await self._market.fetch_klines(sym, "4h", limit=210)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Kline fetch skipped for %s: %s", sym, exc)
                continue
            if not c15 or not c1h or not c4h:
                continue

            atr_val = _compute_atr_15m(c15)
            if atr_val is not None:
                self._atr_map[sym] = atr_val

            q = quotes.get(sym, {})
            market_price = float(q["last_price"]) if q.get("last_price") else float(c15[-1]["close"])

            # Lazy deep intel: fetch OI/whale/retail/taker/depth ONLY if candle setup triggers
            intel_data = None
            if cfg.enable_live_feeds:
                pre_sig = evaluate_symbol(sym, c15, c1h, c4h, strategies=promoted_strats or None, btc_candles_15m=b15)
                _needs_intel = any(str(s.get('params',{}).get('base_strategy', s.get('name',''))) in ('funding_mean_reversion_v1','oi_divergence_continuation_v1') for s in (promoted_strats or []))
                if pre_sig is not None or _needs_intel:
                    try:
                        intel_data = await self._intel.fetch_symbol_intel(sym)
                        intel_data["fear_greed"] = self._intel.get_fear_greed()
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.debug("Symbol intel skipped for %s: %s", sym, exc)

            def _apply_for_symbol() -> tuple[int, int, int, int]:
                s_cnt = oa = ob = os_ = 0
                with transaction(cfg.db_file) as conn:
                    if intel_data is not None:
                        try:
                            save_intel_snapshot(conn, intel_data)
                        except Exception:
                            pass
                    res = process_signal_pipeline(
                        conn, symbol=sym, candles_15m=c15, candles_1h=c1h, candles_4h=c4h,
                        market_price=market_price, strategies=promoted_strats or None,
                        btc_gate=btc_gate, intel=intel_data, btc_candles_15m=b15, fear_greed=self._intel.get_fear_greed(), tz_name=cfg.timezone,
                    )
                    sig = res.get("signal")
                    if sig is not None:
                        s_cnt = 1
                        _insert_notification(
                            conn, account_id="A", audience="ALL", ntype="signal_created",
                            title=f"Signal Created: {sym} {sig['side']} ({sig['tier']})",
                            body=f"Score {sig['score']}/100 · Entry {market_price:.6g} · SL {sig['stop_loss']:.6g}",
                            sentiment="INFO",
                        )
                        res_a, res_b = res.get("A"), res.get("B")
                        if isinstance(res_a, dict) and res_a.get("opened"):
                            oa = 1
                            _insert_notification(
                                conn, account_id="A", audience="ALL", ntype="trade_opened",
                                title=f"[A] Trade Opened: {sym} {sig['side']}",
                                body=f"Score {sig['score']} ({sig['tier']}) | Entry {market_price:.6g} | SL {sig['stop_loss']:.6g}",
                                sentiment="INFO",
                            )
                        elif isinstance(res_a, dict) and res_a.get("reason"):
                            _insert_notification(
                                conn, account_id="A", audience="OWNER", ntype="signal_dismissed",
                                title=f"[A] Signal Dismissed: {sym}",
                                body=f"Veto reason: {res_a.get('reason')}",
                                sentiment="INFO",
                            )
                        if isinstance(res_b, dict) and res_b.get("opened"):
                            ob = 1
                            _insert_notification(
                                conn, account_id="B", audience="ALL", ntype="trade_opened",
                                title=f"[B] STRONG Trade Opened: {sym} {sig['side']}",
                                body=f"Score {sig['score']} | Entry {market_price:.6g} | SL {sig['stop_loss']:.6g}",
                                sentiment="INFO",
                            )
                        dispatch_pending_notifications(conn)
                    for ts in testing_strats:
                        s_sig = evaluate_symbol(sym, c15, c1h, c4h, strategies=[ts], btc_gate=btc_gate)
                        if s_sig is not None and open_shadow_trade(conn, ts["id"], s_sig, market_price=market_price).get("opened"):
                            os_ += 1
                    return s_cnt, oa, ob, os_

            sc, oa, ob, os_ = await asyncio.to_thread(_apply_for_symbol)
            signals_found += sc; opened_a += oa; opened_b += ob; opened_shadow += os_
            if inter_delay > 0:
                await asyncio.sleep(inter_delay)

        self._last_scan_at = utc_now_iso()
        gc.collect()
        return {"scanned": len(batch), "signals": signals_found, "opened_a": opened_a, "opened_b": opened_b, "opened_shadow": opened_shadow}

    async def run_hourly_cycle(self) -> dict[str, Any]:
        """Run Shadow auto-promotion check + Meta-Supervisor / Auditor / Issues sweep."""
        cfg = self._cfg()
        ws_ok = bool(self._market.get_status().get("ws_connected", False))

        _need_ai: dict[str, int] = {}

        def _work() -> dict[str, Any]:
            with transaction(cfg.db_file) as conn:
                promo = evaluate_shadow_promotions(conn)
                ov = run_hourly_oversight(conn, ws_connected=ws_ok)
                _need_ai["aud"] = int(ov.get("trades_audited", 0))
                _need_ai["tkt"] = len(ov.get("new_tickets") or [])
                if promo["promoted"] or promo["archived"]:
                    _insert_notification(
                        conn,
                        account_id=None,
                        audience="OWNER",
                        ntype="shadow_update",
                        title="Shadow Arena Update",
                        body=f"Promoted: {len(promo['promoted'])} | Archived: {len(promo['archived'])}",
                        sentiment="INFO",
                    )
                if ov["new_tickets"]:
                    _insert_notification(
                        conn,
                        account_id=None,
                        audience="OWNER",
                        ntype="issue_alert",
                        title="Issues Researcher Alert",
                        body=f"Opened {len(ov['new_tickets'])} ticket(s) awaiting Boss review.",
                        sentiment="LOSS",
                    )
                return {"promotions": promo, "oversight": ov}

        res = await asyncio.to_thread(_work)
        if cfg.enable_live_feeds and (_need_ai.get('aud', 0) > 0 or _need_ai.get('tkt', 0) > 0):
            _run_ai = True
            try:
                with get_connection(cfg.db_file, ensure_wal=False) as _tc:
                    _lr = _tc.execute("SELECT value FROM settings WHERE key = 'last_hourly_ai_at' LIMIT 1;").fetchone()
                if _lr and _lr['value']:
                    from datetime import datetime as _dt, timezone as _tz
                    _prev = _dt.fromisoformat(str(_lr['value']))
                    if (_dt.now(_tz.utc) - (_prev if _prev.tzinfo else _prev.replace(tzinfo=_tz.utc))).total_seconds() < 7200:
                        _run_ai = False
            except Exception:
                pass
            if _run_ai:
                try:
                    with transaction(cfg.db_file) as _sc:
                        _sc.execute("INSERT INTO settings (key, value, updated_at) VALUES ('last_hourly_ai_at', ?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at;", (utc_now_iso(), utc_now_iso()))
                except Exception:
                    pass
            if _run_ai and True:
                try:
                    from app.agents.researcher import run_deep_diagnostics
                    with transaction(cfg.db_file) as _c:
                        _dg = run_deep_diagnostics(_c, account_id='A', create_proposals=False)
                        await run_ai_agent_briefs(
                            _c, FreeLLMRouter(settings=cfg), diag=_dg,
                            audited_count=_need_ai.get('aud', 0), new_tickets=_need_ai.get('tkt', 0),
                        )
                except Exception as _exc:
                    logger.debug('Hourly AI brief skipped: %s', _exc)
        return res

    async def maybe_run_midnight_pk_job(self, *, now_dt: datetime | None = None) -> dict[str, Any] | None:
        """Run daily loss reset + Midnight 12:00 AM PKT report + AI Strategy Board once per PKT date."""
        cfg = self._cfg()
        tz = get_tz(cfg.timezone)
        now_local = (datetime.now(timezone.utc) if now_dt is None else now_dt).astimezone(tz)
        today_pkt = now_local.date().isoformat()
        yesterday_pkt = (now_local.date() - timedelta(days=1)).isoformat()

        def _check_already_done() -> bool:
            if not cfg.db_file.is_file():
                return True
            with get_connection(cfg.db_file, ensure_wal=False) as conn:
                row = conn.execute(
                    "SELECT value FROM settings WHERE key = 'last_midnight_job_date' LIMIT 1;"
                ).fetchone()
                return row is not None and str(row["value"]) == today_pkt

        if await asyncio.to_thread(_check_already_done):
            return None

        pkr_rate = read_usd_pkr_rate_from_db(cfg.db_file, cfg.default_usd_pkr_rate)

        with transaction(cfg.db_file) as conn:
            maybe_reset_daily_counters(conn, "A", tz_name=cfg.timezone, current_day=today_pkt)
            maybe_reset_daily_counters(conn, "B", tz_name=cfg.timezone, current_day=today_pkt)
            reports = generate_midnight_reports(
                conn, report_date_str=yesterday_pkt, usd_pkr_rate=pkr_rate, tz_name=cfg.timezone
            )
            board = await run_daily_strategy_board(conn, self._llm, now_dt=now_dt)
            conn.execute(
                """
                INSERT INTO settings (key, value, updated_at)
                VALUES ('last_midnight_job_date', ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at;
                """,
                (today_pkt, utc_now_iso()),
            )
        try:
            await asyncio.to_thread(create_backup, cfg.db_file, cfg.backup_path, note="daily", keep=cfg.backup_retention_days)
        except Exception as exc:
            logger.warning("Daily auto backup failed: %s", exc)
        return {"today_pkt": today_pkt, "reports": reports, "board": board}

    async def _main_loop(self) -> None:
        # Let market_data sync coins & WS before the first scan cycle
        await asyncio.sleep(15.0)
        try:
            while True:
                now_mono = time.monotonic()
                try:
                    await self.run_fast_monitor()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("Fast monitor error: %s", exc)

                if (now_mono - self._last_scan_mono) >= SCAN_INTERVAL_SECONDS:
                    self._last_scan_mono = now_mono
                    try:
                        res = await self.run_scan_cycle()
                        logger.info("Scan cycle complete: %s", res)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.warning("Scan cycle error: %s", exc)

                if (now_mono - self._last_oversight_mono) >= OVERSIGHT_INTERVAL_SECONDS:
                    self._last_oversight_mono = now_mono
                    try:
                        await self.run_hourly_cycle()
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.warning("Hourly oversight error: %s", exc)

                try:
                    await self.maybe_run_midnight_pk_job()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("Midnight PKT job error: %s", exc)

                await asyncio.sleep(FAST_MONITOR_SECONDS)
        except asyncio.CancelledError:
            raise
