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
from app.core.push import dispatch_pending_notifications_detached
from app.engine.indicators import atr, drop_unclosed_candles
from app.engine.intel import MarketIntelService, compute_btc_gate, save_intel_snapshot
from app.engine.market_data import MarketDataService, read_usd_pkr_rate_from_db
from app.engine.reports import generate_midnight_reports, get_tz, public_exit_label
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

FAST_MONITOR_SECONDS = 3.0
MONITOR_STALE_SECONDS = 60.0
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


def _eval_active_exit_signal(
    trade_row: Any,
    candles_1h: list[dict[str, Any]],
    candles_4h: list[dict[str, Any]],
    btc_gate: dict[str, Any] | None,
    market_price: float,
    now_dt: datetime,
) -> str | None:
    """Deterministic SMART_EXIT + BTC_PROTECT_EXIT watcher (365d backtest-proven)."""
    from app.engine.indicators import ema as _ema
    sym = str(trade_row["symbol"]).upper()
    side = str(trade_row["side"]).upper()
    entry = float(trade_row["entry_price"] or 0.0)
    isl = float(trade_row["initial_stop_loss"] or trade_row["stop_loss"] or 0.0)
    sdist = abs(entry - isl)
    if entry <= 0.0 or sdist <= 0.0 or market_price <= 0.0:
        return None
    cur_r = ((market_price - entry) if side == "LONG" else (entry - market_price)) / sdist

    sn = str(trade_row["strategy_name"] or "").lower()
    from app.engine.trade_manager import trade_timeframe as _ttf
    _tf = _ttf(trade_row["strategy_name"], trade_row["timeframe"] if "timeframe" in trade_row.keys() else None)
    is_mr = ("rsi_bb" in sn) or ("mean_reversion" in sn)

    # 1) BTC Emergency Dump/Pump Protect (only banks profit if >= +0.25R); skip daily holds
    if btc_gate and sym != "BTCUSDT" and cur_r >= 0.25 and _tf != "1d":
        if side == "LONG" and bool(btc_gate.get("block_alt_long")):
            return "BTC_PROTECT_EXIT"
        if side == "SHORT" and bool(btc_gate.get("block_alt_short")):
            return "BTC_PROTECT_EXIT"

    # 2) Closed-candle EMA20 reversal / EMA20xEMA50 flip; exempt daily & mean-reversion
    if _tf == "1d" or is_mr:
        return None
    is_4h = (_tf == "4h")
    bars = drop_unclosed_candles(candles_4h if is_4h else candles_1h)
    if len(bars) < 55:
        return None
    cl = [float(b["close"]) for b in bars]
    op = [float(b["open"]) for b in bars]
    e20 = float(_ema(cl, 20)[-1])
    e50 = float(_ema(cl, 50)[-1])
    if not (math.isfinite(e20) and math.isfinite(e50)):
        return None

    rev_bar = (cl[-1] < e20 and cl[-1] < op[-1]) if side == "LONG" else (cl[-1] > e20 and cl[-1] > op[-1])
    if cur_r >= 0.40 and rev_bar:
        return "SMART_REVERSAL"

    try:
        opened = datetime.fromisoformat(str(trade_row["opened_at"]))
        opened = opened if opened.tzinfo else opened.replace(tzinfo=timezone.utc)
        min_age = timedelta(hours=12 if is_4h else 3)
        cross_against = (e20 < e50) if side == "LONG" else (e20 > e50)
        if (now_dt - opened) >= min_age and cross_against:
            return "TREND_FLIP_EXIT"
    except ValueError:
        pass
    return None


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
        self._monitor_task: asyncio.Task[None] | None = None
        self._monitor_ok_mono: float | None = None
        self._monitor_restarts = 0
        self._push_task: asyncio.Task[None] | None = None
        self._last_push_kick_mono = 0.0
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
    def monitor_age_sec(self) -> float | None:
        if self._monitor_ok_mono is None:
            return None
        return round(max(0.0, time.monotonic() - self._monitor_ok_mono), 1)

    @property
    def monitor_healthy(self) -> bool:
        mt = self._monitor_task
        if mt is None or mt.done():
            return False
        age = self.monitor_age_sec
        return age is not None and age <= MONITOR_STALE_SECONDS

    @property
    def is_running(self) -> bool:
        return (self._task is not None and not self._task.done()) and (self._monitor_task is None or self.monitor_healthy)

    def get_status(self) -> dict[str, Any]:
        return {
            "scheduler_running": self.is_running,
            "last_scan_at": self._last_scan_at,
            "monitor_age_sec": self.monitor_age_sec,
            "monitor_restarts": self._monitor_restarts,
            "intel": self._intel.get_status(),
        }

    def _spawn_monitor(self) -> None:
        self._monitor_ok_mono = time.monotonic()
        task = asyncio.create_task(self._monitor_loop(), name="trade-monitor")
        task.add_done_callback(self._on_monitor_done)
        self._monitor_task = task

    def _on_monitor_done(self, task: asyncio.Task[None]) -> None:
        if task.cancelled() or self._monitor_task is not task:
            return
        with suppress(RuntimeError):
            asyncio.get_running_loop().call_later(1.0, self._ensure_monitor_alive)

    def _ensure_main_alive(self) -> bool:
        t = self._task
        if t is None or not t.done() or t.cancelled():
            return False
        logger.error("autonomous-scheduler task died: %r - restarting", t.exception())
        self._task = asyncio.create_task(self._main_loop(), name="autonomous-scheduler")
        return True

    def _ensure_monitor_alive(self) -> bool:
        mt = self._monitor_task
        if mt is None:
            return False
        if not mt.done():
            age = self.monitor_age_sec
            if age is not None and age > MONITOR_STALE_SECONDS * 3.0:
                logger.error("trade-monitor wedged for %.0fs - restarting", age)
                mt.cancel()
                self._spawn_monitor()
                self._monitor_restarts += 1
                return True
            return False
        with suppress(asyncio.CancelledError, Exception):
            exc = mt.exception()
            if exc is not None:
                logger.error("trade-monitor task died: %r - restarting", exc)
        self._spawn_monitor()
        self._monitor_restarts += 1
        return True

    def _kick_push(self) -> None:
        t = self._push_task
        if t is not None and not t.done():
            return
        db = self._cfg().db_file
        self._last_push_kick_mono = time.monotonic()
        async def _run() -> None:
            try:
                await asyncio.to_thread(dispatch_pending_notifications_detached, db)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Push dispatch skipped: %s", exc)
        self._push_task = asyncio.create_task(_run(), name="push-dispatch")

    def start(self) -> None:
        main_alive = self._task is not None and not self._task.done()
        mon_alive = self._monitor_task is not None and not self._monitor_task.done()
        if main_alive and mon_alive:
            return
        if not main_alive:
            self._task = asyncio.create_task(self._main_loop(), name="autonomous-scheduler")
        if not mon_alive:
            self._spawn_monitor()
        logger.info("AutonomousScheduler started.")

    async def stop(self) -> None:
        task = self._task
        mon = self._monitor_task
        push = self._push_task
        self._task = None
        self._monitor_task = None
        self._push_task = None
        for t in (task, mon, push):
            if t is not None:
                t.cancel()
                with suppress(asyncio.CancelledError):
                    await t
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
        import json as _pj
        prio: list[str] = ["BTCUSDT"] if "BTCUSDT" in syms else []
        with get_connection(db_file, ensure_wal=False) as conn:
            for pr in conn.execute("SELECT params_json FROM shadow_strategies WHERE status = 'PROMOTED';").fetchall():
                try:
                    psym = str((_pj.loads(pr["params_json"]) or {}).get("symbol") or "").upper().strip()
                except Exception:
                    psym = ""
                if psym and psym in syms and psym not in prio:
                    prio.append(psym)
        start = self._scan_offset % len(syms)
        rot = syms[start : start + SCAN_BATCH_SIZE]
        if len(rot) < SCAN_BATCH_SIZE and len(syms) > SCAN_BATCH_SIZE:
            rot.extend(syms[: SCAN_BATCH_SIZE - len(rot)])
        self._scan_offset = (start + SCAN_BATCH_SIZE) % len(syms)
        batch: list[str] = []
        for s in prio + rot:
            if s not in batch:
                batch.append(s)
        for osym in self._collect_open_symbols():
            if osym not in prio:
                prio.append(osym)
        with get_connection(db_file, ensure_wal=False) as conn:
            has_univ = conn.execute(
                "SELECT 1 FROM shadow_strategies WHERE status='PROMOTED' AND (params_json NOT LIKE '%\"symbol\": \"%' OR params_json LIKE '%\"symbol\": \"\"%') LIMIT 1;"
            ).fetchone() is not None
        if has_univ:
            for s in syms:
                if s not in prio: prio.append(s)
            return prio
        extra = [s for s in rot if s not in prio][:12]
        return prio + extra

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
            if etype == "SOFT_LOCKED":
                _insert_notification(
                    conn, account_id=acct, audience="OWNER", ntype="profit_locked",
                    title=f"[{acct}] Profit Protected: {sym}",
                    body="Protective stop adjusted to safeguard open gains.",
                    sentiment="PROFIT",
                )
            elif etype == "PROFIT_LOCKED":
                _insert_notification(
                    conn,
                    account_id=acct,
                    audience="OWNER",
                    ntype="profit_locked",
                    title=f"[{acct}] Profit Locked: {sym}",
                    body="Partial profit secured; protective stop adjusted.",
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
                    body=f"PnL: {sign}{pnl:.4f} USDT | {public_exit_label(str(ev.get('exit_reason') or ''), pnl)[1] or 'Position closed.'}",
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
        if (time.monotonic() - self._last_push_kick_mono) >= 15.0:
            self._kick_push()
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

        if open_syms and self._cfg().enable_live_feeds:
            _age = self._market.get_status().get("last_tick_age_sec")
            _stale_fn = getattr(self._market, "get_stale_symbols", None)
            _stale_map = _stale_fn(open_syms, 15.0) if callable(_stale_fn) else {}
            _need_rest = list(open_syms) if (_age is None or _age > 10.0) else sorted(_stale_map.keys())
            if _need_rest:
                try:
                    _rp = await self._market.refresh_open_prices_rest(_need_rest)
                    live_prices.update(_rp)
                except Exception as _rexc:
                    logger.debug("REST price fallback skipped: %s", _rexc)
            if callable(_stale_fn):
                _still = _stale_fn(open_syms, 60.0)
                if _still:
                    _amap = getattr(self, "_stale_alert_mono", None)
                    if _amap is None:
                        _amap = {}
                        self._stale_alert_mono = _amap
                    _now_m = time.monotonic()
                    for _ss, _sa in _still.items():
                        if (_now_m - _amap.get(_ss, 0.0)) >= 600.0:
                            _amap[_ss] = _now_m
                            logger.warning("STALE SYMBOL PRICE: %s age=%ss (WS+REST unresolved)", _ss, _sa)

        if not open_syms and not record_snap:
            return {"A_events": 0, "B_events": 0, "shadow_events": 0}

        def _work() -> dict[str, Any]:
            ev_a = []
            ev_b = []
            ev_s = []
            ev_a, ev_b, ev_s = [], [], []
            try:
                with transaction(self._cfg().db_file) as conn:
                    ev_a = run_trade_management_step(
                        conn, "A", live_prices, atr_map=self._atr_map, funding_map=(self._intel.get_funding_map() if self._cfg().enable_live_feeds else None), funding_interval_map=(self._intel.get_funding_interval_map() if self._cfg().enable_live_feeds else None), mark_price_map=(self._intel.get_mark_price_map() if self._cfg().enable_live_feeds else None), record_snapshot=record_snap
                    )
            except Exception as _ea:
                logger.warning("Monitor Account A error: %s", _ea)
            try:
                with transaction(self._cfg().db_file) as conn:
                    ev_b = run_trade_management_step(
                        conn, "B", live_prices, atr_map=self._atr_map, funding_map=(self._intel.get_funding_map() if self._cfg().enable_live_feeds else None), funding_interval_map=(self._intel.get_funding_interval_map() if self._cfg().enable_live_feeds else None), mark_price_map=(self._intel.get_mark_price_map() if self._cfg().enable_live_feeds else None), record_snapshot=record_snap
                    )
            except Exception as _eb:
                logger.warning("Monitor Account B error: %s", _eb)
            try:
                with transaction(self._cfg().db_file) as conn:
                    ev_s = manage_shadow_trades(conn, live_prices)
            except Exception as _es:
                logger.warning("Monitor Shadow error: %s", _es)
            if ev_a or ev_b:
                try:
                    with transaction(self._cfg().db_file) as conn:
                        self._emit_trade_events_notifications(conn, ev_a + ev_b)
                except Exception as _en:
                    logger.warning("Monitor notify error: %s", _en)
            return {"A_events": len(ev_a), "B_events": len(ev_b), "shadow_events": len(ev_s)}

        if self._cfg().enable_live_feeds:
            await self._intel.refresh_premium_only(min_interval_sec=8.0)
        _res = await asyncio.to_thread(_work)
        if _res["A_events"] or _res["B_events"]:
            self._kick_push()
        return _res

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
                c1h = await self._market.fetch_klines(sym, "1h", limit=260)
                c4h = await self._market.fetch_klines(sym, "4h", limit=260)
                c1d = await self._market.fetch_klines(sym, "1d", limit=200)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Kline fetch skipped for %s: %s", sym, exc)
                continue
            if not c15 or not c1h or not c4h:
                continue

            for _tfk, _csrc in (("15m", c15), ("1h", c1h), ("4h", c4h), ("1d", c1d)):
                _av = _compute_atr_15m(_csrc)
                if _av is not None: self._atr_map[f"{sym}:{_tfk}"] = _av
            atr_val = self._atr_map.get(f"{sym}:15m")
            if atr_val is not None: self._atr_map[sym] = atr_val

            if cfg.enable_live_feeds and self._market.get_stale_symbols([sym], 15.0):
                continue
            _fq = self._market.get_live_quotes([sym])
            q = _fq.get(sym, {})
            market_price = float(q["last_price"]) if q.get("last_price") else float(c15[-1]["close"])

            # Lazy deep intel: fetch OI/whale/retail/taker/depth ONLY if candle setup triggers
            intel_data = None
            if cfg.enable_live_feeds:
                pre_sig = evaluate_symbol(sym, c15, c1h, c4h, strategies=promoted_strats, btc_candles_15m=b15, candles_1d=c1d)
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
                    # Active Exit Guardian: watch open trades on this coin with fresh closed candles + BTC Gate
                    _now_g = datetime.now(timezone.utc)
                    _open_rows = conn.execute(
                        "SELECT * FROM trades WHERE symbol = ? AND status IN ('OPEN', 'PARTIAL');", (sym,)
                    ).fetchall()
                    if _open_rows:
                        _ex_map: dict[str, str] = {}
                        for _tr in _open_rows:
                            _rsn = _eval_active_exit_signal(_tr, c1h, c4h, btc_gate, market_price, _now_g)
                            if _rsn:
                                _ex_map[f"{_tr['account_id']}:{_tr['id']}"] = _rsn
                        if _ex_map:
                            _all_open = [str(r[0]) for r in conn.execute("SELECT DISTINCT symbol FROM trades WHERE status IN ('OPEN', 'PARTIAL');").fetchall()]
                            _stale_px = set(self._market.get_stale_symbols(_all_open, 15.0)) if cfg.enable_live_feeds else set()
                            _px_full = {k: float(v["last_price"]) for k, v in self._market.get_live_quotes(_all_open).items() if v.get("last_price") and k not in _stale_px}
                            _px_full[sym] = market_price
                            for _ac in ("A", "B"):
                                _evg = run_trade_management_step(
                                    conn, _ac, _px_full, atr_map=self._atr_map,
                                    funding_map=(self._intel.get_funding_map() if cfg.enable_live_feeds else None), funding_interval_map=(self._intel.get_funding_interval_map() if cfg.enable_live_feeds else None),
                                    mark_price_map=(self._intel.get_mark_price_map(20.0) if cfg.enable_live_feeds else None),
                                    exit_signals=_ex_map, now_dt=_now_g,
                                )
                                if _evg:
                                    self._emit_trade_events_notifications(conn, _evg)
                    res = process_signal_pipeline(
                        conn, symbol=sym, candles_15m=c15, candles_1h=c1h, candles_4h=c4h,
                        market_price=market_price,
                        candles_1d=c1d, strategies=promoted_strats,
                        btc_gate=btc_gate, intel=intel_data, btc_candles_15m=b15, fear_greed=self._intel.get_fear_greed(), tz_name=cfg.timezone,
                    )
                    sig = res.get("signal")
                    if sig is not None and not res.get("skip_notify"):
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
                                body="Filtered out by risk controls.",
                                sentiment="INFO",
                            )
                        if isinstance(res_b, dict) and res_b.get("opened"):
                            ob = 1
                            _insert_notification(
                                conn, account_id="B", audience="ALL", ntype="trade_opened",
                                title=(f"[B] STRONG Trade Opened: {sym} {sig['side']}" if str(sig.get("tier", "")).upper() == "STRONG" else f"[B] Trade Opened: {sym} {sig['side']}"),
                                body=f"Score {sig['score']} | Entry {market_price:.6g} | SL {sig['stop_loss']:.6g}",
                                sentiment="INFO",
                            )
                    for ts in testing_strats:
                        s_sig = evaluate_symbol(sym, c15, c1h, c4h, strategies=[ts], btc_gate=btc_gate, intel=intel_data, btc_candles_15m=b15, candles_1d=c1d)
                        if s_sig is not None and open_shadow_trade(conn, ts["id"], s_sig, market_price=market_price).get("opened"):
                            os_ += 1
                return s_cnt, oa, ob, os_

            try:
                sc, oa, ob, os_ = await asyncio.to_thread(_apply_for_symbol)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Scan apply error for %s: %s", sym, exc)
                continue
            signals_found += sc; opened_a += oa; opened_b += ob; opened_shadow += os_
            if sc or oa or ob:
                self._kick_push()
            if inter_delay > 0:
                await asyncio.sleep(inter_delay)

        self._last_scan_at = utc_now_iso()
        gc.collect()
        try:
            import json as _fj
            with transaction(cfg.db_file) as _fconn:
                _fconn.execute(
                    """INSERT INTO settings (key, value, updated_at) VALUES ('scan_funnel', ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at;""",
                    (_fj.dumps({"ts": utc_now_iso(), "batch": len(batch), "promoted_cnt": len(promoted_strats), "btc_gate": btc_gate.get("reason") if isinstance(btc_gate, dict) else "none", "signals": signals_found, "opened_a": opened_a, "opened_b": opened_b, "opened_shadow": opened_shadow}), utc_now_iso()),
                )
                _fg = self._intel.get_fear_greed()
                _bg = btc_gate if isinstance(btc_gate, dict) else {}
                _br = str(_bg.get("reason") or "none")
                _breg = str(_bg.get("btc_regime") or "NEUTRAL").upper()
                _blk_l = bool(_bg.get("block_alt_long"))
                _blk_s = bool(_bg.get("block_alt_short"))
                _btc_bullish = any(k in (_br + " " + _breg).lower() for k in ("bull", "trend", "open"))
                if _blk_l or any(k in _breg for k in ("DUMP", "CRASH", "SPIKE", "CHOP")) or (_fg is not None and _fg <= 15 and not _btc_bullish):
                    _ml = "BAD"
                    _mr = f"High caution: capital protection active (BTC={_br}" + (f", F&G={_fg}/100" if _fg is not None else "") + ")"
                elif (_fg is None or _fg >= 40) and (_btc_bullish or signals_found >= 3):
                    _ml = "EXCELLENT"
                    _mr = f"Strong trend: favorable conditions (BTC={_br}" + (f", F&G={_fg}/100" if _fg is not None else "") + f", {signals_found} setups)"
                else:
                    _ml = "GOOD"
                    _mr = f"Balanced market: selective entries (BTC={_br}" + (f", F&G={_fg}/100 cautious sentiment" if (_fg is not None and _fg <= 25) else (f", F&G={_fg}/100" if _fg is not None else "")) + ")"
                _fconn.execute(
                    """INSERT INTO settings (key, value, updated_at) VALUES ('market_mood', ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at;""",
                    (_fj.dumps({"label": _ml, "reason": _mr, "btc_gate": _br, "fear_greed": _fg, "signals": signals_found, "opened_a": opened_a, "opened_b": opened_b, "updated_at": utc_now_iso()}), utc_now_iso()),
                )
        except Exception:
            pass
        return {"scanned": len(batch), "signals": signals_found, "opened_a": opened_a, "opened_b": opened_b, "opened_shadow": opened_shadow}

    async def run_hourly_cycle(self) -> dict[str, Any]:
        """Run Shadow auto-promotion check + Meta-Supervisor / Auditor / Issues sweep."""
        cfg = self._cfg()
        ws_ok = bool(self._market.get_status().get("ws_connected", False))

        _need_ai: dict[str, int] = {}

        def _work() -> dict[str, Any]:
            with transaction(cfg.db_file) as conn:
                promo = evaluate_shadow_promotions(conn, auto_promote=False)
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
                    from app.core.database import get_connection as _gc_ai
                    with _gc_ai(cfg.db_file) as _c_ai:
                        await run_ai_agent_briefs(
                            _c_ai, FreeLLMRouter(settings=cfg), diag=_dg,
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
            conn.execute(
                """
                INSERT INTO settings (key, value, updated_at)
                VALUES ('last_midnight_job_date', ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at;
                """,
                (today_pkt, utc_now_iso()),
            )
            if cfg.enable_live_feeds:
                try:
                    import json as _mj
                    _mrow = conn.execute("SELECT value FROM settings WHERE key = 'market_mood' LIMIT 1;").fetchone()
                    if _mrow and _mrow["value"]:
                        _md = _mj.loads(_mrow["value"])
                        _insert_notification(
                            conn,
                            account_id=None,
                            audience="OWNER",
                            ntype="market_mood",
                            title=f"Daily Market Mood: {_md.get('label', 'GOOD')} ({today_pkt})",
                            body=f"{_md.get('reason', '')} | Last scan: {_md.get('signals', 0)} sig (A:{_md.get('opened_a', 0)} B:{_md.get('opened_b', 0)})",
                            sentiment="PROFIT" if _md.get("label") == "EXCELLENT" else ("LOSS" if _md.get("label") == "BAD" else "INFO"),
                        )
                except Exception:
                    pass
        from app.core.database import get_connection as _gc_bd
        with _gc_bd(cfg.db_file) as _c_bd:
            board = await run_daily_strategy_board(_c_bd, self._llm, now_dt=now_dt)
        try:
            await asyncio.to_thread(create_backup, cfg.db_file, cfg.backup_path, note="daily", keep=cfg.backup_retention_days)
        except Exception as exc:
            logger.warning("Daily auto backup failed: %s", exc)
        return {"today_pkt": today_pkt, "reports": reports, "board": board}


    async def maybe_run_5day_auto_discover(self) -> dict[str, Any] | None:
        return {"checked": 0, "promoted": 0, "disabled": "anti_overfit"}
        """Every 5 days: backtest up to 6 newly eligible safe coins (4h + 1h MAKER) and auto-promote strict winners."""
        cfg = self._cfg()
        if not cfg.enable_live_feeds or not cfg.db_file.is_file():
            return None
        import json as _aj
        from datetime import datetime as _dt, timezone as _tz
        now_ts = time.time()
        with get_connection(cfg.db_file, ensure_wal=False) as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = 'last_5day_discover_ts' LIMIT 1;").fetchone()
            log_row = conn.execute("SELECT value FROM settings WHERE key = 'auto_discover_log' LIMIT 1;").fetchone()
        if row is None or not str(row["value"] or "").strip():
            # Seed timestamp to now so first scheduled auto-run triggers cleanly 5 days from deployment
            with transaction(cfg.db_file) as conn:
                conn.execute(
                    "INSERT INTO settings (key, value, updated_at) VALUES ('last_5day_discover_ts', ?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at;",
                    (str(int(now_ts)), utc_now_iso()),
                )
            return None
        try:
            last_ts = float(row["value"])
        except Exception:
            last_ts = 0.0
        if (now_ts - last_ts) < (5 * 86400):
            return None
        try:
            seen_log: dict[str, float] = _aj.loads(log_row["value"]) if (log_row and log_row["value"]) else {}
        except Exception:
            seen_log = {}

        with get_connection(cfg.db_file, ensure_wal=False) as conn:
            safe_syms = [
                str(r["symbol"]).upper()
                for r in conn.execute(
                    "SELECT symbol FROM coins WHERE is_eligible=1 AND last_price>0 "
                    "ORDER BY COALESCE(volume_24h,0) DESC;"
                ).fetchall()
            ]
            prom_syms = set()
            for pr in conn.execute("SELECT params_json FROM shadow_strategies WHERE status='PROMOTED';").fetchall():
                try:
                    ps = str((_aj.loads(pr["params_json"] or "{}")).get("symbol") or "").upper()
                    if ps:
                        prom_syms.add(ps)
                except Exception:
                    pass

        targets = [s for s in safe_syms if s not in prom_syms and (now_ts - float(seen_log.get(s, 0.0))) >= (5 * 86400)][:6]
        with transaction(cfg.db_file) as conn:
            conn.execute(
                "INSERT INTO settings (key, value, updated_at) VALUES ('last_5day_discover_ts', ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at;",
                (str(int(now_ts)), utc_now_iso()),
            )
        if not targets:
            return {"checked": 0, "promoted": 0}

        from app.engine.backtester import run_batch_backtest, WF_FAMILIES, DISCOVERY_FAMILIES
        fam_params = {n: dict(p) for n, _t, p in (WF_FAMILIES + DISCOVERY_FAMILIES)}
        for iv in ("4h", "1h"):
            await run_batch_backtest(targets, interval=iv, days=365, discover=True, promote_shadow=False, db_path=cfg.db_file)
        for s in targets:
            seen_log[s] = now_ts

        added = 0
        added_syms: set[str] = set()
        now_iso = _dt.now(_tz.utc).isoformat(timespec="seconds")
        with transaction(cfg.db_file) as conn:
            ss_cols = [r[1] for r in conn.execute("PRAGMA table_info(shadow_strategies)").fetchall()]
            trow = conn.execute("SELECT * FROM shadow_strategies WHERE status='PROMOTED' ORDER BY id DESC LIMIT 1").fetchone()
            if trow is not None:
                tmpl = dict(trow)
                ex_names = {str(r["name"]) for r in conn.execute("SELECT name FROM shadow_strategies").fetchall()}
                for iv, min_bars, min_n in (("4h", 800, 8), ("1h", 4000, 12)):
                    ph = ",".join("?" for _ in targets)
                    brows = conn.execute(
                        f"SELECT symbol, strategy_name, summary_json FROM backtest_runs "
                        f"WHERE symbol IN ({ph}) AND passed=1 AND exec_mode='MAKER' "
                        f"AND strategy_name LIKE ? AND bars_tested>=? AND oos_trades>=? "
                        f"AND oos_profit_factor>=1.35 AND oos_max_dd_pct<=15.0 "
                        f"ORDER BY oos_profit_factor DESC, oos_trades DESC;",
                        (*targets, f"%@{iv}", min_bars, min_n),
                    ).fetchall()
                    cnt_sym: dict[str, int] = {}
                    seen_pair: set[tuple[str, str]] = set()
                    for r in brows:
                        sym = str(r["symbol"]).upper()
                        base = str(r["strategy_name"]).split("@")[0].strip()
                        if (sym, base) in seen_pair or cnt_sym.get(sym, 0) >= 2:
                            continue
                        seen_pair.add((sym, base))
                        nm = f"365d WF {base}@{iv} MAKER [{sym}]"
                        if nm in ex_names:
                            continue
                        try:
                            sj = _aj.loads(r["summary_json"] or "{}")
                        except Exception:
                            sj = {}
                        raw_p = sj.get("params") if isinstance(sj.get("params"), dict) else fam_params.get(base, {})
                        params = {**dict(raw_p), "base_strategy": base, "interval": iv, "symbol": sym}
                        ins = dict(tmpl)
                        ins.pop("id", None)
                        ins["name"] = nm
                        ins["technique_name"] = nm
                        ins["params_json"] = _aj.dumps(params, sort_keys=True)
                        ins["exec_mode"] = "MAKER"
                        ins["status"] = "TESTING"  # v2-step46: never auto-promote without Owner approval
                        for tk in ("created_at", "updated_at", "promoted_at"):
                            if tk in ins: ins[tk] = now_iso
                        if "archived_at" in ins: ins["archived_at"] = None
                        for zk in ("trades_count", "closed_trades", "wins", "losses"):
                            if zk in ins: ins[zk] = 0
                        for fk in ("total_pnl", "net_pnl", "net_roi_pct", "win_rate", "profit_factor", "max_drawdown_pct"):
                            if fk in ins: ins[fk] = 0.0
                        cols = [c for c in ins.keys() if c in ss_cols]
                        conn.execute(
                            f"INSERT INTO shadow_strategies ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})",
                            [ins[c] for c in cols],
                        )
                        ex_names.add(nm)
                        cnt_sym[sym] = cnt_sym.get(sym, 0) + 1
                        added += 1
                        added_syms.add(sym)
            conn.execute(
                "INSERT INTO settings (key, value, updated_at) VALUES ('auto_discover_log', ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at;",
                (_aj.dumps(seen_log), utc_now_iso()),
            )
            _insert_notification(
                conn,
                account_id=None,
                audience="OWNER",
                ntype="shadow_update",
                title="5-Day Auto Discovery Complete",
                body=f"Tested {len(targets)} coins ({', '.join(targets)}) | Auto-promoted {added} strategies" + (f" ({', '.join(sorted(added_syms))})" if added_syms else ""),
                sentiment="PROFIT" if added > 0 else "INFO",
            )
        return {"checked": len(targets), "promoted": added, "symbols": sorted(added_syms)}

    async def _monitor_loop(self) -> None:
        """Dedicated 3s SL/TP/trail monitor independent of scans/LLM/backtests."""
        await asyncio.sleep(5.0)
        while True:
            try:
                self._ensure_main_alive()
                await self.run_fast_monitor()
                self._monitor_ok_mono = time.monotonic()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Fast monitor error: %s", exc)
            await asyncio.sleep(FAST_MONITOR_SECONDS)

    async def _main_loop(self) -> None:
        # Let market_data sync coins & WS before the first scan cycle
        await asyncio.sleep(15.0)
        try:
            while True:
                now_mono = time.monotonic()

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

                try:
                    await self.maybe_run_5day_auto_discover()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("5-day auto discover error: %s", exc)

                self._ensure_monitor_alive()
                await asyncio.sleep(FAST_MONITOR_SECONDS)
        except asyncio.CancelledError:
            raise
