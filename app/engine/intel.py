"""Free Binance USDT-M Futures microstructure intel, BTC Leader Gate & Fear/Greed."""

from __future__ import annotations

import math
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from app.core.database import utc_now_iso
from app.engine.indicators import candle_metrics, drop_unclosed_candles, ema

PREMIUM_INDEX_URL = "https://fapi.binance.com/fapi/v1/premiumIndex"
FUNDING_INFO_URL = "https://fapi.binance.com/fapi/v1/fundingInfo"
OI_HIST_URL = "https://fapi.binance.com/futures/data/openInterestHist"
TOP_LS_URL = "https://fapi.binance.com/futures/data/topLongShortPositionRatio"
GLOBAL_LS_URL = "https://fapi.binance.com/futures/data/globalLongShortAccountRatio"
TAKER_LS_URL = "https://fapi.binance.com/futures/data/takerlongshortRatio"
DEPTH_URL = "https://fapi.binance.com/fapi/v1/depth"
FEAR_GREED_URL = "https://api.alternative.me/fng/?limit=1"

GLOBAL_REFRESH_SECONDS = 300.0
FEAR_GREED_REFRESH_SECONDS = 21600.0
INTEL_RETENTION_DAYS = 180

EXTREME_FUNDING_RATE = 0.0008
MAX_SPREAD_PCT = 0.15


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        n = float(val)
    except (TypeError, ValueError):
        return None
    return n if math.isfinite(n) else None


def _last_finite(arr: Any) -> float | None:
    if len(arr) == 0:
        return None
    v = float(arr[-1])
    return v if math.isfinite(v) else None


def _pct_change(old: float | None, new: float | None) -> float | None:
    if old is None or new is None or old <= 0.0:
        return None
    return ((new - old) / old) * 100.0


def count_crossed_funding_windows(
    start_dt: datetime, end_dt: datetime, *, interval_hours: int = 8, max_periods: int = 200
) -> tuple[int, datetime | None]:
    """Count Binance UTC funding times (1h / 4h / 8h per coin) in (start_dt, end_dt]."""
    s = (start_dt if start_dt.tzinfo else start_dt.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
    e = (end_dt if end_dt.tzinfo else end_dt.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
    if e <= s:
        return 0, None
    ih = max(1, min(int(interval_hours), 24))
    cur = s.replace(hour=(s.hour // ih) * ih, minute=0, second=0, microsecond=0) + timedelta(hours=ih)
    count, last_slot = 0, None
    while cur <= e and count < max_periods:
        count += 1
        last_slot = cur
        cur += timedelta(hours=ih)
    return count, last_slot


def compute_btc_gate(
    candles_15m: list[dict[str, Any]] | None,
    candles_1h: list[dict[str, Any]] | None,
    *,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Block altcoin LONGs during BTC dumps and SHORTs during BTC pumps."""
    c15 = drop_unclosed_candles(candles_15m or [], now_ms=now_ms)
    c1h = drop_unclosed_candles(candles_1h or [], now_ms=now_ms)
    if len(c15) < 5 or len(c1h) < 52:
        return {
            "status": "unavailable", "btc_regime": "NEUTRAL",
            "ret_15m_pct": 0.0, "ret_1h_pct": 0.0, "ret_4h_pct": 0.0,
            "block_alt_long": False, "block_alt_short": False,
            "reason": "insufficient_btc_history",
        }
    r15 = _pct_change(_safe_float(c15[-1].get("open")), _safe_float(c15[-1].get("close"))) or 0.0
    r1h = _pct_change(_safe_float(c1h[-1].get("open")), _safe_float(c1h[-1].get("close"))) or 0.0
    r4h = _pct_change(_safe_float(c1h[-4].get("open")), _safe_float(c1h[-1].get("close"))) or 0.0
    cl1 = [float(c["close"]) for c in c1h]
    e20, e50 = _last_finite(ema(cl1, 20)), _last_finite(ema(cl1, 50))
    cm1 = candle_metrics(float(c1h[-1]["open"]), float(c1h[-1]["high"]), float(c1h[-1]["low"]), float(c1h[-1]["close"]))

    block_long = block_short = False
    regime, reason = "NEUTRAL", "btc_neutral"
    if r15 <= -1.2 or r1h <= -2.0:
        regime, block_long, reason = "STRONG_DUMP", True, f"btc_dump_15m_{r15:.2f}_1h_{r1h:.2f}"
    elif r15 >= 1.2 or r1h >= 2.0:
        regime, block_short, reason = "STRONG_PUMP", True, f"btc_pump_15m_{r15:.2f}_1h_{r1h:.2f}"
    elif e20 is not None and e50 is not None and e20 < e50 and r1h <= -1.0 and not bool(cm1["is_bull"]):
        regime, block_long, reason = "BEAR_PRESSURE", True, f"btc_bear_1h_{r1h:.2f}"
    elif e20 is not None and e50 is not None and e20 > e50 and r1h >= 1.0 and bool(cm1["is_bull"]):
        regime, block_short, reason = "BULL_PRESSURE", True, f"btc_bull_1h_{r1h:.2f}"
    elif e20 is not None and e50 is not None:
        regime = "BULL_PRESSURE" if e20 > e50 else ("BEAR_PRESSURE" if e20 < e50 else "NEUTRAL")
        reason = "btc_mild_bull" if e20 > e50 else "btc_mild_bear"
    return {
        "status": "ok", "btc_regime": regime,
        "ret_15m_pct": round(r15, 3), "ret_1h_pct": round(r1h, 3), "ret_4h_pct": round(r4h, 3),
        "block_alt_long": block_long, "block_alt_short": block_short, "reason": reason,
    }


def evaluate_intel_adjustment(
    side: str, intel: dict[str, Any] | None
) -> tuple[bool, str | None, int, list[str]]:
    """Return (allowed, veto_reason, score_delta[-12..+14], tags)."""
    if not intel:
        return True, None, 0, []
    s = side.upper().strip()
    if s not in ("LONG", "SHORT"):
        return False, "invalid_side", 0, []
    fr = _safe_float(intel.get("funding_rate"))
    oi = _safe_float(intel.get("oi_change_pct"))
    wh = _safe_float(intel.get("whale_ls_ratio"))
    rt = _safe_float(intel.get("retail_ls_ratio"))
    tk = _safe_float(intel.get("taker_buy_sell_ratio"))
    ob = _safe_float(intel.get("orderbook_imbalance"))
    sp = _safe_float(intel.get("spread_pct"))

    if sp is not None and sp > MAX_SPREAD_PCT:
        return False, f"intel_wide_spread_{sp:.3f}pct", 0, ["wide_spread_veto"]
    if fr is not None and s == "LONG" and fr >= EXTREME_FUNDING_RATE:
        return False, f"intel_extreme_long_funding_{fr*100:.3f}pct", 0, ["crowded_long_funding_veto"]
    if fr is not None and s == "SHORT" and fr <= -EXTREME_FUNDING_RATE:
        return False, f"intel_extreme_short_funding_{fr*100:.3f}pct", 0, ["crowded_short_funding_veto"]
    if tk is not None and ob is not None:
        if s == "LONG" and tk < 0.65 and ob < -0.35:
            return False, "intel_heavy_sell_flow_and_book_wall", 0, ["sell_flow_veto"]
        if s == "SHORT" and tk > 1.55 and ob > 0.35:
            return False, "intel_heavy_buy_flow_and_book_wall", 0, ["buy_flow_veto"]

    delta, tags = 0, []
    if oi is not None:
        if oi >= 1.5:
            delta += 4; tags.append("oi_expansion_confirm")
        elif oi <= -2.0:
            delta -= 4; tags.append("oi_contraction_weak")
    if wh is not None and rt is not None:
        if s == "LONG" and wh >= 1.25 and rt <= 0.95:
            delta += 4; tags.append("whale_long_vs_retail_short")
        elif s == "SHORT" and wh <= 0.80 and rt >= 1.35:
            delta += 4; tags.append("whale_short_vs_retail_long")
    if rt is not None:
        if s == "LONG" and rt >= 2.20:
            delta -= 5; tags.append("retail_long_crowded")
        elif s == "SHORT" and rt <= 0.50:
            delta -= 5; tags.append("retail_short_crowded")
    if tk is not None:
        if s == "LONG" and tk >= 1.15:
            delta += 3; tags.append("taker_buy_confirm")
        elif s == "LONG" and tk <= 0.85:
            delta -= 3; tags.append("taker_sell_headwind")
        elif s == "SHORT" and tk <= 0.87:
            delta += 3; tags.append("taker_sell_confirm")
        elif s == "SHORT" and tk >= 1.18:
            delta -= 3; tags.append("taker_buy_headwind")
    if ob is not None:
        if s == "LONG" and ob >= 0.20:
            delta += 2; tags.append("bid_book_support")
        elif s == "SHORT" and ob <= -0.20:
            delta += 2; tags.append("ask_book_pressure")
    if fr is not None:
        if s == "LONG" and fr <= -0.0001:
            delta += 3; tags.append("negative_funding_tailwind")
        elif s == "SHORT" and fr >= 0.0001:
            delta += 3; tags.append("positive_funding_tailwind")
    return True, None, max(-12, min(14, delta)), tags


def save_intel_snapshot(conn: sqlite3.Connection, intel: dict[str, Any]) -> None:
    sym = str(intel.get("symbol", "")).upper().strip()
    if not sym:
        return
    now_iso = str(intel.get("recorded_at") or utc_now_iso())
    conn.execute(
        """INSERT INTO market_intel_history (
            symbol, mark_price, index_price, funding_rate, open_interest,
            oi_change_pct, whale_ls_ratio, retail_ls_ratio, taker_buy_sell_ratio,
            orderbook_imbalance, spread_pct, fear_greed, recorded_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);""",
        (
            sym, _safe_float(intel.get("mark_price")), _safe_float(intel.get("index_price")),
            _safe_float(intel.get("funding_rate")), _safe_float(intel.get("open_interest")),
            _safe_float(intel.get("oi_change_pct")), _safe_float(intel.get("whale_ls_ratio")),
            _safe_float(intel.get("retail_ls_ratio")), _safe_float(intel.get("taker_buy_sell_ratio")),
            _safe_float(intel.get("orderbook_imbalance")), _safe_float(intel.get("spread_pct")),
            int(intel["fear_greed"]) if intel.get("fear_greed") is not None else None, now_iso,
        ),
    )
    conn.execute(
        """UPDATE coins SET
            funding_rate = COALESCE(?, funding_rate),
            open_interest = COALESCE(?, open_interest),
            oi_change_pct = COALESCE(?, oi_change_pct),
            whale_ls_ratio = COALESCE(?, whale_ls_ratio),
            retail_ls_ratio = COALESCE(?, retail_ls_ratio),
            taker_buy_sell_ratio = COALESCE(?, taker_buy_sell_ratio),
            orderbook_imbalance = COALESCE(?, orderbook_imbalance),
            intel_updated_at = ?
        WHERE symbol = ?;""",
        (
            _safe_float(intel.get("funding_rate")), _safe_float(intel.get("open_interest")),
            _safe_float(intel.get("oi_change_pct")), _safe_float(intel.get("whale_ls_ratio")),
            _safe_float(intel.get("retail_ls_ratio")), _safe_float(intel.get("taker_buy_sell_ratio")),
            _safe_float(intel.get("orderbook_imbalance")), now_iso, sym,
        ),
    )


def prune_old_intel_history(conn: sqlite3.Connection, *, keep_days: int = INTEL_RETENTION_DAYS) -> int:
    cutoff = (datetime.now(timezone.utc) - timedelta(days=max(7, keep_days))).isoformat(timespec="seconds")
    try:
        return max(0, int(conn.execute("DELETE FROM market_intel_history WHERE recorded_at < ?;", (cutoff,)).rowcount or 0))
    except sqlite3.OperationalError:
        return 0


class MarketIntelService:
    """Low-RAM async cache for free Binance Futures derivatives intel."""

    def __init__(self, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._transport = transport
        self._premium: dict[str, dict[str, float]] = {}
        self._funding: dict[str, float] = {}
        self._funding_intervals: dict[str, int] = {}
        self._last_global = 0.0
        self._fg: int | None = None
        self._last_fg = 0.0
        self._btc_gate: dict[str, Any] = {
            "status": "unavailable", "btc_regime": "NEUTRAL",
            "ret_15m_pct": 0.0, "ret_1h_pct": 0.0, "ret_4h_pct": 0.0,
            "block_alt_long": False, "block_alt_short": False, "reason": "not_loaded",
        }
        self._last_refresh_at: str | None = None

    def get_funding_map(self) -> dict[str, float]:
        return dict(self._funding)

    def get_funding_interval_map(self) -> dict[str, int]:
        return dict(self._funding_intervals)

    def get_mark_price_map(self, max_age_sec: float = 20.0) -> dict[str, float]:
        if self._last_global <= 0.0 or (time.monotonic() - self._last_global) > max_age_sec:
            return {}
        return {
            s: float(v['mark_price'])
            for s, v in self._premium.items()
            if isinstance(v, dict) and float(v.get('mark_price') or 0.0) > 0.0
        }

    async def refresh_premium_only(self, min_interval_sec: float = 8.0) -> bool:
        now_m = time.monotonic()
        if now_m < float(getattr(self, '_rl_until', 0.0)):
            return False
        if self._last_global > 0.0 and (now_m - self._last_global) < min_interval_sec:
            return False
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                r = await client.get(PREMIUM_INDEX_URL)
                if r.status_code in (418, 429):
                    _ra = float(r.headers.get('Retry-After') or (300 if r.status_code == 418 else 60))
                    self._rl_until = time.monotonic() + max(30.0, min(900.0, _ra))
                    return False
                if r.status_code != 200:
                    return False
                nf, np_map = {}, {}
                for it in r.json():
                    sym = str(it.get('symbol', '')).upper().strip() if isinstance(it, dict) else ''
                    if not sym.endswith('USDT'):
                        continue
                    fr, mp, ip = _safe_float(it.get('lastFundingRate')), _safe_float(it.get('markPrice')), _safe_float(it.get('indexPrice'))
                    if fr is not None:
                        nf[sym] = fr
                    np_map[sym] = {'funding_rate': fr or 0.0, 'mark_price': mp or 0.0, 'index_price': ip or 0.0}
                if np_map:
                    self._funding, self._premium, self._last_global = nf, np_map, time.monotonic()
                    return True
        except Exception:
            return False
        return False

    def get_btc_gate(self) -> dict[str, Any]:
        return dict(self._btc_gate)

    def set_btc_gate(self, gate: dict[str, Any]) -> None:
        self._btc_gate = dict(gate)

    def get_fear_greed(self) -> int | None:
        return self._fg

    def get_status(self) -> dict[str, Any]:
        return {
            "funding_symbols": len(self._funding),
            "fear_greed": self._fg,
            "btc_gate": self.get_btc_gate(),
            "last_refresh_at": self._last_refresh_at,
        }

    async def refresh_global(self, *, force: bool = False) -> dict[str, Any]:
        now_m = time.monotonic()
        need_g = force or (now_m - self._last_global) >= GLOBAL_REFRESH_SECONDS or not self._funding
        need_f = force or (now_m - self._last_fg) >= FEAR_GREED_REFRESH_SECONDS or self._fg is None
        if not need_g and not need_f:
            return self.get_status()
        async with httpx.AsyncClient(timeout=10.0, transport=self._transport) as client:
            if need_g:
                try:
                    r = await client.get(PREMIUM_INDEX_URL)
                    if r.status_code == 200 and isinstance(r.json(), list):
                        nf, np_map = {}, {}
                        for it in r.json():
                            sym = str(it.get("symbol", "")).upper().strip() if isinstance(it, dict) else ""
                            if not sym.endswith("USDT"):
                                continue
                            fr, mp, ip = _safe_float(it.get("lastFundingRate")), _safe_float(it.get("markPrice")), _safe_float(it.get("indexPrice"))
                            if fr is not None:
                                nf[sym] = fr
                            np_map[sym] = {"funding_rate": fr or 0.0, "mark_price": mp or 0.0, "index_price": ip or 0.0}
                        self._funding, self._premium, self._last_global = nf, np_map, now_m
                        self._last_refresh_at = utc_now_iso()
                        try:
                            fi_r = await client.get(FUNDING_INFO_URL)
                            if fi_r.status_code == 200 and isinstance(fi_r.json(), list):
                                nfi = {}
                                for it in fi_r.json():
                                    if not isinstance(it, dict): continue
                                    sym = str(it.get("symbol", "")).upper().strip()
                                    ih = it.get("fundingIntervalHours")
                                    if sym.endswith("USDT") and ih is not None:
                                        try:
                                            ih_i = int(ih)
                                            if 1 <= ih_i <= 24: nfi[sym] = ih_i
                                        except (TypeError, ValueError): pass
                                if nfi: self._funding_intervals = nfi
                        except (httpx.HTTPError, ValueError):
                            pass
                except (httpx.HTTPError, ValueError):
                    pass
            if need_f:
                try:
                    r = await client.get(FEAR_GREED_URL)
                    d = r.json().get("data") if r.status_code == 200 and isinstance(r.json(), dict) else None
                    if isinstance(d, list) and d:
                        v = int(d[0]["value"])
                        if 0 <= v <= 100:
                            self._fg, self._last_fg = v, now_m
                except (httpx.HTTPError, ValueError, KeyError, TypeError):
                    pass
        return self.get_status()

    async def fetch_symbol_intel(self, symbol: str) -> dict[str, Any]:
        sym = symbol.upper().strip()
        prem = self._premium.get(sym, {})
        out: dict[str, Any] = {
            "symbol": sym,
            "mark_price": prem.get("mark_price") or None,
            "index_price": prem.get("index_price") or None,
            "funding_rate": prem.get("funding_rate") if sym in self._premium else self._funding.get(sym),
            "open_interest": None, "oi_change_pct": None,
            "whale_ls_ratio": None, "retail_ls_ratio": None,
            "taker_buy_sell_ratio": None, "orderbook_imbalance": None,
            "spread_pct": None, "fear_greed": self._fg, "recorded_at": utc_now_iso(),
        }
        async with httpx.AsyncClient(timeout=8.0, transport=self._transport) as c:
            try:
                r = await c.get(OI_HIST_URL, params={"symbol": sym, "period": "1h", "limit": 6})
                rows = r.json() if r.status_code == 200 else None
                if isinstance(rows, list) and rows:
                    last_oi = _safe_float(rows[-1].get("sumOpenInterestValue"))
                    out["open_interest"] = last_oi
                    if len(rows) >= 2:
                        chg = _pct_change(_safe_float(rows[0].get("sumOpenInterestValue")), last_oi)
                        out["oi_change_pct"] = round(chg, 3) if chg is not None else None
            except (httpx.HTTPError, ValueError, TypeError):
                pass
            for url, out_k, fld in (
                (TOP_LS_URL, "whale_ls_ratio", "longShortRatio"),
                (GLOBAL_LS_URL, "retail_ls_ratio", "longShortRatio"),
                (TAKER_LS_URL, "taker_buy_sell_ratio", "buySellRatio"),
            ):
                try:
                    r = await c.get(url, params={"symbol": sym, "period": "1h", "limit": 2})
                    rows = r.json() if r.status_code == 200 else None
                    if isinstance(rows, list) and rows:
                        out[out_k] = _safe_float(rows[-1].get(fld))
                except (httpx.HTTPError, ValueError, TypeError):
                    pass
            try:
                r = await c.get(DEPTH_URL, params={"symbol": sym, "limit": 20})
                book = r.json() if r.status_code == 200 else None
                if isinstance(book, dict) and book.get("bids") and book.get("asks"):
                    bids, asks = book["bids"][:20], book["asks"][:20]
                    bb, ba = _safe_float(bids[0][0]), _safe_float(asks[0][0])
                    if bb and ba and ba >= bb and (bb + ba) > 0:
                        out["spread_pct"] = round(((ba - bb) / ((bb + ba) * 0.5)) * 100.0, 5)
                    bu = sum(float(p) * float(q) for p, q in bids)
                    au = sum(float(p) * float(q) for p, q in asks)
                    if (bu + au) > 0:
                        out["orderbook_imbalance"] = round((bu - au) / (bu + au), 4)
            except (httpx.HTTPError, ValueError, TypeError, IndexError):
                pass
        return out
