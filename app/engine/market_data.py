"""Lightweight Binance Futures public market data collector and USD->PKR converter.

Paper trading ONLY: public endpoints only, zero API keys, zero real orders.
Engineered for 1 GB RAM (single combined !miniTicker@arr WebSocket, bounded
LRU+TTL klines cache, and 45s batched SQLite flushes).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import threading
import time
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from app.core.config import Settings, get_settings
from app.core.database import get_connection, transaction, utc_now_iso

logger = logging.getLogger(__name__)

BINANCE_EXCHANGE_INFO_URL = "https://fapi.binance.com/fapi/v1/exchangeInfo"
BINANCE_TICKER_24H_URL = "https://fapi.binance.com/fapi/v1/ticker/24hr"
BINANCE_KLINES_URL = "https://fapi.binance.com/fapi/v1/klines"
BINANCE_MINI_TICKER_WS_URL = "wss://fstream.binance.com/market/ws/!miniTicker@arr"
BINANCE_TICKER_PRICE_URL = "https://fapi.binance.com/fapi/v1/ticker/price"

PKR_RATE_URLS: tuple[str, ...] = (
    "https://open.er-api.com/v6/latest/USD",
    "https://api.exchangerate-api.com/v4/latest/USD",
)

COMMODITY_METAL_FOREX_ASSETS: frozenset[str] = frozenset(
    {
        "XAU",
        "XAG",
        "PAXG",
        "XAUT",
        "OIL",
        "WTI",
        "BRENT",
        "AUT",
        "NG",
        "EUR",
        "GBP",
        "JPY",
        "AUD",
        "CAD",
        "CHF",
        "TRY",
        "MXN",
        "BRL",
        "CNH",
        "SPX",
        "NDX",
        "QQQ",
        "SPY",
        "TSLA",
        "AAPL",
        "NVDA",
    }
)

STABLECOIN_ASSETS: frozenset[str] = frozenset(
    {
        "USDC",
        "BUSD",
        "FDUSD",
        "TUSD",
        "USDP",
        "DAI",
        "USDE",
        "PYUSD",
        "USTC",
        "FRAX",
        "LUSD",
        "SUSD",
        "USDD",
        "AEUR",
    }
)

MIN_ONBOARD_AGE_MS = 30 * 86_400 * 1000
MIN_VOLUME_24H_USDT = 20_000_000.0
MAX_SAFE_24H_CHANGE_PCT = 20.0

MEME_JUNK_ASSETS: frozenset[str] = frozenset(
    {
        "USELESS", "PEPE", "1000PEPE", "1000SHIB", "SHIB", "FLOKI", "1000FLOKI",
        "BONK", "1000BONK", "WIF", "BOME", "MEME", "FARTCOIN", "MOODENG", "PNUT",
        "ACT", "TURBO", "DOGS", "CATI", "HMSTR", "POPCAT", "MOG", "BRETT", "GOAT",
        "CHILLGUY", "TRUMP", "MELANIA", "PENGU", "VINE", "BROCCOLI", "TST",
        "1000CHEEMS", "BABYDOGE", "1000SATS", "GIGGLE",
    }
)

KLINE_CACHE_MAX_ENTRIES = 120
KLINE_TTL_SECONDS: dict[str, float] = {
    "1m": 15.0,
    "5m": 30.0,
    "15m": 60.0,
    "1h": 180.0,
    "4h": 300.0,
    "1d": 900.0,
}

PKR_MIN_RATE = 100.0
PKR_MAX_RATE = 1000.0

DB_FLUSH_INTERVAL_SECONDS = 45.0
PERIODIC_REFRESH_INTERVAL_SECONDS = 6 * 3600.0
WS_BACKOFF_INITIAL_SECONDS = 2.0
WS_BACKOFF_MAX_SECONDS = 60.0
WS_MAX_MESSAGE_BYTES = 2 * 1024 * 1024
WS_RECV_TIMEOUT_SECONDS = 30.0
HTTP_TIMEOUT_SECONDS = 15.0


def _safe_float(value: Any) -> float | None:
    """Convert value to a finite float, rejecting booleans/None/NaN/Inf."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def _safe_int(value: Any) -> int | None:
    """Convert value to an int, rejecting booleans and malformed strings."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_symbol_filters(raw_filters: list[dict[str, Any]] | None) -> dict[str, float | None]:
    """Extract tick_size, step_size, min_qty, and min_notional from Binance filters."""
    tick_size: float | None = None
    step_size: float | None = None
    min_qty: float | None = None
    min_notional: float | None = None

    for item in raw_filters or ():
        if not isinstance(item, dict):
            continue
        ftype = str(item.get("filterType", "")).upper()
        if ftype == "PRICE_FILTER":
            tick_size = _safe_float(item.get("tickSize"))
        elif ftype == "LOT_SIZE":
            step_size = _safe_float(item.get("stepSize"))
            min_qty = _safe_float(item.get("minQty"))
        elif ftype in {"MIN_NOTIONAL", "NOTIONAL"}:
            candidate = _safe_float(item.get("notional"))
            if candidate is None:
                candidate = _safe_float(item.get("minNotional"))
            if candidate is not None:
                min_notional = candidate

    return {
        "tick_size": tick_size,
        "step_size": step_size,
        "min_qty": min_qty,
        "min_notional": min_notional,
    }


def classify_symbol(
    symbol_info: dict[str, Any],
    *,
    volume_24h: float | None = None,
    now_ms: int | None = None,
) -> tuple[bool, str | None]:
    """Classify a Binance Futures symbol strictly by contract metadata and exact baseAsset.

    Returns (is_eligible, block_reason). Avoids substring bugs (e.g. 'EUR' inside 'NEUR').
    """
    quote_asset = str(symbol_info.get("quoteAsset", "")).upper().strip()
    contract_type = str(symbol_info.get("contractType", "")).upper().strip()
    status = str(symbol_info.get("status", "")).upper().strip()
    base_asset = str(symbol_info.get("baseAsset", "")).upper().strip()
    underlying_type = str(symbol_info.get("underlyingType", "")).upper().strip()

    if quote_asset != "USDT" or contract_type != "PERPETUAL":
        return False, "non_perpetual"

    if status != "TRADING":
        return False, "not_trading"

    if base_asset in COMMODITY_METAL_FOREX_ASSETS:
        return False, "commodity_metal"

    if base_asset in STABLECOIN_ASSETS:
        return False, "stablecoin"

    if base_asset in MEME_JUNK_ASSETS:
        return False, "meme_risky"

    if underlying_type != "COIN":
        return False, "index_contract"

    onboard_ms = _safe_int(symbol_info.get("onboardDate"))
    if onboard_ms is not None and onboard_ms > 0:
        ref_ms = int(time.time() * 1000) if now_ms is None else now_ms
        if (ref_ms - onboard_ms) < MIN_ONBOARD_AGE_MS:
            return False, "new_listing"

    if volume_24h is not None and volume_24h < MIN_VOLUME_24H_USDT:
        return False, "low_volume"

    return True, None


def parse_mini_ticker_batch(
    raw_message: str | bytes | list[Any],
    *,
    known_symbols: set[str] | frozenset[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Parse a Binance !miniTicker@arr payload into symbol -> ticker updates.

    Computes change_24h_pct = ((c - o) / o) * 100.0 because !miniTicker@arr sends
    {s, c, o, h, l, v, q} without a 'P' percentage field.
    """
    if isinstance(raw_message, list):
        items = raw_message
    else:
        try:
            decoded = json.loads(raw_message)
        except (TypeError, ValueError):
            return {}
        if not isinstance(decoded, list):
            return {}
        items = decoded

    updates: dict[str, dict[str, float]] = {}
    for entry in items:
        if not isinstance(entry, dict):
            continue
        if entry.get("st") not in (None, 1, "1"):
            continue
        symbol = str(entry.get("s", "")).upper().strip()
        if not symbol:
            continue
        if known_symbols is not None and symbol not in known_symbols:
            continue

        close_price = _safe_float(entry.get("c"))
        if close_price is None or close_price <= 0.0:
            continue
        open_price = _safe_float(entry.get("o"))
        quote_vol = _safe_float(entry.get("q"))

        if open_price is not None and open_price > 0.0:
            change_pct = ((close_price - open_price) / open_price) * 100.0
            if not math.isfinite(change_pct):
                change_pct = 0.0
        else:
            change_pct = 0.0

        update: dict[str, float] = {
            "last_price": close_price,
            "change_24h_pct": round(change_pct, 4),
        }
        if quote_vol is not None and quote_vol >= 0.0:
            update["volume_24h"] = quote_vol
        updates[symbol] = update

    return updates


def parse_and_validate_pkr_rate(payload: Any) -> float | None:
    """Validate USD->PKR exchange rate payload within sane bounds [100, 1000]."""
    if not isinstance(payload, dict):
        return None
    rates = payload.get("rates")
    if not isinstance(rates, dict):
        return None
    rate = _safe_float(rates.get("PKR"))
    if rate is None:
        return None
    if rate < PKR_MIN_RATE or rate > PKR_MAX_RATE:
        return None
    return round(rate, 4)


def parse_klines_payload(raw_klines: Any) -> list[dict[str, float | int]]:
    """Parse Binance /fapi/v1/klines array rows into clean candle dictionaries."""
    if not isinstance(raw_klines, list):
        return []
    candles: list[dict[str, float | int]] = []
    for row in raw_klines:
        if not isinstance(row, (list, tuple)) or len(row) < 7:
            continue
        open_time = _safe_int(row[0])
        open_p = _safe_float(row[1])
        high_p = _safe_float(row[2])
        low_p = _safe_float(row[3])
        close_p = _safe_float(row[4])
        volume = _safe_float(row[5])
        close_time = _safe_int(row[6])
        if (
            open_time is None
            or close_time is None
            or open_p is None
            or high_p is None
            or low_p is None
            or close_p is None
            or volume is None
        ):
            continue
        candles.append(
            {
                "open_time": open_time,
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "volume": volume,
                "close_time": close_time,
            }
        )
    return candles


class KlinesCache:
    """Bounded LRU + TTL cache for on-demand klines (1 GB RAM safe)."""

    def __init__(self, *, max_entries: int = KLINE_CACHE_MAX_ENTRIES) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self._max_entries = max_entries
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, str, int], tuple[float, float, list[dict[str, float | int]]]] = (
            OrderedDict()
        )

    def get(self, key: tuple[str, str, int]) -> list[dict[str, float | int]] | None:
        """Return cached candles copy when present and within TTL, else None."""
        now = time.monotonic()
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            stored_at, ttl_sec, candles = item
            if (now - stored_at) >= ttl_sec:
                self._entries.pop(key, None)
                return None
            self._entries.move_to_end(key)
            return [dict(c) for c in candles]

    def set(
        self,
        key: tuple[str, str, int],
        candles: list[dict[str, float | int]],
        *,
        ttl_seconds: float,
    ) -> None:
        """Insert or update candles and evict least-recently-used entries past cap."""
        now = time.monotonic()
        snapshot = [dict(c) for c in candles]
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = (now, ttl_seconds, snapshot)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


@dataclass(slots=True)
class _CoinState:
    symbol: str
    status: str
    static_block_reason: str | None
    is_eligible: int
    block_reason: str | None
    tick_size: float | None
    step_size: float | None
    min_qty: float | None
    min_notional: float | None
    last_price: float | None
    change_24h_pct: float | None
    volume_24h: float | None
    updated_at: str

    def recompute_eligibility(self) -> None:
        if self.static_block_reason is not None:
            self.is_eligible = 0
            self.block_reason = self.static_block_reason
        elif self.volume_24h is not None and self.volume_24h < MIN_VOLUME_24H_USDT:
            self.is_eligible = 0
            self.block_reason = "low_volume"
        elif self.change_24h_pct is not None and abs(self.change_24h_pct) > MAX_SAFE_24H_CHANGE_PCT:
            self.is_eligible = 0
            self.block_reason = "extreme_volatility"
        else:
            self.is_eligible = 1
            self.block_reason = None

    def as_db_row(self) -> tuple[Any, ...]:
        return (
            self.symbol,
            self.status,
            self.is_eligible,
            self.block_reason,
            self.tick_size,
            self.step_size,
            self.min_qty,
            self.min_notional,
            self.last_price,
            self.change_24h_pct,
            self.volume_24h,
            self.updated_at,
        )


def read_usd_pkr_rate_from_db(db_path: Path, default_rate: float) -> float:
    """Read persisted usd_pkr_rate from settings, validated within [100, 1000]."""
    if not db_path.is_file():
        return default_rate
    try:
        with get_connection(db_path, ensure_wal=False) as conn:
            row = conn.execute(
                "SELECT value FROM settings WHERE key = 'usd_pkr_rate' LIMIT 1;"
            ).fetchone()
    except Exception:
        return default_rate
    if row is None:
        return default_rate
    parsed = _safe_float(row["value"])
    if parsed is None or parsed < PKR_MIN_RATE or parsed > PKR_MAX_RATE:
        return default_rate
    return parsed


class MarketDataService:
    """Coordinates Binance symbol sync, combined miniTicker WS, klines cache, and PKR FX."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings_override = settings
        self._transport = transport
        self._http_client: httpx.AsyncClient | None = None
        self._supervisor_task: asyncio.Task[None] | None = None

        self._state_lock = threading.Lock()
        self._coins: dict[str, _CoinState] = {}
        self._dirty_symbols: set[str] = set()
        self._ws_connected = False
        self._last_tick_mono: float | None = None
        self._symbol_tick_mono: dict[str, float] = {}
        self._last_sync_at: str | None = None
        self._rest_ban_until_mono: float = 0.0
        self._empty_retry_count: int = 0
        self._usd_pkr_rate: float = self._cfg().default_usd_pkr_rate
        self.klines_cache = KlinesCache(max_entries=KLINE_CACHE_MAX_ENTRIES)

    def _cfg(self) -> Settings:
        return self._settings_override if self._settings_override is not None else get_settings()

    def _ensure_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(
                timeout=HTTP_TIMEOUT_SECONDS,
                transport=self._transport,
                headers={"User-Agent": "ZeroMoneyTerminalV2/1.0"},
            )
        return self._http_client

    def _note_rate_limit(self, exc: httpx.HTTPStatusError) -> bool:
        code = exc.response.status_code
        if code not in (418, 429):
            return False
        try:
            retry_after = float(exc.response.headers.get("Retry-After", ""))
        except (TypeError, ValueError):
            retry_after = 300.0 if code == 418 else 30.0
        retry_after = max(1.0, min(retry_after, 3600.0))
        self._rest_ban_until_mono = max(self._rest_ban_until_mono, time.monotonic() + retry_after)
        logger.warning("Binance REST %s: backing off %.0fs.", code, retry_after)
        return True

    def rest_backoff_remaining(self) -> float:
        return max(0.0, self._rest_ban_until_mono - time.monotonic())

    async def _fetch_json_with_retry(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        attempts: int = 3,
    ) -> Any:
        remaining = self.rest_backoff_remaining()
        if remaining > 0.0:
            raise RuntimeError(f"REST back-off active for {remaining:.0f}s (418/429)")
        client = self._ensure_http_client()
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                resp = await client.get(url, params=params)
                resp.raise_for_status()
                return resp.json()
            except httpx.HTTPStatusError as exc:
                last_exc = exc
                if self._note_rate_limit(exc):
                    raise
                if attempt + 1 < attempts:
                    await asyncio.sleep(float(attempt + 1))
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                if attempt + 1 < attempts:
                    await asyncio.sleep(float(attempt + 1))
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Failed to fetch JSON from {url}")

    def _load_pkr_fallback(self) -> float:
        cfg = self._cfg()
        return read_usd_pkr_rate_from_db(cfg.db_file, cfg.default_usd_pkr_rate)

    def start(self) -> None:
        """Load cached PKR fallback and start background market tasks (non-blocking)."""
        if self._supervisor_task is not None and not self._supervisor_task.done():
            return
        self._usd_pkr_rate = self._load_pkr_fallback()
        self._supervisor_task = asyncio.create_task(self._supervisor_loop(), name="market-data-supervisor")

    async def stop(self) -> None:
        """Cancel background tasks cleanly and close the shared HTTP client."""
        task = self._supervisor_task
        self._supervisor_task = None
        if task is not None:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        with self._state_lock:
            self._ws_connected = False
        if self._http_client is not None and not self._http_client.is_closed:
            await self._http_client.aclose()
        self._http_client = None

    async def _supervisor_loop(self) -> None:
        try:
            try:
                await self.sync_exchange_info()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Initial exchangeInfo sync failed: %s", exc)

            try:
                await self.refresh_pkr_rate()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Initial USD->PKR refresh failed: %s", exc)

            children = [
                asyncio.create_task(self._ws_loop(), name="binance-miniticker-ws"),
                asyncio.create_task(self._flush_loop(), name="coins-db-flush"),
                asyncio.create_task(self._periodic_refresh_loop(), name="market-periodic-refresh"),
            ]
            try:
                await asyncio.gather(*children)
            finally:
                for child in children:
                    child.cancel()
                with suppress(asyncio.CancelledError):
                    await asyncio.gather(*children, return_exceptions=True)
        except asyncio.CancelledError:
            with self._state_lock:
                self._ws_connected = False
            raise

    async def sync_exchange_info(self) -> dict[str, int]:
        """Fetch Binance exchangeInfo + 24h ticker snapshot and persist coins to SQLite."""
        info_payload = await self._fetch_json_with_retry(BINANCE_EXCHANGE_INFO_URL)
        symbols_raw = info_payload.get("symbols") if isinstance(info_payload, dict) else None
        if not isinstance(symbols_raw, list):
            raise ValueError("Invalid exchangeInfo payload: missing 'symbols' list")

        ticker_map: dict[str, dict[str, float]] = {}
        try:
            tickers_raw = await self._fetch_json_with_retry(BINANCE_TICKER_24H_URL, attempts=2)
            if isinstance(tickers_raw, list):
                for t in tickers_raw:
                    if not isinstance(t, dict):
                        continue
                    sym = str(t.get("symbol", "")).upper().strip()
                    if not sym:
                        continue
                    last_p = _safe_float(t.get("lastPrice"))
                    chg_pct = _safe_float(t.get("priceChangePercent"))
                    qvol = _safe_float(t.get("quoteVolume"))
                    entry: dict[str, float] = {}
                    if last_p is not None and last_p > 0.0:
                        entry["last_price"] = last_p
                    if chg_pct is not None:
                        entry["change_24h_pct"] = round(chg_pct, 4)
                    if qvol is not None and qvol >= 0.0:
                        entry["volume_24h"] = qvol
                    ticker_map[sym] = entry
        except Exception as exc:
            logger.warning("24h ticker snapshot failed (continuing with exchangeInfo only): %s", exc)

        now_ms = int(time.time() * 1000)
        now_iso = utc_now_iso()
        new_coins: dict[str, _CoinState] = {}

        for sym_info in symbols_raw:
            if not isinstance(sym_info, dict):
                continue
            symbol = str(sym_info.get("symbol", "")).upper().strip()
            if not symbol:
                continue
            quote_asset = str(sym_info.get("quoteAsset", "")).upper().strip()
            contract_type = str(sym_info.get("contractType", "")).upper().strip()
            if quote_asset != "USDT" or contract_type != "PERPETUAL":
                continue

            status = str(sym_info.get("status", "UNKNOWN")).upper().strip()
            filters = parse_symbol_filters(sym_info.get("filters"))
            _, static_reason = classify_symbol(sym_info, volume_24h=None, now_ms=now_ms)

            tick = ticker_map.get(symbol, {})
            coin = _CoinState(
                symbol=symbol,
                status=status,
                static_block_reason=static_reason,
                is_eligible=0,
                block_reason=static_reason,
                tick_size=filters["tick_size"],
                step_size=filters["step_size"],
                min_qty=filters["min_qty"],
                min_notional=filters["min_notional"],
                last_price=tick.get("last_price"),
                change_24h_pct=tick.get("change_24h_pct"),
                volume_24h=tick.get("volume_24h"),
                updated_at=now_iso,
            )
            coin.recompute_eligibility()
            new_coins[symbol] = coin

        with self._state_lock:
            for sym, fresh_coin in new_coins.items():
                prev = self._coins.get(sym)
                if prev is not None and fresh_coin.last_price is None and prev.last_price is not None:
                    fresh_coin.last_price = prev.last_price
                    fresh_coin.change_24h_pct = prev.change_24h_pct
                    if fresh_coin.volume_24h is None:
                        fresh_coin.volume_24h = prev.volume_24h
                    fresh_coin.recompute_eligibility()
            self._coins = new_coins
            self._dirty_symbols.update(new_coins.keys())
            self._last_sync_at = now_iso

        flushed = await asyncio.to_thread(self.flush_dirty_to_db)
        eligible = sum(1 for c in new_coins.values() if c.is_eligible == 1)
        logger.info("Synced %d USDT-M perpetuals (%d eligible, flushed %d).", len(new_coins), eligible, flushed)
        return {"total_coins": len(new_coins), "eligible_coins": eligible}

    def apply_mini_ticker_updates(self, updates: dict[str, dict[str, float]]) -> int:
        """Apply parsed !miniTicker@arr updates into in-memory state and mark dirty."""
        if not updates:
            return 0
        now_iso = utc_now_iso()
        applied = 0
        with self._state_lock:
            for symbol, vals in updates.items():
                coin = self._coins.get(symbol)
                if coin is None:
                    continue
                coin.last_price = vals["last_price"]
                coin.change_24h_pct = vals["change_24h_pct"]
                if "volume_24h" in vals:
                    coin.volume_24h = vals["volume_24h"]
                coin.updated_at = now_iso
                coin.recompute_eligibility()
                self._dirty_symbols.add(symbol)
                self._symbol_tick_mono[symbol] = time.monotonic()
                applied += 1
            if applied > 0:
                self._last_tick_mono = time.monotonic()
        return applied

    def get_live_quotes(self, symbols: list[str]) -> dict[str, dict[str, Any]]:
        """Return thread-safe live quote overlays for a batch of symbols."""
        if not symbols:
            return {}
        result: dict[str, dict[str, Any]] = {}
        with self._state_lock:
            if not self._coins:
                return {}
            for sym in symbols:
                coin = self._coins.get(sym)
                if coin is None:
                    continue
                result[sym] = {
                    "last_price": coin.last_price,
                    "change_24h_pct": coin.change_24h_pct,
                    "volume_24h": coin.volume_24h,
                    "is_eligible": bool(coin.is_eligible),
                    "block_reason": coin.block_reason,
                    "updated_at": coin.updated_at,
                }
        return result

    def flush_dirty_to_db(self) -> int:
        """Persist dirty coin rows to SQLite in one batched transaction."""
        with self._state_lock:
            if not self._dirty_symbols:
                return 0
            symbols = list(self._dirty_symbols)
            self._dirty_symbols.clear()
            rows = [self._coins[s].as_db_row() for s in symbols if s in self._coins]

        if not rows:
            return 0

        db_file = self._cfg().db_file
        try:
            with transaction(db_file) as conn:
                conn.executemany(
                    """
                    INSERT INTO coins (
                        symbol, status, is_eligible, block_reason,
                        tick_size, step_size, min_qty, min_notional,
                        last_price, change_24h_pct, volume_24h, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(symbol) DO UPDATE SET
                        status = excluded.status,
                        is_eligible = excluded.is_eligible,
                        block_reason = excluded.block_reason,
                        tick_size = excluded.tick_size,
                        step_size = excluded.step_size,
                        min_qty = excluded.min_qty,
                        min_notional = excluded.min_notional,
                        last_price = excluded.last_price,
                        change_24h_pct = excluded.change_24h_pct,
                        volume_24h = excluded.volume_24h,
                        updated_at = excluded.updated_at
                    """,
                    rows,
                )
        except Exception:
            with self._state_lock:
                self._dirty_symbols.update(symbols)
            raise
        return len(rows)

    async def _flush_loop(self) -> None:
        while True:
            await asyncio.sleep(DB_FLUSH_INTERVAL_SECONDS)
            try:
                await asyncio.to_thread(self.flush_dirty_to_db)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Batched coin DB flush failed: %s", exc)

    def _next_refresh_delay(self) -> float:
        with self._state_lock:
            empty = not self._coins
        if not empty:
            return PERIODIC_REFRESH_INTERVAL_SECONDS
        self._empty_retry_count += 1
        return min(300.0, 30.0 * (2 ** min(self._empty_retry_count - 1, 4)))

    async def _periodic_refresh_loop(self) -> None:
        while True:
            await asyncio.sleep(self._next_refresh_delay())
            try:
                await self.sync_exchange_info()
                self._empty_retry_count = 0
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Periodic exchangeInfo refresh failed: %s", exc)
            try:
                await self.refresh_pkr_rate()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Periodic USD->PKR refresh failed: %s", exc)

    async def _ws_loop(self) -> None:
        import websockets

        backoff = WS_BACKOFF_INITIAL_SECONDS
        while True:
            try:
                async with websockets.connect(
                    BINANCE_MINI_TICKER_WS_URL,
                    ping_interval=20,
                    ping_timeout=20,
                    open_timeout=15,
                    max_size=WS_MAX_MESSAGE_BYTES,
                ) as ws:
                    with self._state_lock:
                        self._ws_connected = True
                    backoff = WS_BACKOFF_INITIAL_SECONDS
                    logger.info("Connected to Binance combined !miniTicker@arr stream.")

                    while True:
                        raw_msg = await asyncio.wait_for(ws.recv(), timeout=WS_RECV_TIMEOUT_SECONDS)
                        with self._state_lock:
                            known = frozenset(self._coins.keys()) if self._coins else None
                        updates = parse_mini_ticker_batch(raw_msg, known_symbols=known)
                        if updates:
                            self.apply_mini_ticker_updates(updates)
            except asyncio.CancelledError:
                with self._state_lock:
                    self._ws_connected = False
                raise
            except Exception as exc:
                with self._state_lock:
                    self._ws_connected = False
                logger.warning("Binance WS disconnected (%s); reconnecting in %.1fs.", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, WS_BACKOFF_MAX_SECONDS)

    async def fetch_klines(self, symbol: str, interval: str, limit: int = 200) -> list[dict[str, float | int]]:
        """Fetch OHLCV klines for 15m/1h/4h using bounded LRU+TTL caching."""
        sym = symbol.upper().strip()
        if not sym or len(sym) > 30 or not sym.isalnum():
            raise ValueError(f"Invalid symbol: {symbol!r}")
        ttl = KLINE_TTL_SECONDS.get(interval)
        if ttl is None:
            raise ValueError(f"Unsupported interval {interval!r}; allowed: {sorted(KLINE_TTL_SECONDS)}")
        clamped_limit = max(1, min(int(limit), 1000))

        cache_key = (sym, interval, clamped_limit)
        cached = self.klines_cache.get(cache_key)
        if cached is not None:
            return cached

        raw_data = await self._fetch_json_with_retry(
            BINANCE_KLINES_URL,
            params={"symbol": sym, "interval": interval, "limit": clamped_limit},
            attempts=2,
        )
        candles = parse_klines_payload(raw_data)
        if candles:
            _now_ms = int(time.time() * 1000)
            _last_ct = int(candles[-1].get("close_time") or 0)
            _rem = (_last_ct - _now_ms) / 1000.0
            if _last_ct <= _now_ms:
                self.klines_cache.set(cache_key, candles, ttl_seconds=ttl)
            elif _rem > 1.0:
                self.klines_cache.set(cache_key, candles, ttl_seconds=min(float(ttl), _rem))
        return candles

    async def refresh_pkr_rate(self) -> float:
        """Fetch free USD->PKR FX rate with strict validation and safe DB/default fallback."""
        client = self._ensure_http_client()
        for url in PKR_RATE_URLS:
            try:
                resp = await client.get(url)
                resp.raise_for_status()
                rate = parse_and_validate_pkr_rate(resp.json())
                if rate is None:
                    logger.warning("Rejected invalid USD->PKR rate payload from %s", url)
                    continue
                now_iso = utc_now_iso()
                db_file = self._cfg().db_file
                await asyncio.to_thread(self._persist_pkr_rate, db_file, rate, now_iso)
                with self._state_lock:
                    self._usd_pkr_rate = rate
                logger.info("Updated USD->PKR rate to %.2f from %s", rate, url)
                return rate
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning("USD->PKR fetch failed from %s: %s", url, exc)

        fallback = await asyncio.to_thread(self._load_pkr_fallback)
        with self._state_lock:
            self._usd_pkr_rate = fallback
        return fallback

    @staticmethod
    def _persist_pkr_rate(db_file: Path, rate: float, now_iso: str) -> None:
        with transaction(db_file) as conn:
            for key, val in (
                ("usd_pkr_rate", f"{rate:.2f}"),
                ("usd_pkr_updated_at", now_iso),
            ):
                conn.execute(
                    """
                    INSERT INTO settings (key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value,
                        updated_at = excluded.updated_at
                    """,
                    (key, val, now_iso),
                )

    def get_stale_symbols(self, symbols: list[str], max_age_sec: float = 15.0) -> dict[str, float | None]:
        """Return {symbol: age_sec_or_None} for symbols missing a recent price tick."""
        if not symbols:
            return {}
        now_mono = time.monotonic()
        out: dict[str, float | None] = {}
        with self._state_lock:
            for raw in symbols:
                sym = str(raw).upper().strip()
                if not sym:
                    continue
                ts = self._symbol_tick_mono.get(sym)
                if ts is None:
                    out[sym] = None
                else:
                    age = round(max(0.0, now_mono - ts), 1)
                    if age > max_age_sec:
                        out[sym] = age
        return out

    async def refresh_open_prices_rest(self, symbols: list[str]) -> dict[str, float]:
        """Lightweight REST fallback when WS ticks are stale."""
        want = {s.upper().strip() for s in symbols if s}
        if not want or self.rest_backoff_remaining() > 0.0:
            return {}
        client = self._ensure_http_client()
        params = {"symbol": next(iter(want))} if len(want) == 1 else None
        resp = await client.get(BINANCE_TICKER_PRICE_URL, params=params)
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            self._note_rate_limit(exc)
            raise
        payload = resp.json()
        rows = [payload] if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
        out: dict[str, float] = {}
        now_iso = utc_now_iso()
        with self._state_lock:
            for item in rows:
                if not isinstance(item, dict):
                    continue
                sym = str(item.get("symbol", "")).upper().strip()
                if sym not in want:
                    continue
                px = _safe_float(item.get("price"))
                if px is not None and px > 0.0:
                    out[sym] = px
                    coin = self._coins.get(sym)
                    if coin is not None:
                        coin.last_price = px
                        coin.updated_at = now_iso
                        self._dirty_symbols.add(sym)
                        self._symbol_tick_mono[sym] = time.monotonic()
        return out

    def get_status(self) -> dict[str, Any]:
        """Return lightweight status snapshot for /health and /api/market/status."""
        cfg = self._cfg()
        with self._state_lock:
            total = len(self._coins)
            eligible = sum(1 for c in self._coins.values() if c.is_eligible == 1)
            ws_connected = self._ws_connected
            last_tick_mono = self._last_tick_mono
            last_sync_at = self._last_sync_at
            usd_pkr_rate = self._usd_pkr_rate

        if total == 0 and cfg.db_file.is_file():
            try:
                with get_connection(cfg.db_file, ensure_wal=False) as conn:
                    row = conn.execute(
                        """
                        SELECT COUNT(*) AS total,
                               COALESCE(SUM(CASE WHEN is_eligible = 1 THEN 1 ELSE 0 END), 0) AS eligible
                        FROM coins;
                        """
                    ).fetchone()
                    if row is not None:
                        total = int(row["total"])
                        eligible = int(row["eligible"])
            except Exception:
                pass
            usd_pkr_rate = read_usd_pkr_rate_from_db(cfg.db_file, cfg.default_usd_pkr_rate)

        last_tick_age: float | None = None
        if last_tick_mono is not None:
            last_tick_age = round(max(0.0, time.monotonic() - last_tick_mono), 1)

        ws_healthy = bool(ws_connected and last_tick_age is not None and last_tick_age < 30.0)
        return {
            "total_coins": total,
            "eligible_coins": eligible,
            "ws_connected": ws_healthy,
            "last_tick_age_sec": last_tick_age,
            "usd_pkr_rate": usd_pkr_rate,
            "last_sync_at": last_sync_at,
        }
