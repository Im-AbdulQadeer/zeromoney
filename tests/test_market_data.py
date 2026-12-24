"""Offline unit and API tests for Step 04 Binance collector and USD->PKR converter."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import app.main as main_mod
from app.core.auth import hash_password, login_limiter
from app.core.config import Settings, reset_settings_cache
from app.core.database import get_connection, init_db, transaction, utc_now_iso
from app.core.seed import seed_defaults
from app.engine.market_data import (
    KlinesCache,
    MarketDataService,
    classify_symbol,
    parse_and_validate_pkr_rate,
    parse_klines_payload,
    parse_mini_ticker_batch,
    parse_symbol_filters,
)

VIEWER_EMAIL = "market-viewer@zeromoney.test"
VIEWER_PASS = "ViewerMarket!2026"


@pytest.fixture(autouse=True)
def _reset_state() -> None:
    login_limiter.reset()
    reset_settings_cache()
    yield
    login_limiter.reset()
    reset_settings_cache()


def _sym(
    symbol: str,
    base: str,
    *,
    quote: str = "USDT",
    contract: str = "PERPETUAL",
    status: str = "TRADING",
    underlying: str = "COIN",
    onboard_days_ago: int = 180,
    now_ms: int,
) -> dict[str, object]:
    return {
        "symbol": symbol,
        "baseAsset": base,
        "quoteAsset": quote,
        "contractType": contract,
        "status": status,
        "underlyingType": underlying,
        "onboardDate": now_ms - onboard_days_ago * 86_400 * 1000,
        "filters": [
            {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
            {"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001"},
            {"filterType": "MIN_NOTIONAL", "notional": "5.0"},
        ],
    }


def test_classify_symbol_strict_and_no_substring_false_positives() -> None:
    """Exact baseAsset & metadata filtering blocks bad pairs while keeping NEUR/NEIRO/BTC/ETH/SOL."""
    now_ms = int(time.time() * 1000)

    # Allowed liquid perpetuals (including NEURUSDT / NEIROUSDT proving no 'EUR' substring bug!)
    for sym, base in (
        ("BTCUSDT", "BTC"),
        ("ETHUSDT", "ETH"),
        ("SOLUSDT", "SOL"),
        ("NEIROUSDT", "NEIRO"),
        ("NEURUSDT", "NEUR"),
    ):
        ok, reason = classify_symbol(_sym(sym, base, now_ms=now_ms), volume_24h=25_000_000.0, now_ms=now_ms)
        assert ok is True and reason is None, f"{sym} should be allowed"

    # Blocked pairs
    assert classify_symbol(_sym("XAUUSDT", "XAU", now_ms=now_ms), volume_24h=50_000_000.0, now_ms=now_ms) == (
        False,
        "commodity_metal",
    )
    assert classify_symbol(_sym("PAXGUSDT", "PAXG", now_ms=now_ms), volume_24h=50_000_000.0, now_ms=now_ms) == (
        False,
        "commodity_metal",
    )
    assert classify_symbol(_sym("USDCUSDT", "USDC", now_ms=now_ms), volume_24h=50_000_000.0, now_ms=now_ms) == (
        False,
        "stablecoin",
    )
    assert classify_symbol(_sym("FDUSDUSDT", "FDUSD", now_ms=now_ms), volume_24h=50_000_000.0, now_ms=now_ms) == (
        False,
        "stablecoin",
    )
    assert classify_symbol(
        _sym("BTCDOMUSDT", "BTCDOM", underlying="INDEX", now_ms=now_ms),
        volume_24h=50_000_000.0,
        now_ms=now_ms,
    ) == (False, "index_contract")
    assert classify_symbol(
        _sym("NEWCOINUSDT", "NEWCOIN", onboard_days_ago=10, now_ms=now_ms),
        volume_24h=50_000_000.0,
        now_ms=now_ms,
    ) == (False, "new_listing")
    assert classify_symbol(_sym("THINUSDT", "THIN", now_ms=now_ms), volume_24h=1_500_000.0, now_ms=now_ms) == (
        False,
        "low_volume",
    )
    assert classify_symbol(
        _sym("BTCUSDT_261225", "BTC", contract="CURRENT_QUARTER", now_ms=now_ms),
        volume_24h=50_000_000.0,
        now_ms=now_ms,
    ) == (False, "non_perpetual")

    filters = parse_symbol_filters(_sym("BTCUSDT", "BTC", now_ms=now_ms)["filters"])
    assert filters == {
        "tick_size": 0.01,
        "step_size": 0.001,
        "min_qty": 0.001,
        "min_notional": 5.0,
    }


def test_mini_ticker_parser_and_klines_lru_cache() -> None:
    """!miniTicker@arr computes exact change_24h_pct from o/c; klines cache evicts LRU past max_entries."""
    payload = json.dumps(
        [
            {"e": "24hrMiniTicker", "s": "BTCUSDT", "o": "100.0", "c": "105.5", "q": "90000000"},
            {"e": "24hrMiniTicker", "s": "ETHUSDT", "o": "200.0", "c": "190.0", "q": "40000000"},
            {"e": "24hrMiniTicker", "s": "ZEROUSDT", "o": "0", "c": "10.0", "q": "6000000"},
            {"e": "24hrMiniTicker", "s": "IGNOREDUSDT", "o": "1", "c": "2", "q": "1"},
        ]
    )
    parsed = parse_mini_ticker_batch(payload, known_symbols={"BTCUSDT", "ETHUSDT", "ZEROUSDT"})
    assert parsed["BTCUSDT"] == {"last_price": 105.5, "change_24h_pct": 5.5, "volume_24h": 90_000_000.0}
    assert parsed["ETHUSDT"] == {"last_price": 190.0, "change_24h_pct": -5.0, "volume_24h": 40_000_000.0}
    assert parsed["ZEROUSDT"]["change_24h_pct"] == 0.0
    assert "IGNOREDUSDT" not in parsed

    cache = KlinesCache(max_entries=2)
    sample_candles = parse_klines_payload([[1700000000000, "10", "12", "9", "11", "500", 1700000899999]])
    assert len(sample_candles) == 1
    assert sample_candles[0]["close"] == 11.0

    cache.set(("BTCUSDT", "15m", 200), sample_candles, ttl_seconds=60.0)
    cache.set(("ETHUSDT", "15m", 200), sample_candles, ttl_seconds=60.0)
    # Touch BTCUSDT so ETHUSDT becomes least-recently-used
    assert cache.get(("BTCUSDT", "15m", 200)) is not None
    cache.set(("SOLUSDT", "15m", 200), sample_candles, ttl_seconds=60.0)

    assert len(cache) == 2
    assert cache.get(("ETHUSDT", "15m", 200)) is None
    assert cache.get(("BTCUSDT", "15m", 200)) is not None
    assert cache.get(("SOLUSDT", "15m", 200)) is not None


def test_pkr_rate_validation_bounds() -> None:
    """PKR rate validator rejects absurd/malformed payloads and accepts sane values."""
    assert parse_and_validate_pkr_rate({"rates": {"PKR": 279.45}}) == 279.45
    assert parse_and_validate_pkr_rate({"rates": {"PKR": 50.0}}) is None
    assert parse_and_validate_pkr_rate({"rates": {"PKR": 5000.0}}) is None
    assert parse_and_validate_pkr_rate({"rates": {"PKR": "nan"}}) is None
    assert parse_and_validate_pkr_rate({"rates": {}}) is None
    assert parse_and_validate_pkr_rate("bad") is None


def test_sync_pkr_fallback_and_klines_offline(tmp_path: Path) -> None:
    """Service syncs coins, refreshes PKR with fallback, and caches klines strictly offline."""
    db_file = tmp_path / "market.db"
    init_db(db_file)
    settings = Settings(db_path=str(db_file), enable_live_feeds=False, default_usd_pkr_rate=278.0)
    seed_defaults(db_file, settings=settings)

    now_ms = int(time.time() * 1000)
    kline_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal kline_calls
        url = str(request.url)
        if "exchangeInfo" in url:
            return httpx.Response(
                200,
                json={
                    "symbols": [
                        _sym("BTCUSDT", "BTC", now_ms=now_ms),
                        _sym("USDCUSDT", "USDC", now_ms=now_ms),
                    ]
                },
            )
        if "ticker/24hr" in url:
            return httpx.Response(
                200,
                json=[
                    {"symbol": "BTCUSDT", "lastPrice": "95000", "priceChangePercent": "2.5", "quoteVolume": "99000000"},
                    {"symbol": "USDCUSDT", "lastPrice": "1.0", "priceChangePercent": "0.0", "quoteVolume": "50000000"},
                ],
            )
        if "klines" in url:
            kline_calls += 1
            return httpx.Response(200, json=[[1700000000000, "94000", "95500", "93800", "95000", "123", 1700000899999]])
        if "open.er-api.com" in url:
            return httpx.Response(200, json={"rates": {"PKR": 99999.0}})  # rejected!
        if "exchangerate-api.com" in url:
            return httpx.Response(200, json={"rates": {"PKR": 281.25}})
        return httpx.Response(404)

    async def _run() -> None:
        svc = MarketDataService(settings=settings, transport=httpx.MockTransport(handler))
        try:
            synced = await svc.sync_exchange_info()
            assert synced == {"total_coins": 2, "eligible_coins": 1}
            rate = await svc.refresh_pkr_rate()
            assert rate == 281.25
            c1 = await svc.fetch_klines("BTCUSDT", "15m", limit=100)
            c2 = await svc.fetch_klines("BTCUSDT", "15m", limit=100)
            assert len(c1) == 1 and c1 == c2 and kline_calls == 1
        finally:
            await svc.stop()

    asyncio.run(_run())

    with get_connection(db_file) as conn:
        rows = {r["symbol"]: dict(r) for r in conn.execute("SELECT * FROM coins;").fetchall()}
        assert rows["BTCUSDT"]["is_eligible"] == 1
        assert rows["USDCUSDT"]["is_eligible"] == 0
        assert rows["USDCUSDT"]["block_reason"] == "stablecoin"
        pkr_val = conn.execute("SELECT value FROM settings WHERE key='usd_pkr_rate';").fetchone()["value"]
        assert pkr_val == "281.25"


def test_market_api_auth_filtering_and_safe_fields(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """/api/coins and /api/market/status enforce auth, filter/sort cleanly, and hide internal fields."""
    db_file = tmp_path / "market_api.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.setenv("ENABLE_LIVE_FEEDS", "0")
    monkeypatch.setenv("OWNER_EMAIL", "")
    monkeypatch.setenv("OWNER_PASSWORD", "")
    reset_settings_cache()

    with TestClient(main_mod.app) as client:
        assert client.get("/api/coins").status_code == 401
        assert client.get("/api/market/status").status_code == 401

        now = utc_now_iso()
        with transaction(db_file) as conn:
            conn.execute(
                """
                INSERT INTO users (email, password_hash, role, is_active, created_at)
                VALUES (?, ?, 'VIEWER', 1, ?)
                """,
                (VIEWER_EMAIL, hash_password(VIEWER_PASS), now),
            )
            conn.executemany(
                """
                INSERT INTO coins (
                    symbol, status, is_eligible, block_reason,
                    tick_size, step_size, min_qty, min_notional,
                    last_price, change_24h_pct, volume_24h, updated_at
                ) VALUES (?, 'TRADING', ?, ?, 0.01, 0.001, 0.001, 5.0, ?, ?, ?, ?)
                """,
                [
                    ("BTCUSDT", 1, None, 95000.0, 2.0, 100_000_000.0, now),
                    ("SOLUSDT", 1, None, 190.0, 8.5, 40_000_000.0, now),
                    ("XAUUSDT", 0, "commodity_metal", 2700.0, 0.2, 80_000_000.0, now),
                ],
            )

        assert client.post("/api/auth/login", json={"email": VIEWER_EMAIL, "password": VIEWER_PASS}).status_code == 200

        coins_resp = client.get("/api/coins?eligible_only=true&sort=change")
        assert coins_resp.status_code == 200
        data = coins_resp.json()
        assert data["count"] == 2
        assert [c["symbol"] for c in data["coins"]] == ["SOLUSDT", "BTCUSDT"]

        allowed_keys = {
            "symbol",
            "status",
            "is_eligible",
            "block_reason",
            "last_price",
            "change_24h_pct",
            "volume_24h",
            "updated_at",
        }
        for item in data["coins"]:
            assert set(item.keys()) == allowed_keys

        # Wildcard '%' in search is escaped literally and matches nothing
        assert client.get("/api/coins?search=%25").json()["count"] == 0

        status_resp = client.get("/api/market/status")
        assert status_resp.status_code == 200
        status_json = status_resp.json()
        assert status_json["total_coins"] == 3
        assert status_json["eligible_coins"] == 2
        assert status_json["ws_connected"] is False
        assert status_json["usd_pkr_rate"] == 278.0
