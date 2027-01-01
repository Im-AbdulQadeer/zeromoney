"""Strict allow-list Viewer-safe API endpoints with live quotes, timers & PnL."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from app.core.auth import AuthenticatedUser, require_auth
from app.core.config import get_settings
from app.core.database import get_connection, today_in_timezone, transaction, utc_now_iso
from app.engine.market_data import MarketDataService, read_usd_pkr_rate_from_db
from app.engine.reports import pkt_day_bounds_utc_iso

router = APIRouter(tags=["public-views"])

ASSUMED_DISPLAY_LEVERAGE = 5.0
DISPLAY_MAINT_MARGIN_PCT = 0.02
MAX_HOLD_HOURS = 36


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _pkr_rate(request: Request) -> float:
    cfg = get_settings()
    svc: MarketDataService | None = getattr(request.app.state, "market_data", None)
    if isinstance(svc, MarketDataService):
        return float(svc.get_status().get("usd_pkr_rate") or cfg.default_usd_pkr_rate)
    return read_usd_pkr_rate_from_db(cfg.db_file, cfg.default_usd_pkr_rate)


def _live_price_map(request: Request, symbols: list[str]) -> dict[str, float]:
    if not symbols:
        return {}
    svc: MarketDataService | None = getattr(request.app.state, "market_data", None)
    if not isinstance(svc, MarketDataService):
        return {}
    quotes = svc.get_live_quotes(symbols)
    out: dict[str, float] = {}
    for sym, q in quotes.items():
        px = q.get("last_price")
        if px is not None and float(px) > 0.0:
            out[sym] = float(px)
    return out


def _unrealized(side: str, entry: float, live_px: float, rem_qty: float) -> float:
    if rem_qty <= 0.0 or live_px <= 0.0:
        return 0.0
    return (live_px - entry) * rem_qty if side == "LONG" else (entry - live_px) * rem_qty


def _expected_close_iso(opened_at: str, strategy_name: str = "", timeframe: str | None = None, profit_locked: bool = False) -> str | None:
    try:
        dt = datetime.fromisoformat(opened_at)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        from app.engine.trade_manager import MAX_LOCKED_RUNNER_HOURS, trade_timeframe as _ttf
        _tf = _ttf((strategy_name or "").lower(), timeframe)
        hrs = 1080 if _tf == "1d" else ((48 if profit_locked else 36) if _tf == "4h" else (MAX_LOCKED_RUNNER_HOURS if profit_locked else 18))
        return (dt + timedelta(hours=hrs)).isoformat(timespec="seconds")
    except ValueError:
        return None


def _is_expired_iso(expires_at: str | None) -> bool:
    if not expires_at:
        return False
    try:
        dt = datetime.fromisoformat(expires_at)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) >= dt
    except ValueError:
        return False


def _serialize_public_trade(row: Any, pkr_rate: float, live_prices: dict[str, float], *, is_owner: bool = False) -> dict[str, Any]:
    sym = str(row["symbol"])
    side = str(row["side"])
    status = str(row["status"])
    entry = float(row["entry_price"])
    rem_qty = float(row["remaining_qty"])
    realized = float(row["realized_pnl"])

    if status in {"OPEN", "PARTIAL"}:
        live_px = live_prices.get(sym, entry)
        unreal = _unrealized(side, entry, live_px, rem_qty)
        total_pnl = realized + unreal
        notional = rem_qty * entry
        margin = notional / ASSUMED_DISPLAY_LEVERAGE
        _liq_dist = max(0.01, (1.0 / ASSUMED_DISPLAY_LEVERAGE) - DISPLAY_MAINT_MARGIN_PCT)
        liq_px = entry * (1.0 - _liq_dist) if side == "LONG" else entry * (1.0 + _liq_dist)
    else:
        live_px = float(row["exit_price"]) if row["exit_price"] is not None else entry
        unreal = 0.0
        total_pnl = realized
        notional = float(row["qty"]) * entry
        margin = notional / ASSUMED_DISPLAY_LEVERAGE
        liq_px = None

    sig_score = row["sig_score"] if "sig_score" in row.keys() else None
    return {
        "id": int(row["id"]),
        "account_id": str(row["account_id"]),
        "symbol": sym,
        "side": side,
        "status": ("OPEN" if (not is_owner and status == "PARTIAL") else status),
        "qty": float(row["qty"]),
        "remaining_qty": rem_qty,
        "entry_price": entry,
        "live_price": round(live_px, 8),
        "stop_loss": float(row["stop_loss"]),
        "tp1": float(row["tp1"]) if row["tp1"] is not None else None,
        "tp2": float(row["tp2"]) if row["tp2"] is not None else None,
        "exit_price": float(row["exit_price"]) if row["exit_price"] is not None else None,
        "margin": round(margin, 4),
        "leverage": int(ASSUMED_DISPLAY_LEVERAGE),
        "liquidation_price": round(liq_px, 8) if liq_px is not None else None,
        "realized_pnl": round(realized, 4),
        "unrealized_pnl": round(unreal, 4),
        "total_pnl": round(total_pnl, 4),
        "realized_pnl_pkr": round(total_pnl * pkr_rate, 2),
        "fees_paid": round(float(row["fees_paid"]), 4),
        "profit_locked": bool(int(row["profit_locked"])) if is_owner else False,
        "exit_reason": (row["exit_reason"] if (is_owner or not row["exit_reason"]) else __import__("app.engine.reports", fromlist=["public_exit_label"]).public_exit_label(str(row["exit_reason"]), float(total_pnl))[0]),
        "score": int(sig_score) if sig_score is not None else None,
        "expected_close_at": (_expected_close_iso(str(row["opened_at"]), str(row["strategy_name"]) if "strategy_name" in row.keys() and row["strategy_name"] else "", row["trade_timeframe"] if "trade_timeframe" in row.keys() else None, bool(int(row["profit_locked"]))) if (is_owner and status in {"OPEN", "PARTIAL"}) else None),
        "opened_at": str(row["opened_at"]),
        "closed_at": row["closed_at"],
    }


def _serialize_public_signal(row: Any, pinned_set: set[str], *, is_owner: bool = False) -> dict[str, Any]:
    sym = str(row["symbol"])
    st = str(row["status"])
    tf = str(row["timeframe"])
    side = str(row["side"])
    confirmed = st in {"EXECUTED", "CONFIRMED"}
    if confirmed:
        hint = "Confirmed setup: follow only before the entry timer runs out."
    else:
        dir_word = "upward" if side == "LONG" else "downward"
        hint = f"Needs {tf} candle close inside entry zone with {dir_word} volume."
    return {
        "id": int(row["id"]),
        "account_id": str(row["account_id"]),
        "symbol": sym,
        "side": side,
        "timeframe": tf,
        "tier": str(row["tier"]),
        "score": int(row["score"]),
        "entry_low": float(row["entry_low"]),
        "entry_high": float(row["entry_high"]),
        "stop_loss": float(row["stop_loss"]),
        "tp1": float(row["tp1"]) if row["tp1"] is not None else None,
        "tp2": float(row["tp2"]) if row["tp2"] is not None else None,
        "rr": float(row["rr"]) if row["rr"] is not None else None,
        "status": st,
        "confirmed": confirmed,
        "expired": _is_expired_iso(row["expires_at"]),
        "confirm_hint": hint,
        "expires_at": row["expires_at"],
        "created_at": str(row["created_at"]),
        "pinned": sym in pinned_set,
        "trade_status": (("OPEN" if (not is_owner and str(row["trade_status"]) == "PARTIAL") else str(row["trade_status"])) if "trade_status" in row.keys() and row["trade_status"] else None),
        "trade_open": bool("trade_status" in row.keys() and row["trade_status"] in ("OPEN", "PARTIAL")),
        "trade_closed": bool("trade_status" in row.keys() and row["trade_status"] == "CLOSED"),
    }


def _viewer_market_outlook(db_file) -> dict[str, str]:
    import json as _mj
    label_raw = "GOOD"
    try:
        with get_connection(db_file, ensure_wal=False) as _mc:
            _mr = _mc.execute("SELECT value FROM settings WHERE key = 'market_mood' LIMIT 1;").fetchone()
            if _mr and _mr["value"]:
                label_raw = str(_mj.loads(_mr["value"]).get("label") or "GOOD").upper()
    except Exception:
        pass
    if label_raw == "EXCELLENT":
        return {"label": "Excellent", "note": "Strong trend · Favorable", "tone": "up"}
    if label_raw == "BAD":
        return {"label": "Bad", "note": "High caution · Protected", "tone": "down"}
    return {"label": "Good", "note": "Balanced · Selective", "tone": "gold"}


@router.get("/api/accounts")
def get_accounts(
    request: Request,
    _user: AuthenticatedUser = Depends(require_auth),
) -> dict[str, Any]:
    """Return isolated summaries for Account A & B including live floating PnL & PKR."""
    cfg = get_settings()
    rate = _pkr_rate(request)
    today_pkt = today_in_timezone(cfg.timezone)
    day_start_iso, day_end_iso = pkt_day_bounds_utc_iso(today_pkt, tz_name=cfg.timezone)
    items: list[dict[str, Any]] = []

    if cfg.db_file.is_file():
        with get_connection(cfg.db_file, ensure_wal=False) as conn:
            acc_rows = conn.execute("SELECT * FROM accounts ORDER BY id ASC;").fetchall()
            open_all = conn.execute(
                "SELECT account_id, symbol, side, entry_price, remaining_qty, realized_pnl FROM trades WHERE status IN ('OPEN', 'PARTIAL');"
            ).fetchall()
            live_map = _live_price_map(request, list({str(r["symbol"]) for r in open_all}))

            for acc in acc_rows:
                acct_id = str(acc["id"])
                my_open = [r for r in open_all if str(r["account_id"]) == acct_id]
                unrealized = 0.0
                invested_margin = 0.0
                open_realized_fees = 0.0
                for r in my_open:
                    sym = str(r["symbol"])
                    entry = float(r["entry_price"])
                    rem = float(r["remaining_qty"])
                    px = live_map.get(sym, entry)
                    unrealized += _unrealized(str(r["side"]), entry, px, rem)
                    invested_margin += (rem * entry) / ASSUMED_DISPLAY_LEVERAGE
                    open_realized_fees += float(r["realized_pnl"])

                closed_rows = conn.execute(
                    "SELECT realized_pnl, closed_at FROM trades WHERE account_id = ? AND status = 'CLOSED';",
                    (acct_id,),
                ).fetchall()
                pnls = [float(r["realized_pnl"]) for r in closed_rows]
                closed_cnt = len(pnls)
                wins = sum(1 for p in pnls if p > 0.0)
                losses = sum(1 for p in pnls if p < 0.0)
                today_closed = sum(
                    float(r["realized_pnl"])
                    for r in closed_rows
                    if r["closed_at"] and day_start_iso <= str(r["closed_at"]) < day_end_iso
                )

                cash = float(acc["cash"])
                start_bal = float(acc["start_balance"])
                equity = cash + unrealized
                overall_realized = cash - start_bal
                today_pnl = today_closed + unrealized + open_realized_fees
                available = max(0.0, cash - invested_margin)
                daily_limit = float(acc["daily_loss_limit"])
                daily_used = float(acc["daily_loss_used"])

                items.append(
                    {
                        "id": acct_id,
                        "name": str(acc["name"]),
                        "start_balance": start_bal,
                        "cash": round(cash, 4),
                        "available": round(available, 4),
                        "invested": round(invested_margin, 4),
                        "equity": round(equity, 4),
                        "equity_pkr": round(equity * rate, 2),
                        "total_roi_pct": round(((equity - start_bal) / start_bal) * 100.0, 2) if start_bal > 0 else 0.0,
                        "realized_pnl": round(overall_realized, 4),
                        "unrealized_pnl": round(unrealized, 4),
                        "net_realized_pnl": round(overall_realized, 4),
                        "net_realized_pnl_pkr": round(overall_realized * rate, 2),
                        "today_pnl": round(today_pnl, 4),
                        "today_pnl_pkr": round(today_pnl * rate, 2),
                        "daily_loss_limit": daily_limit,
                        "daily_loss_used": round(daily_used, 4),
                        "daily_loss_remaining": round(max(0.0, daily_limit - daily_used), 4),
                        "max_open_trades": int(acc["max_open_trades"]),
                        "open_trades_count": len(my_open),
                        "closed_trades_count": closed_cnt,
                        "market_outlook": _viewer_market_outlook(get_settings().db_file),
                        "wins": wins,
                        "losses": losses,
                        "win_rate": round((wins / closed_cnt) if closed_cnt > 0 else 0.0, 4),
                        "paused_until": acc["paused_until"],
                    }
                )
    return {"accounts": items, "usd_pkr_rate": rate}


@router.get("/api/accounts/{account_id}/equity")
def get_account_equity_curve(
    account_id: Literal["A", "B"],
    limit: int = Query(default=120, ge=1, le=500),
    _user: AuthenticatedUser = Depends(require_auth),
) -> dict[str, Any]:
    cfg = get_settings()
    points: list[dict[str, Any]] = []
    if cfg.db_file.is_file():
        with get_connection(cfg.db_file, ensure_wal=False) as conn:
            rows = conn.execute(
                "SELECT recorded_at, equity, cash, unrealized_pnl FROM equity_snapshots WHERE account_id = ? ORDER BY id DESC LIMIT ?;",
                (account_id, limit),
            ).fetchall()
            points = [dict(r) for r in reversed(rows)]
    return {"account_id": account_id, "points": points}


@router.get("/api/trades")
def list_public_trades(
    request: Request,
    account_id: Literal["A", "B"] | None = Query(default=None),
    status: Literal["OPEN", "PARTIAL", "CLOSED", "ACTIVE"] | None = Query(default=None),
    search: str = Query(default="", max_length=32),
    limit: int = Query(default=100, ge=1, le=500),
    user: AuthenticatedUser = Depends(require_auth),
) -> dict[str, Any]:
    cfg = get_settings()
    rate = _pkr_rate(request)
    where: list[str] = []
    params: list[Any] = []

    if account_id is not None:
        where.append("t.account_id = ?")
        params.append(account_id)
    if status == "ACTIVE":
        where.append("t.status IN ('OPEN', 'PARTIAL')")
    elif status is not None:
        where.append("t.status = ?")
        params.append(status)

    clean_search = search.strip().upper()
    if clean_search:
        where.append("t.symbol LIKE ? ESCAPE '\\'")
        params.append(f"%{_escape_like(clean_search)}%")

    where_sql = f"WHERE {' AND '.join(where)}" if where else ""
    items: list[dict[str, Any]] = []
    if cfg.db_file.is_file():
        with get_connection(cfg.db_file, ensure_wal=False) as conn:
            rows = conn.execute(
                f"""
                SELECT t.id, t.account_id, t.symbol, t.side, t.status, t.qty, t.remaining_qty,
                       t.entry_price, t.stop_loss, t.tp1, t.tp2, t.exit_price, t.realized_pnl,
                       t.fees_paid, t.profit_locked, t.exit_reason, t.opened_at, t.closed_at, t.strategy_name, t.timeframe AS trade_timeframe,
                       s.score AS sig_score
                FROM trades t
                LEFT JOIN signals s ON s.id = t.signal_id
                {where_sql}
                ORDER BY COALESCE(t.closed_at, t.opened_at) DESC, t.id DESC
                LIMIT ?;
                """,
                params + [limit],
            ).fetchall()
            open_syms = list({str(r["symbol"]) for r in rows if str(r["status"]) in {"OPEN", "PARTIAL"}})
            live_prices = _live_price_map(request, open_syms)
            is_owner = str(getattr(user, "role", "")).upper() == "OWNER"
            items = [_serialize_public_trade(r, rate, live_prices, is_owner=is_owner) for r in rows]

    return {"trades": items, "count": len(items), "usd_pkr_rate": rate}


@router.get("/api/signals")
def list_public_signals(
    account_id: Literal["A", "B"] | None = Query(default=None),
    tier: Literal["STRONG", "PRACTICE"] | None = Query(default=None),
    search: str = Query(default="", max_length=32),
    limit: int = Query(default=100, ge=1, le=500),
    user: AuthenticatedUser = Depends(require_auth),
) -> dict[str, Any]:
    cfg = get_settings()
    is_owner = str(getattr(user, "role", "")).upper() == "OWNER"
    where: list[str] = []
    params: list[Any] = []
    if not is_owner:
        where.append("UPPER(COALESCE(s.status, '')) != 'REJECTED'")
    if account_id is not None:
        where.append("s.account_id = ?")
        params.append(account_id)
    if tier is not None:
        where.append("s.tier = ?")
        params.append(tier)
    clean_search = search.strip().upper()
    if clean_search:
        where.append("s.symbol LIKE ? ESCAPE '\\'")
        params.append(f"%{_escape_like(clean_search)}%")

    where_sql = f"WHERE {' AND '.join(where)}" if where else ""
    items: list[dict[str, Any]] = []
    if cfg.db_file.is_file():
        with get_connection(cfg.db_file, ensure_wal=False) as conn:
            pins = {
                str(r["symbol"])
                for r in conn.execute("SELECT symbol FROM follow_pins WHERE user_id = ?;", (user.id,)).fetchall()
            }
            rows = conn.execute(
                f"""
                SELECT s.id, s.account_id, s.symbol, s.side, s.timeframe, s.tier, s.score,
                       s.entry_low, s.entry_high, s.stop_loss, s.tp1, s.tp2, s.rr, s.status,
                       s.expires_at, s.created_at,
                       (SELECT t.status FROM trades t WHERE t.signal_id = s.id ORDER BY t.id DESC LIMIT 1) AS trade_status
                FROM signals s
                {where_sql}
                ORDER BY s.id DESC
                LIMIT ?;
                """,
                params + [limit],
            ).fetchall()
            items = [_serialize_public_signal(r, pins, is_owner=is_owner) for r in rows]

    return {"signals": items, "count": len(items)}


@router.get("/api/coins/scores")
def list_coin_scores(user: AuthenticatedUser = Depends(require_auth)) -> dict[str, Any]:
    cfg = get_settings()
    scores: dict[str, int] = {}
    pins: list[str] = []
    if cfg.db_file.is_file():
        with get_connection(cfg.db_file, ensure_wal=False) as conn:
            srows = conn.execute(
                """
                SELECT s.symbol, s.score FROM signals s
                INNER JOIN (SELECT symbol, MAX(id) AS max_id FROM signals WHERE status != 'REJECTED' GROUP BY symbol) m
                ON s.id = m.max_id;
                """
            ).fetchall()
            scores = {str(r["symbol"]): int(r["score"]) for r in srows}
            pins = [
                str(r["symbol"])
                for r in conn.execute("SELECT symbol FROM follow_pins WHERE user_id = ?;", (user.id,)).fetchall()
            ]
    return {"scores": scores, "pins": pins}


@router.get("/api/pins")
def list_pins(user: AuthenticatedUser = Depends(require_auth)) -> dict[str, Any]:
    with get_connection(get_settings().db_file, ensure_wal=False) as conn:
        rows = conn.execute("SELECT symbol FROM follow_pins WHERE user_id = ? ORDER BY symbol ASC;", (user.id,)).fetchall()
    return {"pins": [str(r["symbol"]) for r in rows]}


@router.post("/api/pins/{symbol}")
def add_pin(symbol: str, user: AuthenticatedUser = Depends(require_auth)) -> dict[str, Any]:
    sym = symbol.upper().strip()
    if not sym or len(sym) > 30 or not sym.isalnum():
        raise HTTPException(status_code=400, detail="Invalid symbol.")
    with transaction(get_settings().db_file) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO follow_pins (user_id, symbol, created_at) VALUES (?, ?, ?);",
            (user.id, sym, utc_now_iso()),
        )
    return {"symbol": sym, "pinned": True}


@router.delete("/api/pins/{symbol}")
def remove_pin(symbol: str, user: AuthenticatedUser = Depends(require_auth)) -> dict[str, Any]:
    sym = symbol.upper().strip()
    with transaction(get_settings().db_file) as conn:
        conn.execute("DELETE FROM follow_pins WHERE user_id = ? AND symbol = ?;", (user.id, sym))
    return {"symbol": sym, "pinned": False}


@router.get("/api/coin/{symbol}/quote")
def get_public_coin_quote(
    symbol: str,
    request: Request,
    _user: AuthenticatedUser = Depends(require_auth),
) -> dict[str, Any]:
    """Ultra-lightweight RAM-only quote endpoint for 1-2s live price ticks."""
    sym = symbol.upper().strip()
    if not sym or len(sym) > 30 or not sym.isalnum():
        raise HTTPException(status_code=400, detail="Invalid symbol.")
    svc: MarketDataService | None = getattr(request.app.state, "market_data", None)
    if isinstance(svc, MarketDataService):
        live = svc.get_live_quotes([sym]).get(sym)
        if live is not None:
            return {
                "symbol": sym,
                "last_price": live["last_price"],
                "change_24h_pct": live["change_24h_pct"],
                "volume_24h": live["volume_24h"],
                "updated_at": live["updated_at"],
            }
    cfg = get_settings()
    if cfg.db_file.is_file():
        with get_connection(cfg.db_file, ensure_wal=False) as conn:
            row = conn.execute(
                "SELECT last_price, change_24h_pct, volume_24h, updated_at FROM coins WHERE symbol = ? LIMIT 1;",
                (sym,),
            ).fetchone()
            if row is not None:
                return {
                    "symbol": sym,
                    "last_price": row["last_price"],
                    "change_24h_pct": row["change_24h_pct"],
                    "volume_24h": row["volume_24h"],
                    "updated_at": str(row["updated_at"]),
                }
    raise HTTPException(status_code=404, detail="Coin not found.")


@router.get("/api/coin/{symbol}")
async def get_public_coin_detail(
    symbol: str,
    request: Request,
    interval: Literal["1m", "5m", "15m", "1h", "4h", "1d"] = Query(default="1h"),
    limit: int = Query(default=500, ge=20, le=1000),
    user: AuthenticatedUser = Depends(require_auth),
) -> dict[str, Any]:
    sym = symbol.upper().strip()
    if not sym or len(sym) > 30 or not sym.isalnum():
        raise HTTPException(status_code=400, detail="Invalid symbol.")
    limit = next((x for x in (200, 500, 1000) if limit <= x), 1000)

    cfg = get_settings()
    rate = _pkr_rate(request)
    coin_info: dict[str, Any] | None = None
    latest_sig: dict[str, Any] | None = None
    open_trades: list[dict[str, Any]] = []
    closed_trades: list[dict[str, Any]] = []
    pinned = False

    if cfg.db_file.is_file():
        with get_connection(cfg.db_file, ensure_wal=False) as conn:
            crow = conn.execute(
                "SELECT symbol, status, is_eligible, block_reason, last_price, change_24h_pct, volume_24h, updated_at FROM coins WHERE symbol = ? LIMIT 1;",
                (sym,),
            ).fetchone()
            if crow is not None:
                coin_info = {
                    "symbol": str(crow["symbol"]),
                    "status": str(crow["status"]),
                    "is_eligible": bool(crow["is_eligible"]),
                    "block_reason": crow["block_reason"],
                    "last_price": crow["last_price"],
                    "change_24h_pct": crow["change_24h_pct"],
                    "volume_24h": crow["volume_24h"],
                    "updated_at": str(crow["updated_at"]),
                }
            pins = {
                str(r["symbol"])
                for r in conn.execute("SELECT symbol FROM follow_pins WHERE user_id = ?;", (user.id,)).fetchall()
            }
            pinned = sym in pins
            srow = conn.execute(
                ("SELECT id, account_id, symbol, side, timeframe, tier, score, entry_low, entry_high, stop_loss, tp1, tp2, rr, status, expires_at, created_at FROM signals WHERE symbol = ?" + ("" if (str(getattr(user, "role", "")).upper() == "OWNER") else " AND UPPER(COALESCE(status, '')) != 'REJECTED'") + " ORDER BY CASE WHEN UPPER(COALESCE(status, '')) IN ('REJECTED', 'EXPIRED', 'DISMISSED', 'CANCELLED') THEN 1 ELSE 0 END ASC, COALESCE(substr(created_at, 1, 13), '') DESC, CASE WHEN account_id = 'B' THEN 0 ELSE 1 END ASC, id DESC LIMIT 1;"),
                (sym,),
            ).fetchone()
            if srow is not None:
                latest_sig = _serialize_public_signal(srow, pins, is_owner=(str(getattr(user, "role", "")).upper() == "OWNER"))

            trows = conn.execute(
                """
                SELECT t.id, t.account_id, t.symbol, t.side, t.status, t.qty, t.remaining_qty,
                       t.entry_price, t.stop_loss, t.tp1, t.tp2, t.exit_price, t.realized_pnl,
                       t.fees_paid, t.profit_locked, t.exit_reason, t.opened_at, t.closed_at, t.strategy_name, t.timeframe AS trade_timeframe,
                       s.score AS sig_score
                FROM trades t
                LEFT JOIN signals s ON s.id = t.signal_id
                WHERE t.symbol = ? AND t.status IN ('OPEN', 'PARTIAL')
                ORDER BY t.id DESC;
                """,
                (sym,),
            ).fetchall()
            live_prices = _live_price_map(request, [sym])
            open_trades = [_serialize_public_trade(r, rate, live_prices) for r in trows]

            crows = conn.execute(
                """
                SELECT t.id, t.account_id, t.symbol, t.side, t.status, t.qty, t.remaining_qty,
                       t.entry_price, t.stop_loss, t.tp1, t.tp2, t.exit_price, t.realized_pnl,
                       t.fees_paid, t.profit_locked, t.exit_reason, t.opened_at, t.closed_at, t.strategy_name, t.timeframe AS trade_timeframe,
                       s.score AS sig_score
                FROM trades t
                LEFT JOIN signals s ON s.id = t.signal_id
                WHERE t.symbol = ? AND t.status = 'CLOSED'
                ORDER BY t.id DESC
                LIMIT 30;
                """,
                (sym,),
            ).fetchall()
            closed_trades = [_serialize_public_trade(r, rate, live_prices, is_owner=(str(getattr(user, "role", "")).upper() == "OWNER")) for r in crows]

    if coin_info is None:
        raise HTTPException(status_code=404, detail="Coin not found.")

    candles: list[dict[str, Any]] = []
    svc: MarketDataService | None = getattr(request.app.state, "market_data", None)
    if isinstance(svc, MarketDataService):
        live_map = svc.get_live_quotes([sym])
        if sym in live_map:
            coin_info.update(
                {
                    "last_price": live_map[sym]["last_price"],
                    "change_24h_pct": live_map[sym]["change_24h_pct"],
                    "volume_24h": live_map[sym]["volume_24h"],
                    "updated_at": live_map[sym]["updated_at"],
                }
            )
        if cfg.enable_live_feeds:
            try:
                candles = await svc.fetch_klines(sym, interval, limit=limit)
            except Exception:
                candles = []

    verdict = "HOLD"
    if latest_sig is not None and not latest_sig["expired"] and latest_sig["status"] in {"PENDING", "EXECUTED"}:
        verdict = "BUY" if latest_sig["side"] == "LONG" else "SELL"

    return {
        "coin": coin_info,
        "pinned": pinned,
        "interval": interval,
        "candles": candles,
        "verdict": verdict,
        "latest_score": latest_sig["score"] if latest_sig is not None else None,
        "latest_signal": latest_sig,
        "open_trades": open_trades,
        "closed_trades": closed_trades,
    }


def _mask_pub_sum(summary: dict[str, Any], *, is_owner: bool) -> dict[str, Any]:
    if is_owner or not isinstance(summary, dict):
        return summary
    from app.engine.reports import public_exit_label
    out = dict(summary)
    for key in ("best_trade", "worst_trade"):
        tr = out.get(key)
        if isinstance(tr, dict) and tr.get("exit_reason"):
            code, expl = public_exit_label(str(tr["exit_reason"]), float(tr.get("realized_pnl", 0.0)))
            out[key] = {**tr, "exit_reason": code, "reason": expl}
    return out


@router.get("/api/reports")
def list_public_reports(
    account_id: Literal["A", "B"] | None = Query(default=None),
    limit: int = Query(default=30, ge=1, le=90),
    user: AuthenticatedUser = Depends(require_auth),
) -> dict[str, Any]:
    cfg = get_settings()
    where = "WHERE account_id = ?" if account_id is not None else ""
    params: list[Any] = [account_id] if account_id is not None else []
    items: list[dict[str, Any]] = []

    if cfg.db_file.is_file():
        with get_connection(cfg.db_file, ensure_wal=False) as conn:
            rows = conn.execute(
                f"SELECT report_date, account_id, payload_json, created_at FROM reports {where} ORDER BY report_date DESC, account_id ASC LIMIT ?;",
                params + [limit],
            ).fetchall()
            for r in rows:
                try:
                    raw = json.loads(r["payload_json"])
                except ValueError:
                    continue
                items.append(
                    {
                        "report_date": str(r["report_date"]),
                        "account_id": str(r["account_id"]),
                        "summary": _mask_pub_sum(raw.get("public_summary", {}), is_owner=(str(getattr(user, "role", "")).upper() == "OWNER")),
                        "created_at": str(r["created_at"]),
                    }
                )
    return {"reports": items, "count": len(items)}


@router.get("/api/reports/daily")
def get_daily_report(
    day: str = Query(default="today"),
    account_id: Literal["A", "B"] | None = Query(default=None),
    user: AuthenticatedUser = Depends(require_auth),
) -> dict[str, Any]:
    """Live PKT day-by-day trades & stats (strictly Viewer-safe; Owner gets strategy tags)."""
    from datetime import date as _date, datetime as _dt, timedelta as _td, timezone as _tz
    from fastapi import HTTPException as _HTTP
    from app.engine.reports import build_live_day_snapshot, get_tz

    tz = get_tz("Asia/Karachi")
    today_d = _dt.now(_tz.utc).astimezone(tz).date()
    raw = str(day or "today").strip().lower()
    if raw == "today":
        target = today_d.isoformat()
    elif raw == "yesterday":
        target = (today_d - _td(days=1)).isoformat()
    else:
        try:
            target = _date.fromisoformat(raw).isoformat()
        except ValueError as exc:
            raise _HTTP(status_code=400, detail="Use day=today, yesterday, or YYYY-MM-DD.") from exc

    with get_connection(get_settings().db_file, ensure_wal=False) as conn:
        fx_row = conn.execute("SELECT value FROM settings WHERE key = 'usd_pkr_rate' LIMIT 1;").fetchone()
        try:
            rate = float(fx_row["value"]) if fx_row and fx_row["value"] else 278.0
        except (TypeError, ValueError):
            rate = 278.0
        return build_live_day_snapshot(
            conn,
            target,
            account_id=account_id,
            include_owner=(str(getattr(user, "role", "")).upper() == "OWNER"),
            usd_pkr_rate=rate,
            tz_name="Asia/Karachi",
        )
