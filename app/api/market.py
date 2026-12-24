"""Viewer-safe read-only market data API endpoints."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, Query, Request

from app.core.auth import AuthenticatedUser, require_auth
from app.core.config import get_settings
from app.core.database import get_connection
from app.engine.market_data import MarketDataService

router = APIRouter(tags=["market"])

_SORT_CLAUSES: dict[str, str] = {
    "volume": "COALESCE(volume_24h, -1.0) DESC, symbol ASC",
    "change": "COALESCE(change_24h_pct, -999999.0) DESC, symbol ASC",
    "symbol": "symbol ASC",
}


def _escape_like(value: str) -> str:
    """Escape SQL LIKE wildcards so user search stays literal."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _get_market_service(request: Request) -> MarketDataService | None:
    svc = getattr(request.app.state, "market_data", None)
    return svc if isinstance(svc, MarketDataService) else None


@router.get("/api/coins")
def list_coins(
    request: Request,
    search: str = Query(default="", max_length=32),
    eligible_only: bool = Query(default=False),
    sort: Literal["volume", "change", "symbol"] = Query(default="volume"),
    limit: int = Query(default=200, ge=1, le=1000),
    _user: AuthenticatedUser = Depends(require_auth),
) -> dict[str, Any]:
    """Return public-safe coin rows (no internal exchange filters or strategy secrets)."""
    settings = get_settings()
    where_clauses: list[str] = []
    params: list[Any] = []

    clean_search = search.strip().upper()
    if clean_search:
        where_clauses.append("symbol LIKE ? ESCAPE '\\'")
        params.append(f"%{_escape_like(clean_search)}%")

    if eligible_only:
        where_clauses.append("is_eligible = 1")

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    order_sql = _SORT_CLAUSES[sort]
    params.append(limit)

    rows = []
    if settings.db_file.is_file():
        with get_connection(settings.db_file, ensure_wal=False) as conn:
            rows = conn.execute(
                f"""
                SELECT symbol, status, is_eligible, block_reason,
                       last_price, change_24h_pct, volume_24h, updated_at
                FROM coins
                {where_sql}
                ORDER BY {order_sql}
                LIMIT ?
                """,
                params,
            ).fetchall()

    svc = _get_market_service(request)
    live_map = svc.get_live_quotes([str(r["symbol"]) for r in rows]) if svc is not None and rows else {}

    items: list[dict[str, Any]] = []
    for row in rows:
        sym = str(row["symbol"])
        live = live_map.get(sym)
        if live is not None:
            items.append(
                {
                    "symbol": sym,
                    "status": str(row["status"]),
                    "is_eligible": bool(live["is_eligible"]),
                    "block_reason": live["block_reason"],
                    "last_price": live["last_price"],
                    "change_24h_pct": live["change_24h_pct"],
                    "volume_24h": live["volume_24h"],
                    "updated_at": live["updated_at"],
                }
            )
        else:
            items.append(
                {
                    "symbol": sym,
                    "status": str(row["status"]),
                    "is_eligible": bool(row["is_eligible"]),
                    "block_reason": row["block_reason"],
                    "last_price": row["last_price"],
                    "change_24h_pct": row["change_24h_pct"],
                    "volume_24h": row["volume_24h"],
                    "updated_at": row["updated_at"],
                }
            )

    return {"coins": items, "count": len(items)}


@router.get("/api/market/status")
def market_status(
    request: Request,
    _user: AuthenticatedUser = Depends(require_auth),
) -> dict[str, Any]:
    """Return live market collector status and current USD->PKR conversion rate."""
    svc = _get_market_service(request)
    if svc is None:
        svc = MarketDataService(settings=get_settings())
    return svc.get_status()
