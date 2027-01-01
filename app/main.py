"""Zero Money Trading Terminal V2 — FastAPI entrypoint (Step 31)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.auth import router as auth_router
from app.api.market import router as market_router
from app.api.notifications import router as notifications_router
from app.api.public_views import router as public_views_router
from app.api.owner_views import router as owner_views_router
from app.api.pages import router as pages_router
from app.api.owner_pages import router as owner_pages_router
from app.api.admin import router as admin_router
from app.core.config import APP_VERSION, TRADING_MODE, get_settings
from app.core.database import check_db_health, init_db
from app.core.push import ensure_vapid_keypair, get_vapid_pem_path
from app.core.seed import seed_defaults
from app.engine.market_data import MarketDataService
from app.engine.scheduler import AutonomousScheduler
from app.llm.router import FreeLLMRouter

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
    """Initialize SQLite (WAL), defaults, VAPID keypair, live feeds, and 24/7 loop."""
    settings = get_settings()
    init_db(settings.db_file)
    seed_defaults(settings.db_file, settings=settings)
    ensure_vapid_keypair(get_vapid_pem_path(settings.db_file))

    market_data = MarketDataService(settings=settings)
    llm_router = FreeLLMRouter(settings=settings)
    scheduler = AutonomousScheduler(market_data=market_data, llm_router=llm_router, settings=settings)

    app_instance.state.market_data = market_data
    app_instance.state.llm_router = llm_router
    app_instance.state.scheduler = scheduler

    if settings.enable_live_feeds:
        market_data.start()
        scheduler.start()
    try:
        yield
    finally:
        await scheduler.stop()
        await market_data.stop()


app = FastAPI(
    title="Zero Money Trading Terminal V2",
    version=APP_VERSION,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.include_router(auth_router)
app.include_router(market_router)
app.include_router(notifications_router)
app.include_router(public_views_router)
app.include_router(owner_views_router)
app.include_router(pages_router)
app.include_router(owner_pages_router)
app.include_router(admin_router)


@app.get("/manifest.json", include_in_schema=False)
async def manifest_json() -> FileResponse:
    return FileResponse(STATIC_DIR / "manifest.json", media_type="application/manifest+json")


@app.get("/sw.js", include_in_schema=False)
async def service_worker_js() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "sw.js",
        media_type="application/javascript",
        headers={"Service-Worker-Allowed": "/", "Cache-Control": "no-cache"},
    )


@app.middleware("http")
async def _origin_csrf_guard(request, call_next):
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        origin = request.headers.get("origin")
        if origin:
            from urllib.parse import urlparse as _up
            o_host = (_up(origin).netloc or "").lower()
            r_host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").split(",")[0].strip().lower()
            if o_host and r_host and o_host != r_host:
                return JSONResponse(status_code=403, content={"detail": "Cross-origin request blocked."})
    return await call_next(request)

@app.get("/health", tags=["system"])
async def health(request: Request) -> JSONResponse:
    """Return service, database, market feed, and scheduler liveness metadata."""
    settings = get_settings()
    db_ok = check_db_health(settings.db_file)
    svc: MarketDataService | None = getattr(request.app.state, "market_data", None)
    sched: AutonomousScheduler | None = getattr(request.app.state, "scheduler", None)
    status_info = (
        svc.get_status()
        if isinstance(svc, MarketDataService)
        else {"ws_connected": False, "total_coins": 0}
    )
    ws_connected = bool(status_info.get("ws_connected", False))
    coins_count = int(status_info.get("total_coins", 0))
    scheduler_running = bool(sched.is_running) if isinstance(sched, AutonomousScheduler) else False

    monitor_age = sched.monitor_age_sec if isinstance(sched, AutonomousScheduler) else None
    monitor_ok = bool(sched.monitor_healthy) if isinstance(sched, AutonomousScheduler) else False
    feed_age = status_info.get("last_tick_age_sec")
    price_feed_fresh = bool(ws_connected and feed_age is not None and float(feed_age) < 30.0)
    live_ok = (not settings.enable_live_feeds) or (price_feed_fresh and monitor_ok)
    payload = {
        "status": "ok" if (db_ok and live_ok) else "degraded",
        "version": APP_VERSION,
        "mode": TRADING_MODE,
        "db": "ok" if db_ok else "error",
        "ws_connected": ws_connected,
        "coins_count": coins_count,
        "scheduler_running": scheduler_running,
        "price_feed_fresh": price_feed_fresh,
        "monitor_age_sec": monitor_age,
    }
    from app.core.config import get_settings as _gs_h
    _live_bad = bool(_gs_h().enable_live_feeds) and (not scheduler_running or (monitor_age is not None and monitor_age >= 60.0))
    return JSONResponse(status_code=200 if (db_ok and not _live_bad) else 503, content=payload)
