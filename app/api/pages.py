"""HTML page routes for the 2026 modern Zero Money Terminal UI."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from app.core.auth import AuthenticatedUser, get_optional_user
from app.core.config import get_settings

TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router = APIRouter(include_in_schema=False)


def _ctx(request: Request, user: AuthenticatedUser | None, active_nav: str, **extra) -> dict:
    cfg = get_settings()
    return {
        "request": request,
        "user": user,
        "active_nav": active_nav,
        "contact_email": cfg.contact_email,
        "portfolio_url": cfg.portfolio_url,
        **extra,
    }


def _login_redirect() -> RedirectResponse:
    return RedirectResponse(url="/login", status_code=302)


@router.get("/login", response_class=HTMLResponse)
def page_login(request: Request, user: AuthenticatedUser | None = Depends(get_optional_user)):
    if user is not None:
        return RedirectResponse(url="/", status_code=302)
    return templates.TemplateResponse(request, "login.html", _ctx(request, None, "login"))


@router.get("/", response_class=HTMLResponse)
def page_home(request: Request, user: AuthenticatedUser | None = Depends(get_optional_user)):
    if user is None:
        return _login_redirect()
    return templates.TemplateResponse(request, "home.html", _ctx(request, user, "home"))


@router.get("/trades", response_class=HTMLResponse)
def page_trades(request: Request, user: AuthenticatedUser | None = Depends(get_optional_user)):
    if user is None:
        return _login_redirect()
    return templates.TemplateResponse(request, "trades.html", _ctx(request, user, "trades"))


@router.get("/coin/{symbol}", response_class=HTMLResponse)
def page_coin(symbol: str, request: Request, user: AuthenticatedUser | None = Depends(get_optional_user)):
    if user is None:
        return _login_redirect()
    sym = symbol.upper().strip()
    if not sym or len(sym) > 30 or not sym.isalnum():
        raise HTTPException(status_code=400, detail="Invalid symbol.")
    return templates.TemplateResponse(request, "coin.html", _ctx(request, user, "home", symbol=sym))


@router.get("/signals", response_class=HTMLResponse)
def page_signals(request: Request, user: AuthenticatedUser | None = Depends(get_optional_user)):
    if user is None:
        return _login_redirect()
    return templates.TemplateResponse(request, "signals.html", _ctx(request, user, "signals"))


@router.get("/history", response_class=HTMLResponse)
def page_history(request: Request, user: AuthenticatedUser | None = Depends(get_optional_user)):
    if user is None:
        return _login_redirect()
    return templates.TemplateResponse(request, "history.html", _ctx(request, user, "history"))


@router.get("/reports", response_class=HTMLResponse)
def page_reports(request: Request, user: AuthenticatedUser | None = Depends(get_optional_user)):
    if user is None:
        return _login_redirect()
    return templates.TemplateResponse(request, "reports.html", _ctx(request, user, "reports"))


@router.get("/notifications", response_class=HTMLResponse)
def page_notifications(request: Request, user: AuthenticatedUser | None = Depends(get_optional_user)):
    if user is None:
        return _login_redirect()
    return templates.TemplateResponse(request, "notifications.html", _ctx(request, user, "notifications"))


@router.get("/upcoming", response_class=HTMLResponse)
def page_upcoming(request: Request, user: AuthenticatedUser | None = Depends(get_optional_user)):
    return templates.TemplateResponse(request, "upcoming.html", _ctx(request, user, "upcoming"))


@router.get("/about", response_class=HTMLResponse)
def page_about(request: Request, user: AuthenticatedUser | None = Depends(get_optional_user)):
    return templates.TemplateResponse(request, "about.html", _ctx(request, user, "about"))
