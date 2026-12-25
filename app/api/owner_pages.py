"""Owner-ONLY secret HTML page routes (returns 404 to Viewers & unauthenticated)."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.core.auth import AuthenticatedUser, get_optional_user
from app.core.config import get_settings

TEMPLATES_DIR = Path(__file__).resolve().parents[1] / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router = APIRouter(prefix="/owner", include_in_schema=False)


def _require_owner_concealed(user: AuthenticatedUser | None = Depends(get_optional_user)) -> AuthenticatedUser:
    """Return 404 for both unauthenticated visitors and Viewers to conceal secret pages."""
    if user is None or user.role != "OWNER":
        raise HTTPException(status_code=404, detail="Not found.")
    return user


def _ctx(request: Request, user: AuthenticatedUser, active_nav: str) -> dict:
    cfg = get_settings()
    return {
        "request": request,
        "user": user,
        "active_nav": active_nav,
        "contact_email": cfg.contact_email,
        "portfolio_url": cfg.portfolio_url,
    }


@router.get("/knowledge", response_class=HTMLResponse)
def page_owner_knowledge(request: Request, user: AuthenticatedUser = Depends(_require_owner_concealed)):
    return templates.TemplateResponse(request, "owner/knowledge.html", _ctx(request, user, "knowledge"))


@router.get("/research", response_class=HTMLResponse)
def page_owner_research(request: Request, user: AuthenticatedUser = Depends(_require_owner_concealed)):
    return templates.TemplateResponse(request, "owner/research.html", _ctx(request, user, "research"))


@router.get("/shadow", response_class=HTMLResponse)
def page_owner_shadow(request: Request, user: AuthenticatedUser = Depends(_require_owner_concealed)):
    return templates.TemplateResponse(request, "owner/shadow.html", _ctx(request, user, "shadow"))


@router.get("/company", response_class=HTMLResponse)
def page_owner_company(request: Request, user: AuthenticatedUser = Depends(_require_owner_concealed)):
    return templates.TemplateResponse(request, "owner/company.html", _ctx(request, user, "company"))


@router.get("/quant", response_class=HTMLResponse)
def page_owner_quant(request: Request, user: AuthenticatedUser = Depends(_require_owner_concealed)):
    return templates.TemplateResponse(request, "owner/quant.html", _ctx(request, user, "quant"))
