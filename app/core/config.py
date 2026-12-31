"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[2]
APP_VERSION = "v2-step55"
STRICT_TAKER_PAPER_FILLS = True
TRADING_MODE = "paper"


def _env_str(name: str, default: str = "") -> str:
    """Return a stripped environment variable or default when unset/blank."""
    raw = os.getenv(name)
    if raw is None:
        return default
    stripped = raw.strip()
    return stripped if stripped else default


def _env_bool(name: str, default: bool) -> bool:
    """Parse a boolean environment variable strictly."""
    raw = _env_str(name)
    if not raw:
        return default
    lowered = raw.lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean for {name}: {raw!r}")


def _env_int(
    name: str,
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    """Parse an integer environment variable with strict bounds validation."""
    raw = _env_str(name)
    if not raw:
        value = default
    else:
        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError(f"Invalid integer for {name}: {raw!r}") from exc
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {value}")
    return value


def _env_float(name: str, default: float, *, positive: bool = False) -> float:
    """Parse a finite float environment variable with optional positivity check."""
    raw = _env_str(name)
    if not raw:
        value = default
    else:
        try:
            value = float(raw)
        except ValueError as exc:
            raise ValueError(f"Invalid float for {name}: {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if positive and value <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable runtime configuration for Zero Money Trading Terminal V2."""

    app_env: str = "development"
    host: str = "127.0.0.1"
    port: int = 8000
    timezone: str = "Asia/Karachi"
    enable_live_feeds: bool = True

    secret_key: str = field(default="", repr=False)
    admin_slug: str = field(default="", repr=False)
    owner_email: str = ""
    owner_password: str = field(default="", repr=False)

    db_path: str = "data/zeromoney.db"
    backup_dir: str = "backups"
    backup_retention_days: int = 14

    default_usd_pkr_rate: float = 278.0

    contact_email: str = "work.abdul.qadeer@gmail.com"
    portfolio_url: str = "abdulqadeer.me"

    groq_api_key: str = field(default="", repr=False)
    gemini_api_key: str = field(default="", repr=False)
    openrouter_api_key: str = field(default="", repr=False)

    app_version: str = APP_VERSION
    trading_mode: str = TRADING_MODE

    @property
    def is_production(self) -> bool:
        """Return True when running in production mode."""
        return self.app_env.lower() in {"prod", "production"}

    @property
    def db_file(self) -> Path:
        """Return resolved filesystem path to the SQLite database file."""
        path = Path(self.db_path).expanduser()
        return path.resolve() if path.is_absolute() else (BASE_DIR / path).resolve()

    @property
    def backup_path(self) -> Path:
        """Return resolved filesystem path to the backup directory."""
        path = Path(self.backup_dir).expanduser()
        return path.resolve() if path.is_absolute() else (BASE_DIR / path).resolve()


def load_settings(env_path: Path | None = None) -> Settings:
    """Load settings from optional .env file (without overriding real env vars)."""
    target_env = env_path if env_path is not None else (BASE_DIR / ".env")
    if target_env.is_file():
        load_dotenv(dotenv_path=target_env, override=False)

    return Settings(
        app_env=_env_str("APP_ENV", "development"),
        host=_env_str("HOST", "127.0.0.1"),
        port=_env_int("PORT", 8000, minimum=1, maximum=65535),
        timezone=_env_str("TIMEZONE", "Asia/Karachi"),
        enable_live_feeds=_env_bool("ENABLE_LIVE_FEEDS", True),
        secret_key=_env_str("SECRET_KEY", ""),
        admin_slug=_env_str("ADMIN_SLUG", ""),
        owner_email=_env_str("OWNER_EMAIL", ""),
        owner_password=_env_str("OWNER_PASSWORD", ""),
        db_path=_env_str("DB_PATH", "data/zeromoney.db"),
        backup_dir=_env_str("BACKUP_DIR", "backups"),
        backup_retention_days=_env_int("BACKUP_RETENTION_DAYS", 14, minimum=1),
        default_usd_pkr_rate=_env_float("DEFAULT_USD_PKR_RATE", 278.0, positive=True),
        contact_email=_env_str("CONTACT_EMAIL", "work.abdul.qadeer@gmail.com"),
        portfolio_url=_env_str("PORTFOLIO_URL", "abdulqadeer.me"),
        groq_api_key=_env_str("GROQ_API_KEY", ""),
        gemini_api_key=_env_str("GEMINI_API_KEY", ""),
        openrouter_api_key=_env_str("OPENROUTER_API_KEY", ""),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return load_settings()


def reset_settings_cache() -> None:
    """Clear the cached Settings instance (used in tests)."""
    get_settings.cache_clear()
