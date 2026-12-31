"""Idempotent default seed data for Zero Money Trading Terminal V2."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from app.core.auth import hash_password, log_audit, normalize_email
from app.core.config import Settings, get_settings
from app.core.database import today_in_timezone, transaction, utc_now_iso

logger = logging.getLogger(__name__)

BASELINE_STRATEGIES: tuple[tuple[str, str, dict[str, object]], ...] = (
    (
        "mtf_ema_pullback_v1",
        "EMA Pullback + ADX Trend",
        {
            "htf": "1h",
            "ltf": "15m",
            "ema_fast": 20,
            "ema_slow": 50,
            "ema_trend": 200,
            "adx_min": 20.0,
            "rsi_long_min": 42.0,
            "rsi_long_max": 62.0,
            "rsi_short_min": 38.0,
            "rsi_short_max": 58.0,
            "atr_sl_mult": 1.5,
            "tp1_rr": 1.5,
            "tp2_rr": 2.5,
            "partial_close_pct": 0.5,
            "breakeven_after_tp1": True,
            "trail_atr_mult": 1.2,
        },
    ),
    (
        "donchian_breakout_v1",
        "Breakout + Volume Surge",
        {
            "htf": "1h",
            "ltf": "15m",
            "channel_len": 20,
            "ema_trend": 200,
            "adx_min": 22.0,
            "volume_mult_min": 1.5,
            "atr_sl_mult": 1.8,
            "tp1_rr": 1.6,
            "tp2_rr": 3.0,
            "partial_close_pct": 0.5,
            "breakeven_after_tp1": True,
            "trail_atr_mult": 1.5,
        },
    ),
    (
        "bb_squeeze_momentum_v1",
        "Volatility Squeeze Expansion",
        {
            "htf": "4h",
            "ltf": "15m",
            "bb_len": 20,
            "bb_std": 2.0,
            "kc_len": 20,
            "kc_mult": 1.5,
            "adx_min": 18.0,
            "rsi_mid": 50.0,
            "atr_sl_mult": 1.6,
            "tp1_rr": 1.5,
            "tp2_rr": 2.8,
            "partial_close_pct": 0.5,
            "breakeven_after_tp1": True,
            "trail_atr_mult": 1.3,
        },
    ),
)


def seed_defaults(
    db_path: str | Path | None = None,
    *,
    settings: Settings | None = None,
) -> dict[str, int]:
    """Seed isolated A/B accounts, fallback USD/PKR rate, baseline strategies, and optional Owner.

    Strictly idempotent: existing accounts, settings, strategies, and Owner are never overwritten.
    Never creates a weak or hardcoded default Owner password when env vars are blank.
    """
    cfg = settings if settings is not None else get_settings()
    target_db = db_path if db_path is not None else cfg.db_file
    now = utc_now_iso()
    trading_day = today_in_timezone(cfg.timezone)

    inserted_accounts = 0
    inserted_settings = 0
    inserted_strategies = 0
    inserted_owners = 0
    owner_missing_env = False
    owner_email_conflict: str | None = None

    accounts_seed = (
        ("A", "Account A (AI Training Lab)", 1000.0, 1000.0, 1000.0, 30.0, 0.0, 12, 0, None, trading_day, 0, now),
        ("B", "Account B (Personal Follow)", 20.0, 20.0, 20.0, 1.0, 0.0, 3, 0, None, trading_day, 0, now),
    )

    with transaction(target_db) as conn:
        for row in accounts_seed:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO accounts (
                    id, name, start_balance, cash, equity,
                    daily_loss_limit, daily_loss_used, max_open_trades,
                    consecutive_losses, paused_until, trading_day, reset_count, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                row,
            )
            inserted_accounts += max(cur.rowcount, 0)

        cur = conn.execute(
            """
            INSERT OR IGNORE INTO settings (key, value, updated_at)
            VALUES (?, ?, ?)
            """,
            ("usd_pkr_rate", f"{cfg.default_usd_pkr_rate:.2f}", now),
        )
        inserted_settings += max(cur.rowcount, 0)

        for name, technique_name, params in BASELINE_STRATEGIES:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO shadow_strategies (
                    name, technique_name, params_json, status, created_at, evaluated_at
                ) VALUES (?, ?, ?, 'PROMOTED', ?, ?)
                """,
                (name, technique_name, json.dumps(params, sort_keys=True), now, now),
            )
            inserted_strategies += max(cur.rowcount, 0)

        existing_owner = conn.execute(
            "SELECT id FROM users WHERE role = 'OWNER' LIMIT 1;"
        ).fetchone()
        if existing_owner is None:
            owner_email = normalize_email(cfg.owner_email)
            owner_password = cfg.owner_password
            if owner_email and owner_password:
                conflict = conn.execute(
                    "SELECT id FROM users WHERE email = ? LIMIT 1;",
                    (owner_email,),
                ).fetchone()
                if conflict is not None:
                    owner_email_conflict = owner_email
                else:
                    pw_hash = hash_password(owner_password)
                    cur = conn.execute(
                        """
                        INSERT INTO users (email, password_hash, role, is_active, created_at)
                        VALUES (?, ?, 'OWNER', 1, ?)
                        """,
                        (owner_email, pw_hash, now),
                    )
                    owner_id = int(cur.lastrowid or 0)
                    inserted_owners = 1
                    log_audit(
                        conn,
                        owner_id if owner_id > 0 else None,
                        "OWNER_SEEDED",
                        owner_email,
                        "system",
                        {"source": "seed_defaults"},
                    )
            else:
                owner_missing_env = True

    if owner_missing_env:
        logger.warning(
            "No OWNER account found and OWNER_EMAIL/OWNER_PASSWORD are not both set; "
            "skipping Owner seed (no default password created)."
        )
    if owner_email_conflict is not None:
        logger.warning(
            "Cannot seed OWNER account because email %s already exists with a non-OWNER role.",
            owner_email_conflict,
        )

    return {
        "accounts": inserted_accounts,
        "settings": inserted_settings,
        "strategies": inserted_strategies,
        "owners": inserted_owners,
    }
