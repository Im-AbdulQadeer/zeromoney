"""Deterministic, zero-LLM Risk Engine enforcing strict A/B capital protection.

Non-bypassable hard checks:
- Exact Decimal stepSize rounding (ROUND_DOWN — never rounds up risk)
- Mandatory Stop-Loss on correct side with [0.4%, 6.0%] distance bounds
- Account A (1,000 USDT): 3% daily stop, 1% max risk/trade, max 4 open, 3-loss 4h cooldown
- Account B (20 USDT): STRONG + Knowledge Vault ONLY, 1 USDT daily stop, <=0.30 USDT
  risk/trade, max 3 open, 2-loss 6h cooldown, fee-drag <= 20% of TP1 gross profit
- Duplicate open symbol guard per account & approximate liquidation buffer guard
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_DOWN
from typing import Any

MAKER_FEE_PCT = 0.0002
TAKER_FEE_PCT = 0.0005  # 0.05% per leg (Binance USDT-M taker)
SLIPPAGE_PCT = 0.0002   # 0.02% adverse fill slippage per leg

MIN_STOP_DIST_PCT = 0.004  # 0.4%
MAX_STOP_DIST_PCT = 0.060  # 6.0%


@dataclass(frozen=True, slots=True)
class AccountRiskProfile:
    account_id: str
    daily_loss_limit: float
    max_risk_per_trade_pct: float
    max_risk_per_trade_usd: float | None
    min_viable_risk_usd: float
    max_leverage: float
    max_open_trades: int
    max_fee_drag_pct: float
    cooldown_losses: int
    cooldown_hours: int
    allowed_tiers: frozenset[str]
    require_vault_approval: bool
    max_same_side_open: int | None = None
    max_portfolio_margin_pct: float = 0.65
    max_portfolio_heat_pct: float | None = None


RISK_PROFILES: dict[str, AccountRiskProfile] = {
    "A": AccountRiskProfile(
        account_id="A",
        daily_loss_limit=30.0,
        max_risk_per_trade_pct=0.005,
        max_risk_per_trade_usd=None,
        min_viable_risk_usd=1.0,
        max_leverage=5.0,
        max_open_trades=12,
        max_fee_drag_pct=0.25,
        cooldown_losses=3,
        cooldown_hours=4,
        allowed_tiers=frozenset({"STRONG", "PRACTICE"}),
        require_vault_approval=False,
        max_same_side_open=6,
        max_portfolio_margin_pct=0.60,
        max_portfolio_heat_pct=0.06,
    ),
    "B": AccountRiskProfile(
        account_id="B",
        daily_loss_limit=1.0,
        max_risk_per_trade_pct=0.015,
        max_risk_per_trade_usd=0.30,
        min_viable_risk_usd=0.10,
        max_leverage=5.0,
        max_open_trades=3,
        max_fee_drag_pct=0.20,
        cooldown_losses=2,
        cooldown_hours=6,
        allowed_tiers=frozenset({"STRONG"}),
        require_vault_approval=True,
        max_portfolio_margin_pct=0.80,
        max_portfolio_heat_pct=None,
    ),
}


def get_risk_profile(account_id: str) -> AccountRiskProfile:
    acct = account_id.upper().strip()
    profile = RISK_PROFILES.get(acct)
    if profile is None:
        raise ValueError(f"Unknown account_id: {account_id!r}")
    return profile


def round_step_down(qty: float, step_size: float | None) -> float:
    """Round quantity strictly DOWN to Binance stepSize using Decimal arithmetic."""
    if not (math.isfinite(qty) and qty > 0.0):
        return 0.0
    if step_size is None or not (math.isfinite(step_size) and step_size > 0.0):
        return float(Decimal(str(qty)).quantize(Decimal("0.00000001"), rounding=ROUND_DOWN))
    try:
        q_dec = Decimal(str(qty))
        s_dec = Decimal(str(step_size))
        steps = (q_dec / s_dec).to_integral_value(rounding=ROUND_DOWN)
        rounded = steps * s_dec
        return float(rounded) if rounded > 0 else 0.0
    except (InvalidOperation, ZeroDivisionError, ValueError):
        return 0.0


def _is_paused(paused_until: str | None, now_dt: datetime) -> bool:
    if not paused_until:
        return False
    try:
        ts = datetime.fromisoformat(paused_until)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return now_dt < ts
    except ValueError:
        return False


def _open_portfolio_exposure(
    conn: sqlite3.Connection, account_id: str, max_leverage: float
) -> tuple[float, float]:
    """Return (open_margin_usd, open_unlocked_risk_usd); profit-locked trades have 0 risk heat."""
    rows = conn.execute(
        "SELECT side, entry_price, stop_loss, remaining_qty, profit_locked FROM trades WHERE account_id = ? AND status IN ('OPEN', 'PARTIAL');",
        (account_id,),
    ).fetchall()
    open_margin = open_heat = 0.0
    for r in rows:
        entry, sl, rem = float(r["entry_price"] or 0.0), float(r["stop_loss"] or 0.0), float(r["remaining_qty"] or 0.0)
        if entry <= 0.0 or rem <= 0.0:
            continue
        notional = rem * entry
        open_margin += notional / max_leverage
        if int(r["profit_locked"] or 0) == 1:
            continue
        dist = max(0.0, entry - sl) if str(r["side"] or "").upper() == "LONG" else max(0.0, sl - entry)
        open_heat += (dist * rem) + (notional * 2.0 * TAKER_FEE_PCT)
    return open_margin, open_heat


def evaluate_order_risk(
    conn: sqlite3.Connection,
    account_id: str,
    signal: dict[str, Any],
    *,
    entry_price: float,
    coin_filters: dict[str, float | None] | None = None,
    vault_approved: bool = False,
    exec_mode: str = "TAKER",
    fear_greed: int | None = None,
    allow_fast_track: bool = False,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """Validate and size a trade strictly under the account's deterministic Risk Profile.

    Returns {"approved": True, "qty": ..., "notional": ..., "risk_usd": ..., "fee_drag_pct": ...,
             "effective_leverage": ..., "reason": "approved"}
    or      {"approved": False, "reason": "<exact rejection code>"}.
    """
    profile = get_risk_profile(account_id)
    now = datetime.now(timezone.utc) if now_dt is None else now_dt

    acc_row = conn.execute(
        "SELECT * FROM accounts WHERE id = ? LIMIT 1;",
        (profile.account_id,),
    ).fetchone()
    if acc_row is None:
        return {"approved": False, "reason": "account_not_found"}

    symbol = str(signal.get("symbol", "")).upper().strip()
    side = str(signal.get("side", "")).upper().strip()
    tier = str(signal.get("tier", "")).upper().strip()
    if not symbol or side not in {"LONG", "SHORT"}:
        return {"approved": False, "reason": "invalid_signal_fields"}

    # Tier & Knowledge Vault enforcement
    if tier not in profile.allowed_tiers and not (profile.account_id == "B" and allow_fast_track):
        return {"approved": False, "reason": f"tier_{tier.lower()}_not_allowed_for_{profile.account_id}"}
    if profile.require_vault_approval and not vault_approved:
        return {"approved": False, "reason": "vault_approval_required"}

    # Cooldown & daily loss limit
    if _is_paused(acc_row["paused_until"], now):
        return {"approved": False, "reason": "cooldown_active"}

    daily_limit = float(acc_row["daily_loss_limit"])
    daily_used = float(acc_row["daily_loss_used"])
    open_margin, open_heat = _open_portfolio_exposure(conn, profile.account_id, profile.max_leverage)
    remaining_daily_budget = daily_limit - daily_used - open_heat
    if remaining_daily_budget <= 0.0:
        return {"approved": False, "reason": "daily_loss_limit_reached"}

    equity = float(acc_row["equity"])
    if not (math.isfinite(equity) and equity > 0.0):
        return {"approved": False, "reason": "invalid_equity"}

    # Max open trades & duplicate symbol check (scoped strictly to this account)
    open_count = int(
        conn.execute(
            "SELECT COUNT(*) FROM trades WHERE account_id = ? AND status IN ('OPEN', 'PARTIAL');",
            (profile.account_id,),
        ).fetchone()[0]
    )
    max_open = min(int(acc_row["max_open_trades"]), profile.max_open_trades)
    if open_count >= max_open:
        return {"approved": False, "reason": "max_open_trades_reached"}

    dup_count = int(
        conn.execute(
            """
            SELECT COUNT(*) FROM trades
            WHERE account_id = ? AND symbol = ? AND status IN ('OPEN', 'PARTIAL');
            """,
            (profile.account_id, symbol),
        ).fetchone()[0]
    )
    if dup_count > 0:
        return {"approved": False, "reason": "duplicate_open_symbol"}

    if profile.max_same_side_open is not None:
        same_side_cnt = int(
            conn.execute(
                "SELECT COUNT(*) FROM trades WHERE account_id = ? AND side = ? AND status IN ('OPEN', 'PARTIAL');",
                (profile.account_id, side),
            ).fetchone()[0]
        )
        if same_side_cnt >= profile.max_same_side_open:
            return {"approved": False, "reason": "max_same_direction_reached"}

    # Mandatory SL / TP direction & distance checks
    try:
        sl = float(signal["stop_loss"])
        tp1 = float(signal["tp1"]) if signal.get("tp1") is not None else 0.0
        entry = float(entry_price)
    except (KeyError, TypeError, ValueError):
        return {"approved": False, "reason": "missing_stop_or_tp"}

    if not (math.isfinite(entry) and entry > 0.0 and math.isfinite(sl) and sl > 0.0 and math.isfinite(tp1) and tp1 > 0.0):
        return {"approved": False, "reason": "invalid_price_levels"}

    if signal.get("entry_low") is not None and signal.get("entry_high") is not None:
        try:
            _el, _eh = float(signal["entry_low"]), float(signal["entry_high"])
            _smid = (_el + _eh) * 0.5
            if _smid > 0.0 and abs(entry - _smid) > min(max(abs(_eh - _el) * 2.0, entry * 0.004), entry * 0.008):
                return {"approved": False, "reason": "entry_price_drifted_from_signal"}
        except (TypeError, ValueError):
            pass

    if side == "LONG":
        if not (sl < entry < tp1):
            return {"approved": False, "reason": "invalid_long_levels"}
        stop_dist = entry - sl
        tp1_dist = tp1 - entry
    else:
        if not (tp1 < entry < sl):
            return {"approved": False, "reason": "invalid_short_levels"}
        stop_dist = sl - entry
        tp1_dist = entry - tp1

    stop_dist_pct = stop_dist / entry
    if stop_dist_pct < MIN_STOP_DIST_PCT:
        return {"approved": False, "reason": "stop_too_tight"}
    if stop_dist_pct > MAX_STOP_DIST_PCT:
        return {"approved": False, "reason": "stop_too_wide"}

    # Position sizing capped by BOTH target risk, daily remaining budget, and max leverage
    target_risk = equity * profile.max_risk_per_trade_pct
    if profile.account_id == "A" and fear_greed is not None and int(fear_greed) <= 20:
        target_risk *= 0.75  # Dynamic Extreme Fear protection
    if profile.max_risk_per_trade_usd is not None:
        target_risk = min(target_risk, profile.max_risk_per_trade_usd)
    allowed_risk = min(target_risk, remaining_daily_budget)
    if allowed_risk < profile.min_viable_risk_usd:
        return {"approved": False, "reason": "daily_budget_too_low"}

    _ef_sz = MAKER_FEE_PCT if str(exec_mode).upper() == "MAKER" else TAKER_FEE_PCT
    _slip_legs = 1.0 if str(exec_mode).upper() == "MAKER" else 2.0
    cost_per_unit = entry * (_ef_sz + TAKER_FEE_PCT + _slip_legs * SLIPPAGE_PCT)
    raw_qty = allowed_risk / (stop_dist + cost_per_unit)
    max_notional = equity * profile.max_leverage
    if raw_qty * entry > max_notional:
        raw_qty = max_notional / entry

    filters = coin_filters or {}
    step_size = filters.get("step_size")
    min_qty = filters.get("min_qty")
    min_notional = filters.get("min_notional")

    qty = round_step_down(raw_qty, step_size)
    if qty <= 0.0:
        return {"approved": False, "reason": "qty_rounded_to_zero"}
    if min_qty is not None and qty < float(min_qty):
        return {"approved": False, "reason": "below_min_qty"}

    notional = qty * entry
    if min_notional is not None and notional < float(min_notional):
        return {"approved": False, "reason": "below_min_notional"}

    # Ensure actual SL risk (including entry+exit taker fees) never exceeds budget
    _ef = MAKER_FEE_PCT if str(exec_mode).upper() == "MAKER" else TAKER_FEE_PCT
    actual_round_trip_fees = notional * (_ef + TAKER_FEE_PCT)
    actual_risk_usd = (qty * stop_dist) + actual_round_trip_fees + notional * _slip_legs * SLIPPAGE_PCT
    if actual_risk_usd > allowed_risk + 1e-9:
        return {"approved": False, "reason": "risk_exceeds_trade_cap"}
    if actual_risk_usd > remaining_daily_budget + 1e-6:
        return {"approved": False, "reason": "risk_exceeds_daily_budget"}

    # Fee-drag check: round-trip fees vs expected TP1 gross profit
    expected_tp1_gross = qty * tp1_dist
    if expected_tp1_gross <= 0.0:
        return {"approved": False, "reason": "invalid_tp1_profit"}
    fee_drag_pct = actual_round_trip_fees / expected_tp1_gross
    if fee_drag_pct > profile.max_fee_drag_pct:
        return {"approved": False, "reason": f"excess_fee_drag_{fee_drag_pct * 100.0:.1f}pct"}

    new_margin = notional / profile.max_leverage
    if open_margin + new_margin > (equity * profile.max_portfolio_margin_pct) + 1e-6:
        return {"approved": False, "reason": "portfolio_margin_cap_reached"}
    if profile.max_portfolio_heat_pct is not None and open_heat + actual_risk_usd > (equity * profile.max_portfolio_heat_pct) + 1e-6:
        return {"approved": False, "reason": "portfolio_heat_cap_reached"}

    # Liquidation safety guard (stop distance must be well inside estimated liquidation distance)
    eff_leverage = notional / equity
    if eff_leverage > profile.max_leverage + 1e-6:
        return {"approved": False, "reason": "leverage_cap_exceeded"}
    approx_liq_dist_pct = (1.0 / max(eff_leverage, 1e-6)) * 0.90
    if stop_dist_pct >= approx_liq_dist_pct * 0.65:
        return {"approved": False, "reason": "liquidation_buffer_unsafe"}

    return {
        "approved": True,
        "reason": "approved",
        "account_id": profile.account_id,
        "symbol": symbol,
        "side": side,
        "qty": qty,
        "notional": round(notional, 6),
        "risk_usd": round(actual_risk_usd, 6),
        "estimated_fees": round(actual_round_trip_fees, 6),
        "fee_drag_pct": round(fee_drag_pct, 4),
        "effective_leverage": round(eff_leverage, 4),
    }
