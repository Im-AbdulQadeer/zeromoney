"""One-way read-only Knowledge Vault bridge: Account A -> Account B.

Learns strictly from Account A (1,000 USDT) closed trades ONLY.
- Aggregate key (AGG|<regime>|<strategy>): approves strategy+regime for Account B
  once proven (>=5 closed trades, net PnL > 0, Profit Factor >= 1.25).
- Specific coin key (SYM|<symbol>|<regime>|<strategy>): auto-blacklists toxic coins
  on Account B (>=3 closed trades with net PnL < 0 or Profit Factor < 0.85).

Account B NEVER writes to Account A state, balances, or vault statistics.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from app.core.database import utc_now_iso

AGG_MIN_TRADES_FOR_APPROVAL = 5
AGG_MIN_PF_FOR_APPROVAL = 1.25

COIN_BLACKLIST_MIN_TRADES = 3
COIN_BLACKLIST_MAX_PF = 0.85

PROFIT_FACTOR_CAP = 99.0


def agg_pattern_key(regime: str, strategy_name: str) -> str:
    return f"AGG|{regime.upper().strip()}|{strategy_name.strip()}"


def sym_pattern_key(symbol: str, regime: str, strategy_name: str) -> str:
    return f"SYM|{symbol.upper().strip()}|{regime.upper().strip()}|{strategy_name.strip()}"


def _compute_stats(pnls: list[float]) -> tuple[int, int, float, float]:
    count = len(pnls)
    wins = 0
    gross_profit = 0.0
    gross_loss = 0.0
    total_pnl = 0.0
    for pnl in pnls:
        total_pnl += pnl
        if pnl > 0.0:
            wins += 1
            gross_profit += pnl
        elif pnl < 0.0:
            gross_loss += abs(pnl)
    if gross_loss > 0.0:
        pf = min(PROFIT_FACTOR_CAP, gross_profit / gross_loss)
    elif gross_profit > 0.0:
        pf = PROFIT_FACTOR_CAP
    else:
        pf = 0.0
    return count, wins, round(total_pnl, 6), round(pf, 4)


def _upsert_vault_row(
    conn: sqlite3.Connection,
    *,
    pattern_key: str,
    symbol: str | None,
    regime: str,
    strategy_name: str,
    technique_name: str,
    trades_count: int,
    wins: int,
    total_pnl: float,
    profit_factor: float,
    approved_for_b: int,
    now_iso: str,
) -> int | None:
    prev = conn.execute(
        "SELECT approved_for_b FROM knowledge_vault WHERE pattern_key = ? LIMIT 1;",
        (pattern_key,),
    ).fetchone()
    prev_approved = int(prev["approved_for_b"]) if prev is not None else None

    conn.execute(
        """
        INSERT INTO knowledge_vault (
            pattern_key, symbol, regime, strategy_name, technique_name,
            session_hour, trades_count, wins, total_pnl, profit_factor,
            approved_for_b, updated_at
        ) VALUES (?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(pattern_key) DO UPDATE SET
            technique_name = excluded.technique_name,
            trades_count = excluded.trades_count,
            wins = excluded.wins,
            total_pnl = excluded.total_pnl,
            profit_factor = excluded.profit_factor,
            approved_for_b = excluded.approved_for_b,
            updated_at = excluded.updated_at;
        """,
        (
            pattern_key,
            symbol,
            regime,
            strategy_name,
            technique_name,
            trades_count,
            wins,
            total_pnl,
            profit_factor,
            approved_for_b,
            now_iso,
        ),
    )
    return prev_approved


def record_account_a_closed_trade(
    conn: sqlite3.Connection,
    trade: dict[str, Any] | sqlite3.Row,
) -> dict[str, Any]:
    """Update Knowledge Vault from ONE closed Account A trade (strictly rejects Account B)."""
    acct = str(trade["account_id"]).upper().strip()
    if acct != "A":
        raise ValueError("Knowledge Vault only learns from Account A closed trades (one-way bridge).")
    if str(trade["status"]).upper().strip() != "CLOSED":
        raise ValueError("Trade must be CLOSED before recording into Knowledge Vault.")

    symbol = str(trade["symbol"]).upper().strip()
    regime = str(trade["regime"] or "UNKNOWN").upper().strip()
    strategy_name = str(trade["strategy_name"] or "").strip()
    technique_name = str(trade["technique_name"] or strategy_name).strip()
    if not strategy_name or regime == "UNKNOWN":
        return {"recorded": False, "reason": "missing_strategy_or_regime"}

    now_iso = utc_now_iso()

    # 1) Aggregate strategy + regime bucket across Account A closed trades
    agg_rows = conn.execute(
        """
        SELECT realized_pnl FROM trades
        WHERE account_id = 'A' AND status = 'CLOSED'
          AND strategy_name = ? AND UPPER(COALESCE(regime, '')) = ?;
        """,
        (strategy_name, regime),
    ).fetchall()
    agg_pnls = [float(r["realized_pnl"]) for r in agg_rows]
    a_cnt, a_wins, a_pnl, a_pf = _compute_stats(agg_pnls)
    agg_approved = (
        1
        if (a_cnt >= AGG_MIN_TRADES_FOR_APPROVAL and a_pnl > 0.0 and a_pf >= AGG_MIN_PF_FOR_APPROVAL)
        else 0
    )
    a_key = agg_pattern_key(regime, strategy_name)
    prev_agg = _upsert_vault_row(
        conn,
        pattern_key=a_key,
        symbol=None,
        regime=regime,
        strategy_name=strategy_name,
        technique_name=technique_name,
        trades_count=a_cnt,
        wins=a_wins,
        total_pnl=a_pnl,
        profit_factor=a_pf,
        approved_for_b=agg_approved,
        now_iso=now_iso,
    )
    if prev_agg != agg_approved and (prev_agg is not None or agg_approved == 1):
        status_label = "APPROVED_FOR_B" if agg_approved == 1 else "REVOKED_FOR_B"
        conn.execute(
            """
            INSERT INTO research_notes (source, title, summary, lesson, created_at)
            VALUES ('knowledge_vault', ?, ?, ?, ?);
            """,
            (
                f"{status_label}: {strategy_name} in {regime}",
                f"Account A trades={a_cnt}, pnl={a_pnl:.2f} USDT, pf={a_pf:.2f}",
                "One-way A -> B bridge updated automatically from Account A results.",
                now_iso,
            ),
        )

    # 2) Specific coin + regime + strategy bucket (used for coin-level approval OR blacklisting)
    sym_rows = conn.execute(
        """
        SELECT realized_pnl FROM trades
        WHERE account_id = 'A' AND status = 'CLOSED'
          AND symbol = ? AND strategy_name = ? AND UPPER(COALESCE(regime, '')) = ?;
        """,
        (symbol, strategy_name, regime),
    ).fetchall()
    sym_pnls = [float(r["realized_pnl"]) for r in sym_rows]
    s_cnt, s_wins, s_pnl, s_pf = _compute_stats(sym_pnls)
    sym_approved = (
        1
        if (s_cnt >= COIN_BLACKLIST_MIN_TRADES and s_pnl > 0.0 and s_pf >= AGG_MIN_PF_FOR_APPROVAL)
        else 0
    )
    s_key = sym_pattern_key(symbol, regime, strategy_name)
    _upsert_vault_row(
        conn,
        pattern_key=s_key,
        symbol=symbol,
        regime=regime,
        strategy_name=strategy_name,
        technique_name=technique_name,
        trades_count=s_cnt,
        wins=s_wins,
        total_pnl=s_pnl,
        profit_factor=s_pf,
        approved_for_b=sym_approved,
        now_iso=now_iso,
    )

    return {
        "recorded": True,
        "agg_key": a_key,
        "agg_approved_for_b": bool(agg_approved),
        "sym_key": s_key,
        "sym_trades": s_cnt,
        "sym_pnl": s_pnl,
    }


def is_pattern_approved_for_b(
    conn: sqlite3.Connection,
    *,
    symbol: str,
    regime: str,
    strategy_name: str,
) -> tuple[bool, str]:
    """Check whether Account B is allowed to take a STRONG signal for this pattern."""
    sym = symbol.upper().strip()
    reg = regime.upper().strip()
    strat = strategy_name.strip()
    if not sym or not reg or not strat:
        return False, "missing_pattern_metadata"

    # 1) Check toxic coin blacklist FIRST (protects Account B even if strategy wins elsewhere)
    s_row = conn.execute(
        """
        SELECT trades_count, total_pnl, profit_factor, approved_for_b
        FROM knowledge_vault WHERE pattern_key = ? LIMIT 1;
        """,
        (sym_pattern_key(sym, reg, strat),),
    ).fetchone()
    if s_row is not None:
        s_cnt = int(s_row["trades_count"])
        s_pnl = float(s_row["total_pnl"])
        s_pf = float(s_row["profit_factor"])
        if s_cnt >= COIN_BLACKLIST_MIN_TRADES and (s_pnl < 0.0 or s_pf < COIN_BLACKLIST_MAX_PF):
            return False, "coin_blacklisted_in_vault"
        if int(s_row["approved_for_b"]) == 1:
            _agg_chk = conn.execute(
                "SELECT approved_for_b FROM knowledge_vault WHERE pattern_key = ? LIMIT 1;",
                (agg_pattern_key(reg, strat),),
            ).fetchone()
            if _agg_chk is not None and int(_agg_chk["approved_for_b"]) == 1:
                return True, "coin_pattern_approved"

    # 2) Fall back to proven aggregate (strategy + regime) approval from Account A
    a_row = conn.execute(
        "SELECT approved_for_b FROM knowledge_vault WHERE pattern_key = ? LIMIT 1;",
        (agg_pattern_key(reg, strat),),
    ).fetchone()
    if a_row is not None and int(a_row["approved_for_b"]) == 1:
        return True, "strategy_regime_approved"

    return False, "awaiting_account_a_proof"


def get_vault_summary(conn: sqlite3.Connection) -> dict[str, Any]:
    """Return Owner-only summary of Knowledge Vault patterns and recent research notes."""
    rows = conn.execute(
        """
        SELECT pattern_key, symbol, regime, strategy_name, technique_name,
               trades_count, wins, total_pnl, profit_factor, approved_for_b, updated_at
        FROM knowledge_vault
        ORDER BY approved_for_b DESC, total_pnl DESC, trades_count DESC
        LIMIT 100;
        """
    ).fetchall()
    patterns = [dict(r) for r in rows]
    approved = [p for p in patterns if int(p["approved_for_b"]) == 1]
    blacklisted = [
        p
        for p in patterns
        if p["symbol"] is not None
        and int(p["trades_count"]) >= COIN_BLACKLIST_MIN_TRADES
        and (float(p["total_pnl"]) < 0.0 or float(p["profit_factor"]) < COIN_BLACKLIST_MAX_PF)
    ]
    notes = [
        dict(r)
        for r in conn.execute(
            "SELECT id, source, title, summary, lesson, created_at FROM research_notes ORDER BY id DESC LIMIT 20;"
        ).fetchall()
    ]
    return {
        "total_patterns": len(patterns),
        "approved_count": len(approved),
        "blacklisted_count": len(blacklisted),
        "patterns": patterns,
        "recent_notes": notes,
    }
