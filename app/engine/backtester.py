"""Instant Historical Backtester & Walk-Forward Discovery Lab (1h / 4h, Free Binance Data).

CLI examples (on 1 GB RAM Azure VM):
    python -m app.engine.backtester --symbols BTCUSDT,ETHUSDT,SOLUSDT,XRPUSDT,DOGEUSDT --interval 4h --days 180 --discover --promote
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import numpy as np

from app.core.config import get_settings
from app.core.database import transaction, utc_now_iso
from app.engine.indicators import adx, atr, bollinger_bands, donchian_prior, ema, keltner_channels, rsi
from app.engine.shadow_engine import register_shadow_strategy
from app.engine.time_machine import SIM_NOTIONAL_USDT, evaluate_replay_stats, simulate_single_trade

KLINES_URL = "https://fapi.binance.com/fapi/v1/klines"
FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate"

# Core 4 + Step 25 Institutional 4 (8 total tested in --discover)
WF_FAMILIES = (
    ("mtf_ema_pullback_v1", "EMA Pullback + ADX", {"base_strategy": "mtf_ema_pullback_v1", "atr_sl_mult": 2.0, "tp1_rr": 1.5, "tp2_rr": 2.6, "adx_min": 20.0, "partial_close_pct": 0.5}),
    ("donchian_breakout_v1", "Donchian Breakout", {"base_strategy": "donchian_breakout_v1", "channel_len": 20, "atr_sl_mult": 2.1, "tp1_rr": 1.5, "tp2_rr": 2.8, "adx_min": 22.0, "partial_close_pct": 0.5}),
    ("bb_squeeze_momentum_v1", "BB Squeeze Expansion", {"base_strategy": "bb_squeeze_momentum_v1", "bb_len": 20, "kc_len": 20, "atr_sl_mult": 1.9, "tp1_rr": 1.5, "tp2_rr": 2.6, "adx_min": 18.0, "partial_close_pct": 0.5}),
    ("liquidity_sweep_reclaim_v1", "Liquidity Sweep Reclaim", {"base_strategy": "liquidity_sweep_reclaim_v1", "sweep_len": 20, "atr_sl_mult": 1.9, "tp1_rr": 1.5, "tp2_rr": 2.6, "adx_min": 18.0, "partial_close_pct": 0.5}),
)

DISCOVERY_FAMILIES = (
    ("ema200_trend_pullback_v1", "EMA200 Strict Pullback (ADX>=25)", {"base_strategy": "ema200_trend_pullback_v1", "atr_sl_mult": 2.5, "tp1_rr": 1.5, "tp2_rr": 3.0, "adx_min": 25.0, "partial_close_pct": 0.0}),
    ("rsi_bb_mean_reversion_v1", "RSI+BB Range Mean Reversion", {"base_strategy": "rsi_bb_mean_reversion_v1", "bb_len": 20, "bb_std": 2.0, "adx_max": 24.0, "rsi_low": 34.0, "rsi_high": 66.0, "atr_sl_mult": 2.2, "tp1_rr": 1.5, "tp2_rr": 2.4, "partial_close_pct": 0.5}),
    ("donchian_4h_turtle_v1", "Turtle 20-Bar Breakout + EMA200", {"base_strategy": "donchian_4h_turtle_v1", "channel_len": 20, "atr_sl_mult": 2.5, "tp1_rr": 1.8, "tp2_rr": 3.5, "adx_min": 22.0, "partial_close_pct": 0.0}),
    ("macd_trend_continuation_v1", "MACD Flip + EMA200 Trend", {"base_strategy": "macd_trend_continuation_v1", "atr_sl_mult": 2.3, "tp1_rr": 1.5, "tp2_rr": 3.0, "adx_min": 22.0, "partial_close_pct": 0.0}),
)


async def fetch_historical_klines(
    symbol: str, *, interval: str = "1h", days: int = 90, transport: httpx.AsyncBaseTransport | None = None
) -> list[dict[str, Any]]:
    sym = symbol.upper().strip()
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = int((datetime.now(timezone.utc) - timedelta(days=max(7, min(365, days)))).timestamp() * 1000)
    out: list[dict[str, Any]] = []
    cur = start_ms
    async with httpx.AsyncClient(timeout=15.0, transport=transport) as client:
        for _ in range(12):
            if cur >= end_ms:
                break
            r = await client.get(KLINES_URL, params={"symbol": sym, "interval": interval, "startTime": cur, "endTime": end_ms, "limit": 1000})
            if r.status_code != 200:
                break
            rows = r.json()
            if not isinstance(rows, list) or not rows:
                break
            for row in rows:
                out.append({
                    "open_time": int(row[0]), "open": float(row[1]), "high": float(row[2]),
                    "low": float(row[3]), "close": float(row[4]), "volume": float(row[5]),
                    "close_time": int(row[6]),
                })
            nxt = int(rows[-1][6]) + 1
            if nxt <= cur or len(rows) < 1000:
                break
            cur = nxt
            await asyncio.sleep(0.15)
    return out


async def fetch_historical_funding(
    symbol: str, *, days: int = 90, transport: httpx.AsyncBaseTransport | None = None
) -> list[dict[str, Any]]:
    sym = symbol.upper().strip()
    start_ms = int((datetime.now(timezone.utc) - timedelta(days=max(7, min(365, days)))).timestamp() * 1000)
    out: list[dict[str, Any]] = []
    cur = start_ms
    async with httpx.AsyncClient(timeout=15.0, transport=transport) as client:
        for _ in range(4):
            r = await client.get(FUNDING_URL, params={"symbol": sym, "startTime": cur, "limit": 1000})
            if r.status_code != 200:
                break
            rows = r.json()
            if not isinstance(rows, list) or not rows:
                break
            out.extend(rows)
            if len(rows) < 1000:
                break
            cur = int(rows[-1]["fundingTime"]) + 1
            await asyncio.sleep(0.15)
    return out


def _apply_funding_to_trade(trade: dict[str, Any], candles: list[dict[str, Any]], funding_rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not funding_rows:
        return trade
    t0 = int(candles[int(trade["entry_index"])]["open_time"])
    t1 = int(candles[int(trade["exit_index"])]["close_time"])
    rate_sum = 0.0
    for f in funding_rows:
        ft = int(f.get("fundingTime", 0))
        if t0 <= ft <= t1:
            try:
                rate_sum += float(f.get("fundingRate", 0.0))
            except (TypeError, ValueError):
                continue
    if rate_sum == 0.0:
        return trade
    fund_delta = (-SIM_NOTIONAL_USDT * rate_sum) if trade["side"] == "LONG" else (SIM_NOTIONAL_USDT * rate_sum)
    updated = dict(trade)
    updated["funding_pnl"] = round(fund_delta, 6)
    updated["net_pnl"] = round(float(trade["net_pnl"]) + fund_delta, 6)
    return updated


def _macd_hist(closes: np.ndarray) -> np.ndarray:
    ef = ema(closes, 12)
    es = ema(closes, 26)
    ml = ef - es
    sig = ema(ml, 9)
    return ml - sig


from app.engine.risk_engine import MAX_STOP_DIST_PCT as _MAX_SD, MIN_STOP_DIST_PCT as _MIN_SD


def _simulate_series(
    candles: list[dict[str, Any]],
    *,
    family: str,
    params: dict[str, Any],
    funding_rows: list[dict[str, Any]],
    maker_entry: bool,
    min_entry_bar: int = 0,
    max_hold_bars: int = 24,
    gap_stops: bool = False,
    soft_locks: bool = False,
    locked_hold_bars: int | None = None,
    signal_only: bool = False,
) -> list[dict[str, Any]]:
    if len(candles) < 70:
        return []
    opens = np.array([float(c["open"]) for c in candles], dtype=np.float64)
    highs = np.array([float(c["high"]) for c in candles], dtype=np.float64)
    lows = np.array([float(c["low"]) for c in candles], dtype=np.float64)
    closes = np.array([float(c["close"]) for c in candles], dtype=np.float64)
    e20, e50 = ema(closes, 20), ema(closes, 50)
    e200 = ema(closes, 200) if len(candles) >= 205 else None
    atr_a, rsi_a = atr(highs, lows, closes, 14), rsi(closes, 14)
    adx_a, _p, _m = adx(highs, lows, closes, 14)
    bb_u = bb_l = kc_u = kc_l = hist_a = None
    if family in ("bb_squeeze_momentum_v1", "rsi_bb_mean_reversion_v1"):
        bb_u, _bm, bb_l, _bw = bollinger_bands(closes, int(params.get("bb_len", 20)), float(params.get("bb_std", 2.0)))
    if family == "bb_squeeze_momentum_v1":
        kc_u, _km, kc_l = keltner_channels(highs, lows, closes, int(params.get("kc_len", 20)), 10, float(params.get("kc_mult", 1.5)))
    if family == "macd_trend_continuation_v1":
        hist_a = _macd_hist(closes)

    sl_m = max(1.5, float(params.get("atr_sl_mult", 2.0)))
    tp1_rr = max(1.5, float(params.get("tp1_rr", 1.5)))
    tp2_rr = max(2.2, min(float(params.get("tp2_rr", 2.6)), 6.5))
    tp1_rr = min(tp1_rr, tp2_rr - 0.5)
    partial_pct = float(params.get("partial_close_pct", 0.5))
    adx_min = float(params.get("adx_min", 18.0))
    adx_max = float(params.get("adx_max", 24.0))
    ch_len = int(params.get("channel_len", params.get("sweep_len", 20)))

    trades: list[dict[str, Any]] = []
    i = max(52, min_entry_bar)
    lim = len(candles) - 2
    while i <= lim:
        vals = (e20[i], e50[i], atr_a[i], rsi_a[i], adx_a[i])
        if not all(math.isfinite(float(v)) for v in vals):
            i += 1; continue
        ef, es, av, rv, dx = float(e20[i]), float(e50[i]), float(atr_a[i]), float(rsi_a[i]), float(adx_a[i])
        cl, op, lo, hi = float(closes[i]), float(opens[i]), float(lows[i]), float(highs[i])
        e200_v = float(e200[i]) if (e200 is not None and math.isfinite(float(e200[i]))) else None
        side: str | None = None

        if av > 0.0:
            if family == "rsi_bb_mean_reversion_v1" and bb_u is not None and bb_l is not None:
                if dx <= adx_max and math.isfinite(float(bb_u[i])) and math.isfinite(float(bb_l[i])):
                    if lo <= float(bb_l[i]) and cl > float(bb_l[i]) and rv <= float(params.get("rsi_low", 34.0)) and cl >= op:
                        side = "LONG"
                    elif hi >= float(bb_u[i]) and cl < float(bb_u[i]) and rv >= float(params.get("rsi_high", 66.0)) and cl <= op:
                        side = "SHORT"
            elif family == "turtle_55_daily_v1":
                ph, pl = donchian_prior(highs[: i + 1], lows[: i + 1], period=55)
                if ph is not None and pl is not None:
                    side = "LONG" if cl > ph else ("SHORT" if cl < pl else None)
            elif family == "ema200_trend_pullback_v1" and e200_v is not None:
                if dx >= adx_min:
                    if ef > es > e200_v and min(lo, float(lows[i - 1])) <= ef * 1.006 and cl >= ef and cl >= op and 42.0 <= rv <= 64.0:
                        side = "LONG"
                    elif ef < es < e200_v and max(hi, float(highs[i - 1])) >= ef * 0.994 and cl <= ef and cl <= op and 36.0 <= rv <= 58.0:
                        side = "SHORT"
            elif family == "donchian_4h_turtle_v1":
                if dx >= adx_min:
                    ph, pl = donchian_prior(highs[: i + 1], lows[: i + 1], period=ch_len)
                    if ph is not None and pl is not None:
                        bull_ok = (e200_v is None) or (cl > e200_v)
                        bear_ok = (e200_v is None) or (cl < e200_v)
                        if bull_ok and ef > es and cl > ph and cl >= op:
                            side = "LONG"
                        elif bear_ok and ef < es and cl < pl and cl <= op:
                            side = "SHORT"
            elif family == "macd_trend_continuation_v1" and hist_a is not None and e200_v is not None and i >= 2:
                h_prev, h_now = float(hist_a[i - 1]), float(hist_a[i])
                if dx >= adx_min and math.isfinite(h_prev) and math.isfinite(h_now):
                    if cl > e200_v and ef > es and h_prev <= 0.0 < h_now and cl >= op:
                        side = "LONG"
                    elif cl < e200_v and ef < es and h_prev >= 0.0 > h_now and cl <= op:
                        side = "SHORT"
            elif dx >= adx_min:
                if family == "donchian_breakout_v1":
                    ph, pl = donchian_prior(highs[: i + 1], lows[: i + 1], period=ch_len)
                    if ph is not None and pl is not None:
                        side = "LONG" if (ef > es and cl > ph and cl >= op) else ("SHORT" if (ef < es and cl < pl and cl <= op) else None)
                elif family == "bb_squeeze_momentum_v1" and bb_u is not None and bb_l is not None and kc_u is not None and kc_l is not None:
                    sq = any((i - b >= 0 and all(math.isfinite(float(a[i - b])) for a in (bb_u, bb_l, kc_u, kc_l)) and bb_u[i - b] <= kc_u[i - b] and bb_l[i - b] >= kc_l[i - b]) for b in range(1, 6))
                    if sq and math.isfinite(float(bb_u[i])) and math.isfinite(float(bb_l[i])):
                        side = "LONG" if (ef > es and cl > float(bb_u[i]) and cl >= op and rv > 50.0) else ("SHORT" if (ef < es and cl < float(bb_l[i]) and cl <= op and rv < 50.0) else None)
                elif family == "liquidity_sweep_reclaim_v1":
                    ph, pl = donchian_prior(highs[: i + 1], lows[: i + 1], period=ch_len)
                    rng = max(1e-12, hi - lo)
                    if ph is not None and pl is not None:
                        side = "LONG" if (ef > es and lo < pl and cl > pl and cl >= op and (min(op, cl) - lo) / rng >= 0.35) else ("SHORT" if (ef < es and hi > ph and cl < ph and cl <= op and (hi - max(op, cl)) / rng >= 0.35) else None)
                else:
                    side = "LONG" if (ef > es and min(lo, float(lows[i - 1])) <= ef * 1.008 and cl >= op and 40.0 <= rv <= 72.0) else ("SHORT" if (ef < es and max(hi, float(highs[i - 1])) >= ef * 0.992 and cl <= op and 28.0 <= rv <= 60.0) else None)

        if side is None:
            i += 1; continue
        nxt_op = float(candles[i + 1]["open"])
        sdist = sl_m * av
        if nxt_op <= 0.0 or not (_MIN_SD <= sdist / nxt_op <= _MAX_SD):
            i += 1; continue
        if signal_only:
            trades.append({"signal_index": i, "side": side, "stop_dist": sdist})
            i += 1; continue
        res = simulate_single_trade(
            candles, i + 1, side=side, stop_dist=sdist, tp1_rr=tp1_rr, tp2_rr=tp2_rr,
            partial_close_pct=partial_pct, atr_series=atr_a, max_hold_bars=max_hold_bars, maker_entry=maker_entry,
            gap_stops=gap_stops, soft_locks=soft_locks, locked_hold_bars=locked_hold_bars,
        )
        if res is None:
            i += 1; continue
        res = dict(res); res["signal_index"] = i; res["stop_dist"] = sdist
        trades.append(_apply_funding_to_trade(res, candles, funding_rows))
        i = int(res["exit_index"]) + 1
    return trades


def run_walk_forward_backtest(
    symbol: str,
    candles: list[dict[str, Any]],
    *,
    strategy_name: str = "mtf_ema_pullback_v1",
    params: dict[str, Any] | None = None,
    funding_rows: list[dict[str, Any]] | None = None,
    interval: str = "1h",
    train_ratio: float = 0.70,
    min_oos_trades: int = 8,
    min_oos_pf: float = 1.20,
    max_oos_dd_pct: float = 15.0,
    max_hold_hours: int | None = None,
    live_parity: bool = False,
) -> dict[str, Any]:
    """Zero-leakage 70/30 Train/OOS walk-forward with full EMA200 warm-up."""
    cfg = dict(params or {"base_strategy": strategy_name})
    family = str(cfg.get("base_strategy") or strategy_name)
    fr = funding_rows or []
    _bar_hours = {"4h": 4, "1d": 24}.get(interval, 1)
    _live_hold_bars = {"4h": 9, "1d": 45}.get(interval, 18)
    hold = max(2, int(round(max_hold_hours / _bar_hours))) if max_hold_hours else _live_hold_bars
    split_idx = int(len(candles) * max(0.5, min(0.85, train_ratio)))
    train_bars = candles[:split_idx]
    oos_start = max(0, split_idx - 205)
    oos_bars = candles[oos_start:]
    oos_min_entry = split_idx - oos_start

    _par: dict[str, Any] = {"gap_stops": True, "soft_locks": interval != "1d", "locked_hold_bars": (12 if interval == "4h" else None)} if live_parity else {}
    t_train = _simulate_series(train_bars, family=family, params=cfg, funding_rows=fr, maker_entry=False, max_hold_bars=hold, **_par)
    t_oos_taker = _simulate_series(oos_bars, family=family, params=cfg, funding_rows=fr, maker_entry=False, min_entry_bar=oos_min_entry, max_hold_bars=hold, **_par)
    t_oos_maker = _simulate_series(oos_bars, family=family, params=cfg, funding_rows=fr, maker_entry=True, min_entry_bar=oos_min_entry, max_hold_bars=hold, **_par)

    train_s = evaluate_replay_stats(t_train, min_trades=min_oos_trades, min_profit_factor=min_oos_pf, max_drawdown_pct=max_oos_dd_pct, strict_min_samples=False)
    taker_o = evaluate_replay_stats(t_oos_taker, min_trades=min_oos_trades, min_profit_factor=min_oos_pf, max_drawdown_pct=max_oos_dd_pct, strict_min_samples=True)
    maker_o = evaluate_replay_stats(t_oos_maker, min_trades=min_oos_trades, min_profit_factor=min_oos_pf, max_drawdown_pct=max_oos_dd_pct, strict_min_samples=True)
    from app.core.config import STRICT_TAKER_PAPER_FILLS
    best_mode = "TAKER" if STRICT_TAKER_PAPER_FILLS else ("MAKER" if maker_o["net_pnl"] >= taker_o["net_pnl"] else "TAKER")
    best_s = maker_o if best_mode == "MAKER" else taker_o
    return {
        "symbol": symbol.upper().strip(), "strategy_name": strategy_name, "family": family,
        "interval": interval, "bars": len(candles), "split_index": split_idx,
        "best_mode": best_mode, "passed": bool(best_s["passed"] and best_s["net_pnl"] > 0.0),
        "train": train_s, "taker_oos": taker_o, "maker_oos": maker_o,
        "params": cfg, "created_at": utc_now_iso(),
    }


def save_backtest_run(conn: sqlite3.Connection, result: dict[str, Any], *, promote_shadow: bool = False) -> int:
    bs = result["maker_oos"] if result["best_mode"] == "MAKER" else result["taker_oos"]
    iv = result.get("interval", "1h")
    cur = conn.execute(
        """INSERT INTO backtest_runs (
            symbol, strategy_name, exec_mode, bars_tested, oos_trades, oos_win_rate,
            oos_profit_factor, oos_net_pnl, oos_max_dd_pct, passed, summary_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);""",
        (
            result["symbol"], f"{result['strategy_name']}@{iv}", result["best_mode"], int(result["bars"]),
            int(bs["trades_tested"]), float(bs["win_rate"]), float(bs["profit_factor"]),
            float(bs["net_pnl"]), float(bs["max_drawdown_pct"]), 1 if result["passed"] else 0,
            json.dumps(result, sort_keys=True, separators=(",", ":")), result["created_at"],
        ),
    )
    if result["passed"]:
        conn.execute(
            "INSERT INTO research_notes (source, title, summary, lesson, created_at) VALUES ('walk_forward', ?, ?, ?, ?);",
            (
                f"WF PASS: {result['strategy_name']}@{iv} on {result['symbol']} ({result['best_mode']})",
                f"OOS n={bs['trades_tested']} PF={bs['profit_factor']} net={bs['net_pnl']:+.2f} DD={bs['max_drawdown_pct']:.2f}%",
                f"Deploy in Shadow Arena ({result['best_mode']}) first before Account A promotion.", result["created_at"],
            ),
        )
        if promote_shadow:
            sname = f"wf_{result['family'].replace('_v1', '')}_{iv}_{result['symbol'].lower()}_{result['best_mode'].lower()}"[:75]
            register_shadow_strategy(conn, name=sname, technique_name=f"WF {result['family']}@{iv} ({result['best_mode']})", params=result["params"], exec_mode=result["best_mode"])
    return int(cur.lastrowid or 0)


async def run_batch_backtest(
    symbols: list[str], *, interval: str = "1h", days: int = 90,
    discover: bool = False, promote_shadow: bool = False, db_path: Any = None, max_hold_hours: int | None = None,
    live_parity: bool = False,
) -> list[dict[str, Any]]:
    target_db = db_path if db_path is not None else get_settings().db_file
    fams = (WF_FAMILIES + DISCOVERY_FAMILIES) if discover else WF_FAMILIES
    results: list[dict[str, Any]] = []
    for sym in symbols:
        sym_u = sym.upper().strip()
        if not sym_u:
            continue
        candles = await fetch_historical_klines(sym_u, interval=interval, days=days)
        funding = await fetch_historical_funding(sym_u, days=days)
        if len(candles) < 220:
            continue
        for sname, _lbl, sparams in fams:
            res = run_walk_forward_backtest(sym_u, candles, strategy_name=sname, params=sparams, funding_rows=funding, interval=interval, max_hold_hours=max_hold_hours, live_parity=live_parity)
            with transaction(target_db) as conn:
                save_backtest_run(conn, res, promote_shadow=promote_shadow)
            results.append(res)
        del candles, funding
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Walk-Forward Historical Backtester & Discovery Lab")
    ap.add_argument("--symbols", default="BTCUSDT,ETHUSDT,SOLUSDT,XRPUSDT,DOGEUSDT")
    ap.add_argument("--interval", default="1h", choices=["1h", "4h", "1d"])
    ap.add_argument("--live-parity", action="store_true")
    ap.add_argument("--days", type=int, default=180)
    ap.add_argument("--discover", action="store_true")
    ap.add_argument("--promote", action="store_true")
    ap.add_argument("--max-hold-hours", type=int, default=0)
    args = ap.parse_args()
    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    res = asyncio.run(run_batch_backtest(syms, interval=args.interval, days=args.days, discover=args.discover, promote_shadow=args.promote, max_hold_hours=(args.max_hold_hours or None), live_parity=args.live_parity))
    ranked = sorted(res, key=lambda r: (r["passed"], (r["maker_oos"] if r["best_mode"] == "MAKER" else r["taker_oos"])["net_pnl"]), reverse=True)
    print(f"=== TOP {min(15, len(ranked))} ({args.interval}, {args.days}d, discover={args.discover}) ===")
    for r in ranked[:15]:
        bs = r["maker_oos"] if r["best_mode"] == "MAKER" else r["taker_oos"]
        print(f"{r['symbol']:9s} {r['strategy_name']:28s} {r['best_mode']:5s} pass={str(r['passed']):5s} n={bs['trades_tested']:3d} WR={bs['win_rate']*100:4.1f}% PF={bs['profit_factor']:5.2f} net={bs['net_pnl']:+7.2f} DD={bs['max_drawdown_pct']:4.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
