# Zero Money Trading Terminal V2 — AGENTS.md

Strict architectural, security, trading, and deployment rules for all steps.
Every contributor and AI coding session MUST follow these rules without exception.

## 1. Target Server & Strict 1 GB RAM Constraints
- Server: Azure VM `phase1-server` (`172.198.131.42`), Ubuntu 24.04, `B2ats_v2` (2 vCPU, **1 GB RAM**).
- Reverse proxy: Existing Caddy HTTPS proxy `https://172-198-131-42.sslip.io` -> `http://127.0.0.1:8000`. **NEVER modify Caddy.**
- Systemd services: `trading.service` and `trading-watch.service`.
- Forbidden on server: **NO Docker, NO Postgres, NO Redis, NO Node.js runtime.**
- Public GitHub repo: `https://github.com/Im-AbdulQadeer/zeromoney`.
  - **NEVER** commit or include in any ZIP: `.env`, `*.db*`, `data/*.json`, `*.pem`, `*.key`, `backups/*` (except `.gitkeep`), or any real secrets.
  - Note: `app/static/manifest.json` (Step 12 PWA manifest) IS allowed; only `data/*.json` is blocked.

## 2. Lightweight Stack & UI Architecture
- Backend: Python 3.12 + FastAPI (`docs_url=None, redoc_url=None, openapi_url=None`) + Uvicorn (**1 worker**) + SQLite (**WAL mode**, `cache_size=-4000`, `busy_timeout=5000`, `foreign_keys=ON`, `synchronous=NORMAL`) + `asyncio`.
- Frontend: Modern **2026 minimal fintech UI** (Linear / TradingView / Binance-Pro aesthetic — NOT retro 1990s).
  - Jinja2 + Tailwind CSS (CDN) + Alpine.js + Lucide Icons + TradingView Lightweight Charts (CDN) + Inter & JetBrains Mono (`tabular-nums`).
  - Deep obsidian dark theme + smooth Light mode toggle, crisp 1px glass borders, collapsible left icon sidebar, mobile bottom nav, PWA + free browser Web Push (VAPID).
- Brand assets: `app/static/img/logo-icon.png`, `logo-wordmark.png`, `logo-banner.png`.
- Mode: **Paper trading ONLY** — live Binance Futures public prices, zero API keys, zero real orders.

## 3. Dual Strictly Isolated Accounts
- **Account A (`1,000 USDT`)**: AI training, active practice & experience lab.
  - Daily loss limit: **3% (`30 USDT`)**, max open trades: **4**.
  - Accepts: `STRONG` and `PRACTICE` signals.
- **Account B (`10 USDT`)**: Personal follow account.
  - Max open trades: **3**.
  - Daily loss limit: **`1 USDT`**.
  - Strict fee-aware sizing.
  - Accepts: **ONLY `STRONG` signals** approved by Account A's Knowledge Vault.
- State, equity, risk counters, trade history, and resets MUST remain strictly isolated between A and B.

## 4. Market Universe, Live Feed & Filtering
- Scan 700+ Binance USDT-M Perpetual contracts via one combined WebSocket (`wss://fstream.binance.com/ws/!miniTicker@arr`, 45s batched SQLite flushes, exponential reconnect 2s->60s, bounded LRU+TTL klines cache max 120 entries).
- `ENABLE_LIVE_FEEDS` env flag (default `true` in production, `0` in offline tests).
- Strict exact `baseAsset` & contract metadata filtering (NO blind substring matches like `EUR` inside `NEUR`):
  - Require `quoteAsset == "USDT"`, `contractType == "PERPETUAL"`, `status == "TRADING"`, `underlyingType == "COIN"`.
  - Exclude commodities/metals/forex/equity bases, stablecoins, newly listed pairs (<30 days), and thin liquidity (<`5,000,000 USDT` 24h volume).
- Free USD->PKR converter (`open.er-api.com` -> `api.exchangerate-api.com` fallback, validated `[100, 1000]`, refreshed every 6h).

## 5. Strategy Upgrade (Fixing V1 Losses)
- Multi-timeframe trend + momentum alignment.
- ADX / EMA regime and chop filter (skip ranging/choppy markets).
- Time Machine historical replay pre-check before entry.
- Mandatory Stop-Loss on every trade.
- Profit Lock: partial close + break-even Stop-Loss lock.
- ATR Trailing Stop to capture winners without giving back gains.
- Consecutive-loss cooldown to halt tilt/drawdown spirals.

## 6. Continuous Shadow Arena & Knowledge Vault
- Daily AI-invented strategies trade live in the isolated **Shadow Arena** without touching Account A or Account B.
- Winning Shadow Arena strategies auto-promote to **Account A**.
- Proven Account A patterns graduate **read-only** into the **Knowledge Vault** to approve `STRONG` signals for **Account B**.

## 7. AI Company Hierarchy (Sequential Low-RAM Execution)
Execute agents sequentially to stay safely inside 1 GB RAM:
- **Boss (Owner)**
- **Governance**: Meta-Supervisor / Internal Auditor / **CRO (hard veto)**
- **Executive**: CEO / COO
- **Specialized Agents (20+)**:
  Market Analyst, Research, Algorithm Reader, Analyst, Strategies Maker, Techniques Maker,
  Plan, Signal Maker, Finance, Trade Opener, Profit Maker, Loss Stopper, Trade Closer,
  Trade Visualizer, Performance Analyzer, Growth, Report Maker, Issues Researcher,
  Solution Maker, Issues Fixer.

## 8. Free-of-Cost AI Brain Router
- HTTP-only failover order:
  1. Groq (free tier)
  2. Google Gemini (free tier)
  3. OpenRouter (`:free` models)
  4. Deterministic Python fallback (always available offline)
- Redact secrets/keys/tokens from all prompts, logs, and errors.

## 9. Strict Server-Side Role Separation & Auth Security (Viewer vs Owner)
- Auth: stdlib `hashlib.scrypt` (`n=2**14, r=8, p=1`, random 16-byte salt, serialized semaphore for 1 GB RAM safety), opaque `secrets.token_urlsafe(32)` cookies with ONLY SHA-256 digests stored in `sessions.token_hash`, bounded LRU brute-force limiter (max 1,000 IPs, 5 failures -> 15 min lockout), redacted `audit_logs`.
- **Public Viewer** (strict 1-device login lock, read-only, `/api/auth/login`):
  - Allowed: balances (USDT & PKR), coins, prices, chart, trades, PnL, signals, **score integer ONLY**, reports, upcoming, about.
- **Owner ONLY** (hidden `/ctrl-<ADMIN_SLUG>/api/login`, min 8-char constant-time slug check; NEVER leaked in Viewer JSON, HTML, JS, or headers; `require_owner` returns 404 to Viewers; `/admin`, `/admin/login`, `/api/admin` return 404):
  - Strategy names, techniques, rules, score formula, Knowledge Vault, Research, Shadow Arena,
    Time Machine details, AI Company HQ, and hidden Admin Panel (`/ctrl-<ADMIN_SLUG>/` with
    login devices, audit log, viewer CRUD, Reset A / B / Both, 14-day auto backups + laptop download + restore).

## 10. Reports, Notifications & About Credit
- Daily midnight **12:00 AM PKT** (`Asia/Karachi`) dual-account report: profit/loss, W/L, best trade & worst trade + reason.
- Browser Web Push notifications (VAPID): profit green / loss red.
- About page credit: **ONLY** `Abdul Qadeer`, `Founder & Developer`, `work.abdul.qadeer@gmail.com`, `abdulqadeer.me`. **NO team section.**

## 11. Packaging & Safe Deployment Contract
- Deliver each step as `trading-stepXX.zip` containing a top-level `trading/` directory.
- Deploy flow:
  1. `scp trading-stepXX.zip` to `~/`
  2. `cd ~ && unzip -o trading-stepXX.zip && cd trading && bash update.sh`
- `update.sh` MUST:
  1. Create/activate `.venv` and install missing pip deps quietly (`--no-cache-dir --prefer-binary`) from `requirements.txt`.
  2. Run `py_compile` on all Python files in `app/` and `tests/`.
  3. Run `pytest -q`.
  4. ONLY if ALL checks pass, restart `trading.service` (if installed & active) and verify `http://127.0.0.1:8000/health` returns HTTP 200.
  5. If any check fails, exit non-zero and DO NOT restart (leave previous live version untouched).
  6. Handle first-time install cleanly when `trading.service` does not exist yet.
