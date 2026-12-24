/* ==========================================================================
   Zero Money Trading Terminal V2 — Step 20 runtime
   Helpers · theme engine · live ticker store · Alpine directives · command
   palette · spatial micro-interactions · indicators · push · PWA.
   ========================================================================== */

/* ---------- Tailwind (CDN) theme bridge: semantic colours follow the CSS tokens ---------- */
if (window.tailwind) {
  window.tailwind.config = {
    theme: {
      extend: {
        fontFamily: {
          sans: ["Inter", "system-ui", "sans-serif"],
          mono: ["JetBrains Mono", "ui-monospace", "monospace"],
          display: ["Space Grotesk", "Inter", "sans-serif"],
        },
        colors: {
          profit: "rgb(var(--c-profit) / <alpha-value>)",
          loss: "rgb(var(--c-loss) / <alpha-value>)",
          gold: "rgb(var(--c-gold) / <alpha-value>)",
          ice: "rgb(var(--c-ice) / <alpha-value>)",
        },
      },
    },
  };
}

window.ZM = {
  /* ---------- Theme ---------- */
  initTheme() {
    const saved = localStorage.getItem("zm-theme") || "dark";
    document.documentElement.classList.toggle("light", saved === "light");
    this._meta();
    return saved;
  },
  _meta() {
    const light = document.documentElement.classList.contains("light");
    let m = document.querySelector('meta[name="theme-color"]');
    if (m) m.setAttribute("content", light ? "#e9ecf3" : "#04050a");
  },
  toggleTheme(evt) {
    const apply = () => {
      const light = document.documentElement.classList.toggle("light");
      localStorage.setItem("zm-theme", light ? "light" : "dark");
      ZM._meta();
      window.dispatchEvent(new CustomEvent("zm-theme", { detail: light ? "light" : "dark" }));
    };
    const reduce = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!document.startViewTransition || reduce) { apply(); return; }
    const x = evt && evt.clientX != null ? evt.clientX : window.innerWidth - 40;
    const y = evt && evt.clientY != null ? evt.clientY : 30;
    const r = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
    const t = document.startViewTransition(apply);
    t.ready.then(() => {
      document.documentElement.animate(
        { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${r}px at ${x}px ${y}px)`] },
        { duration: 650, easing: "cubic-bezier(0.22, 0.9, 0.24, 1)", pseudoElement: "::view-transition-new(root)" }
      );
    }).catch(() => {});
  },

  /* ---------- Formatting ---------- */
  fmtNum(v, decimals = 2) {
    const n = Number(v);
    if (v === null || v === undefined || !Number.isFinite(n)) return "—";
    return n.toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
  },
  fmtSigned(v, decimals = 2) {
    const n = Number(v);
    if (v === null || v === undefined || !Number.isFinite(n)) return "—";
    return (n >= 0 ? "+" : "−") + Math.abs(n).toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
  },
  fmtPct(v, decimals = 2) {
    const n = Number(v);
    if (v === null || v === undefined || !Number.isFinite(n)) return "—";
    return this.fmtSigned(n, decimals) + "%";
  },
  fmtPrice(v) {
    const n = Number(v);
    if (!Number.isFinite(n) || n <= 0) return "—";
    if (n >= 1000) return n.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
    if (n >= 1) return n.toLocaleString("en-US", { minimumFractionDigits: 3, maximumFractionDigits: 4 });
    return n.toLocaleString("en-US", { minimumFractionDigits: 4, maximumFractionDigits: 6 });
  },
  fmtVol(v) {
    const n = Number(v);
    if (!Number.isFinite(n)) return "—";
    if (n >= 1e9) return "$" + (n / 1e9).toFixed(2) + "B";
    if (n >= 1e6) return "$" + (n / 1e6).toFixed(1) + "M";
    if (n >= 1e3) return "$" + (n / 1e3).toFixed(0) + "K";
    return "$" + n.toFixed(0);
  },
  fmtPkr(v) {
    const n = Number(v);
    if (!Number.isFinite(n)) return "—";
    return (n < 0 ? "−Rs " : "Rs ") + Math.abs(Math.round(n)).toLocaleString("en-US");
  },
  fmtTime(iso) {
    if (!iso) return "—";
    try {
      const d = new Date(iso);
      return d.toLocaleString("en-PK", { timeZone: "Asia/Karachi", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
    } catch (_) { return iso; }
  },
  clock() {
    try { return new Date().toLocaleTimeString("en-GB", { timeZone: "Asia/Karachi", hour12: false }); } catch (_) { return ""; }
  },
  rgb(name, a) {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim().split(/\s+/).join(",");
    return a === undefined ? `rgb(${v})` : `rgba(${v},${a})`;
  },
  cls(v) { const n = Number(v); return n > 0 ? "up" : (n < 0 ? "down" : ""); },
  base(sym) { return String(sym || "").replace(/USDT$|USDC$|BUSD$/, ""); },
  initials(sym) { return this.base(sym).slice(0, 4); },
  ringDash(score) { const s = Math.max(0, Math.min(100, Number(score) || 0)); return (s * 1.0053).toFixed(2) + " 101"; },
  pct(a, b) { const x = Number(a), y = Number(b); if (!Number.isFinite(x) || !Number.isFinite(y) || y <= 0) return 0; return Math.max(0, Math.min(100, (x / y) * 100)); },
  /* Where the live price sits between Stop-Loss (0%) and TP1 (100%) */
  railPos(t) {
    const sl = Number(t.stop_loss), tp = Number(t.tp1), en = Number(t.entry_price);
    const px = Number(t.live_price) > 0 ? Number(t.live_price) : en;
    const d = tp - sl;
    if (!Number.isFinite(d) || d === 0) return { p: 50, e: 50 };
    const f = (v) => Math.max(2, Math.min(98, ((v - sl) / d) * 100));
    return { p: f(px), e: f(en) };
  },

  /* ---------- Durations / timers ---------- */
  _fmtDuration(sec) {
    const s = Math.max(0, Math.floor(sec));
    const d = Math.floor(s / 86400);
    const h = Math.floor((s % 86400) / 3600);
    const m = Math.floor((s % 3600) / 60);
    const r = s % 60;
    if (d > 0) return `${d}d ${h}h`;
    if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m`;
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  },
  countdown(targetIso, _tick = 0) {
    if (!targetIso) return "—";
    const ms = new Date(targetIso).getTime() - Date.now();
    if (!Number.isFinite(ms)) return "—";
    if (ms <= 0) return "Expired";
    return this._fmtDuration(ms / 1000);
  },
  elapsedAgo(startIso, _tick = 0) {
    if (!startIso) return "—";
    const ms = Date.now() - new Date(startIso).getTime();
    if (!Number.isFinite(ms) || ms < 0) return "00:00 ago";
    return this._fmtDuration(ms / 1000) + " ago";
  },
  tfSeconds(tf) { return ({ "1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400 })[tf] || 3600; },
  candleCountdown(tf = "1h", _tick = 0) {
    const stepSec = this.tfSeconds(tf);
    const nowSec = Math.floor(Date.now() / 1000);
    return this._fmtDuration(stepSec - (nowSec % stepSec));
  },
  candleProgress(tf = "1h", _tick = 0) {
    const stepSec = this.tfSeconds(tf);
    const nowSec = Math.floor(Date.now() / 1000);
    return ((nowSec % stepSec) / stepSec) * 100;
  },
  signalTimerLabel(sig, tick = 0) {
    if (!sig) return { text: "—", expired: false, forming: false };
    if (!sig.confirmed) {
      return { text: `${sig.timeframe || "15m"} candle closes in ${this.candleCountdown(sig.timeframe || "15m", tick)}`, expired: false, forming: true };
    }
    const ms = new Date(sig.expires_at).getTime() - Date.now();
    if (!Number.isFinite(ms) || ms <= 0) return { text: "Time expired — do not open this trade", expired: true, forming: false };
    const action = sig.side === "LONG" ? "Buy" : "Sell";
    return { text: `${action} entry closes in ${this._fmtDuration(ms / 1000)}`, expired: false, forming: false };
  },

  /* ---------- Network ---------- */
  async get(url, opts = {}) {
    try {
      const r = await fetch(url, { credentials: "same-origin", headers: { Accept: "application/json" } });
      if (r.status === 401 && !opts.noRedirect) { window.location.href = "/login"; return null; }
      if (!r.ok) return null;
      return await r.json();
    } catch (_) { return null; }
  },
  async send(url, method = "POST", body = null) {
    try {
      const init = { method, credentials: "same-origin", headers: {} };
      if (body !== null) { init.headers["Content-Type"] = "application/json"; init.body = JSON.stringify(body); }
      const r = await fetch(url, init);
      const data = await r.json().catch(() => ({}));
      return { ok: r.ok, status: r.status, data };
    } catch (_) { return { ok: false, status: 0, data: {} }; }
  },
  /* Visibility-aware polling: zero traffic while the tab is hidden (1 GB server friendly). */
  poll(fn, ms) {
    const id = setInterval(() => { if (!document.hidden) fn(); }, ms);
    const onVis = () => { if (!document.hidden) fn(); };
    document.addEventListener("visibilitychange", onVis);
    return () => { clearInterval(id); document.removeEventListener("visibilitychange", onVis); };
  },

  /* ---------- Toasts / clipboard ---------- */
  toast(msg, kind = "ok") {
    let box = document.querySelector(".toasts");
    if (!box) { box = document.createElement("div"); box.className = "toasts"; document.body.appendChild(box); }
    const el = document.createElement("div");
    el.className = "toast " + kind;
    const dot = document.createElement("span");
    dot.className = "pulse " + (kind === "err" ? "bad" : (kind === "warn" ? "warn" : ""));
    const txt = document.createElement("span");
    txt.textContent = msg;
    el.append(dot, txt);
    box.appendChild(el);
    setTimeout(() => { el.classList.add("out"); setTimeout(() => el.remove(), 320); }, 3200);
  },
  async copy(text) {
    try { await navigator.clipboard.writeText(text); this.toast("Copied to clipboard"); return true; }
    catch (_) { this.toast("Copy failed", "err"); return false; }
  },

  /* ---------- Indicators (client side) ---------- */
  calcEMA(candles, period) {
    if (!candles || candles.length < period) return [];
    const k = 2 / (period + 1);
    let sum = 0;
    for (let i = 0; i < period; i++) sum += candles[i].close;
    let prev = sum / period;
    const out = [{ time: Math.floor(candles[period - 1].open_time / 1000), value: prev }];
    for (let i = period; i < candles.length; i++) {
      prev = candles[i].close * k + prev * (1 - k);
      out.push({ time: Math.floor(candles[i].open_time / 1000), value: prev });
    }
    return out;
  },
  calcRSI(candles, period = 14) {
    if (!candles || candles.length < period + 2) return [];
    let gains = 0, losses = 0;
    for (let i = 1; i <= period; i++) {
      const diff = candles[i].close - candles[i - 1].close;
      if (diff >= 0) gains += diff; else losses -= diff;
    }
    let avgG = gains / period, avgL = losses / period;
    const out = [];
    const pushRsi = (idx) => {
      const rs = avgL === 0 ? 100 : avgG / avgL;
      const val = avgL === 0 ? 100 : 100 - 100 / (1 + rs);
      out.push({ time: Math.floor(candles[idx].open_time / 1000), value: Number(val.toFixed(2)) });
    };
    pushRsi(period);
    for (let i = period + 1; i < candles.length; i++) {
      const diff = candles[i].close - candles[i - 1].close;
      avgG = (avgG * (period - 1) + (diff > 0 ? diff : 0)) / period;
      avgL = (avgL * (period - 1) + (diff < 0 ? -diff : 0)) / period;
      pushRsi(i);
    }
    return out;
  },
  calcMACD(candles, fast = 12, slow = 26, signal = 9) {
    const ef = this.calcEMA(candles, fast);
    const es = this.calcEMA(candles, slow);
    if (!ef.length || !es.length) return { macd: [], sig: [], hist: [] };
    const fMap = new Map(ef.map((x) => [x.time, x.value]));
    const macd = [];
    for (const s of es) {
      const fv = fMap.get(s.time);
      if (fv !== undefined) macd.push({ time: s.time, value: fv - s.value });
    }
    if (macd.length < signal) return { macd, sig: [], hist: [] };
    const up = "rgba(0,230,118,0.55)", dn = "rgba(255,56,92,0.55)";
    const k = 2 / (signal + 1);
    let sum = 0;
    for (let i = 0; i < signal; i++) sum += macd[i].value;
    let prev = sum / signal;
    const sig = [{ time: macd[signal - 1].time, value: prev }];
    const hist = [{ time: macd[signal - 1].time, value: macd[signal - 1].value - prev, color: macd[signal - 1].value >= prev ? up : dn }];
    for (let i = signal; i < macd.length; i++) {
      prev = macd[i].value * k + prev * (1 - k);
      const h = macd[i].value - prev;
      sig.push({ time: macd[i].time, value: prev });
      hist.push({ time: macd[i].time, value: h, color: h >= 0 ? up : dn });
    }
    return { macd, sig, hist };
  },

  /* ---------- Push + auth ---------- */
  b64ToUint8(b64) {
    const pad = "=".repeat((4 - (b64.length % 4)) % 4);
    const raw = atob((b64 + pad).replace(/-/g, "+").replace(/_/g, "/"));
    const arr = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) arr[i] = raw.charCodeAt(i);
    return arr;
  },
  async enablePush() {
    if (!("serviceWorker" in navigator) || !("PushManager" in window)) {
      throw new Error("Push notifications are not supported on this browser.");
    }
    const perm = await Notification.requestPermission();
    if (perm !== "granted") throw new Error("Notification permission denied.");
    const reg = await navigator.serviceWorker.register("/sw.js", { scope: "/" });
    await navigator.serviceWorker.ready;
    const keyResp = await fetch("/api/push/public-key");
    if (!keyResp.ok) throw new Error("Could not fetch push key.");
    const { public_key } = await keyResp.json();
    const sub = await reg.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: this.b64ToUint8(public_key) });
    const save = await fetch("/api/push/subscribe", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(sub.toJSON()) });
    if (!save.ok) throw new Error("Failed to save push subscription.");
    return true;
  },
  async logout() {
    try { await fetch("/api/auth/logout", { method: "POST" }); } catch (_) {}
    window.location.href = "/login";
  },
};

/* ---------- App shell state (sidebar, dock, palette, live status) ---------- */
window.shellState = function () {
  return {
    rail: localStorage.getItem("zm-rail") !== "mini",
    theme: localStorage.getItem("zm-theme") || "dark",
    moreOpen: false, palette: false, q: "", sel: 0, coins: null,
    unread: 0, badge: "0",
    mkt: { ws_connected: false, eligible_coins: 0, total_coins: 0, loaded: false },
    init() {
      window.addEventListener("zm-theme", (e) => { this.theme = e.detail; });
      window.addEventListener("keydown", (e) => {
        const typing = /^(INPUT|TEXTAREA|SELECT)$/.test((e.target && e.target.tagName) || "");
        if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); this.togglePalette(); }
        else if (e.key === "/" && !typing && window.ZM_CTX && window.ZM_CTX.auth) { e.preventDefault(); this.openPalette(); }
        else if (e.key === "Escape") { this.palette = false; this.moreOpen = false; }
      });
      this.$watch("q", () => { this.sel = 0; });
      if (window.ZM_CTX && window.ZM_CTX.auth) {
        this.refreshUnread(); this.refreshMarket();
        ZM.poll(() => this.refreshUnread(), 25000);
        ZM.poll(() => this.refreshMarket(), 20000);
      }
    },
    toggleRail() { this.rail = !this.rail; localStorage.setItem("zm-rail", this.rail ? "open" : "mini"); },
    toggleTheme(e) { ZM.toggleTheme(e); },
    async refreshUnread() {
      const d = await ZM.get("/api/notifications?limit=1", { noRedirect: true });
      if (d) { this.unread = d.unread_count || 0; this.badge = d.badge || String(this.unread); }
    },
    async refreshMarket() {
      const d = await ZM.get("/api/market/status", { noRedirect: true });
      if (d) this.mkt = Object.assign({ loaded: true }, d);
    },
    togglePalette() { this.palette ? (this.palette = false) : this.openPalette(); },
    async openPalette() {
      if (!window.ZM_CTX || !window.ZM_CTX.auth) return;
      this.palette = true; this.q = ""; this.sel = 0;
      this.$nextTick(() => { const el = document.getElementById("pal-input"); if (el) el.focus(); });
      if (!this.coins) { const d = await ZM.get("/api/coins?limit=800", { noRedirect: true }); this.coins = (d && d.coins) || []; }
    },
    get results() {
      const q = this.q.trim();
      const ql = q.toLowerCase(), qu = q.toUpperCase();
      const pages = (window.ZM_PAGES || []).filter((p) => !q || p.t.toLowerCase().includes(ql)).map((p) => ({ kind: "page", t: p.t, u: p.u, i: p.i }));
      let coins = [];
      if (this.coins) {
        const src = qu ? this.coins.filter((c) => c.symbol.includes(qu)) : this.coins.filter((c) => c.is_eligible).slice(0, 5);
        coins = src.slice(0, 8).map((c) => ({ kind: "coin", t: c.symbol, u: "/coin/" + c.symbol, price: c.last_price, chg: c.change_24h_pct }));
      }
      return [...pages, ...coins];
    },
    palKey(e) {
      const n = this.results.length;
      if (!n) return;
      if (e.key === "ArrowDown") { e.preventDefault(); this.sel = (this.sel + 1) % n; this.keepVisible(); }
      else if (e.key === "ArrowUp") { e.preventDefault(); this.sel = (this.sel - 1 + n) % n; this.keepVisible(); }
      else if (e.key === "Enter") { e.preventDefault(); const r = this.results[this.sel]; if (r) window.location.href = r.u; }
    },
    keepVisible() { this.$nextTick(() => { const el = document.querySelector(".pal-row.on"); if (el) el.scrollIntoView({ block: "nearest" }); }); },
  };
};

/* ---------- Alpine extensions ---------- */
document.addEventListener("alpine:init", () => {
  /* One global 1-second heartbeat. Any expression that reads $store.now.t re-evaluates every second. */
  Alpine.store("now", { t: 0 });
  setInterval(() => { Alpine.store("now").t++; }, 1000);

  /* x-tick:price="expr" — formats, tweens and flashes green/red whenever a live number changes. */
  const FMT = {
    price: (n) => ZM.fmtPrice(n),
    usd: (n) => "$" + ZM.fmtNum(n, 2),
    usd4: (n) => "$" + ZM.fmtNum(n, 4),
    pnl: (n) => ZM.fmtSigned(n, 2),
    pnl3: (n) => ZM.fmtSigned(n, 3),
    pnl4: (n) => ZM.fmtSigned(n, 4),
    pct: (n) => ZM.fmtPct(n, 2),
    int: (n) => String(Math.round(n)),
    num2: (n) => ZM.fmtNum(n, 2),
  };
  Alpine.directive("tick", (el, { value, modifiers, expression }, { effect, evaluateLater }) => {
    const fmt = FMT[value || "price"] || FMT.price;
    const get = evaluateLater(expression);
    const tween = modifiers.includes("tween");
    const reduce = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
    let prev = null, raf = 0;
    effect(() => {
      get((v) => {
        const n = Number(v);
        if (v === null || v === undefined || v === "" || !Number.isFinite(n)) { el.textContent = "—"; prev = null; return; }
        if (prev !== null && n !== prev) {
          el.classList.remove("flash-up", "flash-down");
          void el.offsetWidth;
          el.classList.add(n > prev ? "flash-up" : "flash-down");
        }
        cancelAnimationFrame(raf);
        if (tween && prev !== null && n !== prev && !reduce) {
          const from = prev, t0 = performance.now(), dur = 700;
          const step = (now) => {
            const p = Math.min(1, (now - t0) / dur), e = 1 - Math.pow(1 - p, 3);
            el.textContent = fmt(from + (n - from) * e);
            if (p < 1) raf = requestAnimationFrame(step);
          };
          raf = requestAnimationFrame(step);
        } else {
          el.textContent = fmt(n);
        }
        prev = n;
      });
    });
  });
});

/* ---------- Spatial micro-interactions (cursor spotlight + gentle 3D tilt) ---------- */
(function () {
  const fine = window.matchMedia && matchMedia("(hover: hover) and (pointer: fine)").matches;
  if (!fine) return;
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  document.addEventListener("pointermove", (e) => {
    const s = e.target && e.target.closest ? e.target.closest(".spot") : null;
    if (!s) return;
    if (!s._si) { s._si = 1; const i = document.createElement("i"); i.className = "spot-i"; s.prepend(i); }
    const r = s.getBoundingClientRect();
    s.style.setProperty("--mx", e.clientX - r.left + "px");
    s.style.setProperty("--my", e.clientY - r.top + "px");
    if (!reduce && s.classList.contains("tilt")) {
      s.style.setProperty("--ry", ((e.clientX - r.left) / r.width - 0.5) * 5 + "deg");
      s.style.setProperty("--rx", (0.5 - (e.clientY - r.top) / r.height) * 5 + "deg");
      s.classList.add("is-tilting");
    }
  }, { passive: true });
  document.addEventListener("pointerout", (e) => {
    const s = e.target && e.target.closest ? e.target.closest(".tilt") : null;
    if (s && !s.contains(e.relatedTarget)) { s.style.setProperty("--rx", "0deg"); s.style.setProperty("--ry", "0deg"); s.classList.remove("is-tilting"); }
  });
})();

/* ---------- Lucide icons: hydrate now + whenever Alpine renders new <i data-lucide> ---------- */
(function () {
  let t;
  const run = () => { if (window.lucide && document.querySelector("i[data-lucide]")) window.lucide.createIcons(); };
  const sched = () => { clearTimeout(t); t = setTimeout(run, 40); };
  document.addEventListener("DOMContentLoaded", () => {
    run();
    new MutationObserver(sched).observe(document.body, { childList: true, subtree: true });
  });
})();

/* ---------- PWA ---------- */
if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/sw.js", { scope: "/" }).catch(() => {});
  });
}
ZM.initTheme();
