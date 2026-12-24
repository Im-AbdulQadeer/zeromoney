/* Zero Money Trading Terminal V2 — Helpers, Live Timers, Indicators & Push */
window.ZM = {
  initTheme() {
    const saved = localStorage.getItem("zm-theme") || "dark";
    document.documentElement.classList.toggle("light", saved === "light");
    return saved;
  },
  toggleTheme() {
    const isLight = document.documentElement.classList.toggle("light");
    localStorage.setItem("zm-theme", isLight ? "light" : "dark");
    return isLight ? "light" : "dark";
  },
  fmtNum(v, decimals = 2) {
    const n = Number(v);
    if (!Number.isFinite(n)) return "—";
    return n.toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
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
    return "Rs " + Math.round(n).toLocaleString("en-US");
  },
  fmtTime(iso) {
    if (!iso) return "—";
    try {
      const d = new Date(iso);
      return d.toLocaleString("en-PK", { timeZone: "Asia/Karachi", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
    } catch (_) { return iso; }
  },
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
  candleCountdown(tf = "1h", _tick = 0) {
    const map = { "1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400 };
    const stepSec = map[tf] || 3600;
    const nowSec = Math.floor(Date.now() / 1000);
    const rem = stepSec - (nowSec % stepSec);
    return this._fmtDuration(rem);
  },
  signalTimerLabel(sig, tick = 0) {
    if (!sig) return { text: "—", expired: false, forming: false };
    if (!sig.confirmed) {
      return {
        text: `${sig.timeframe || "15m"} candle closes in ${this.candleCountdown(sig.timeframe || "15m", tick)}`,
        expired: false,
        forming: true,
      };
    }
    const ms = new Date(sig.expires_at).getTime() - Date.now();
    if (!Number.isFinite(ms) || ms <= 0) {
      return { text: "Time expired — do not open this trade", expired: true, forming: false };
    }
    const action = sig.side === "LONG" ? "Buy" : "Sell";
    return { text: `${action} entry closes in ${this._fmtDuration(ms / 1000)}`, expired: false, forming: false };
  },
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
    const fMap = new Map(ef.map(x => [x.time, x.value]));
    const macd = [];
    for (const s of es) {
      const fv = fMap.get(s.time);
      if (fv !== undefined) macd.push({ time: s.time, value: fv - s.value });
    }
    if (macd.length < signal) return { macd, sig: [], hist: [] };
    const k = 2 / (signal + 1);
    let sum = 0;
    for (let i = 0; i < signal; i++) sum += macd[i].value;
    let prev = sum / signal;
    const sig = [{ time: macd[signal - 1].time, value: prev }];
    const hist = [{ time: macd[signal - 1].time, value: macd[signal - 1].value - prev, color: macd[signal - 1].value >= prev ? "rgba(16,185,129,0.55)" : "rgba(244,63,94,0.55)" }];
    for (let i = signal; i < macd.length; i++) {
      prev = macd[i].value * k + prev * (1 - k);
      const h = macd[i].value - prev;
      sig.push({ time: macd[i].time, value: prev });
      hist.push({ time: macd[i].time, value: h, color: h >= 0 ? "rgba(16,185,129,0.55)" : "rgba(244,63,94,0.55)" });
    }
    return { macd, sig, hist };
  },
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
    const sub = await reg.pushManager.subscribe({
      userVisibleOnly: true,
      applicationServerKey: this.b64ToUint8(public_key),
    });
    const save = await fetch("/api/push/subscribe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(sub.toJSON()),
    });
    if (!save.ok) throw new Error("Failed to save push subscription.");
    return true;
  },
  async logout() {
    await fetch("/api/auth/logout", { method: "POST" });
    window.location.href = "/login";
  },
};

if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/sw.js", { scope: "/" }).catch(() => {});
  });
}
ZM.initTheme();
