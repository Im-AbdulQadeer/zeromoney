"""Zero-cost HTTP-only Multi-Provider LLM Router (1 GB RAM safe, zero SDK bloat).

Failover chain (Dec 2026 verified free-tier models, overridable via env):
  1. Groq Free Tier       (openai/gpt-oss-20b, safe cap 80 req/day)
  2. Google Gemini Free   (gemini-3.5-flash-lite, safe cap 80 req/day)
  3. OpenRouter :free     (openrouter/free, safe cap 40 req/day)
  4. Deterministic Python fallback (always succeeds offline, $0 cost)

Privacy: Strict secret redaction strips keys, emails, tokens, and hidden admin
paths before ANY outbound HTTP call.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx

from app.core.config import Settings, get_settings
from app.core.database import get_connection, transaction

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL_TMPL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

DEFAULT_MODELS: dict[str, str] = {
    "groq": "openai/gpt-oss-20b",
    "gemini": "gemini-helium",
    "openrouter": "openrouter/free",
}

DAILY_CAPS: dict[str, int] = {
    "groq": 80,
    "gemini": 18,
    "openrouter": 40,
}

HTTP_TIMEOUT_SECONDS = 35.0
COOLDOWN_SECONDS = 15 * 60
MAX_FAILURES_BEFORE_COOLDOWN = 3

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_KEY_TOKEN_RE = re.compile(
    r"\b(?:gsk|sk|AIza|xai|ghp|hf)_[A-Za-z0-9_\-]{12,}\b|\bsk-[A-Za-z0-9_\-]{16,}\b|\bAIza[0-9A-Za-z_\-]{20,}\b|\bAQ\.[A-Za-z0-9_\-\.]{20,}\b"
)
_CTRL_PATH_RE = re.compile(r"/ctrl-[A-Za-z0-9_\-]+", re.IGNORECASE)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=\-]{8,}")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]*")
_PEM_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)")
_KV_PASSWORD_RE = re.compile(r"(?i)\b([A-Za-z0-9_\-]*(?:password|passwd|passphrase|pwd|pass|authorization))\s*[:=]\s*(?:\"[^\"\n]*\"|'[^'\n]*'|[^\n,;]+)")
_KV_SECRET_RE = re.compile(r"(?i)\b([A-Za-z0-9_\-]*(?:secret|p256dh|api[_-]?key|apikey|token|admin_slug|vapid_private|private_key|auth|cookie|session(?:id)?)(?:_key|_token|_secret)?)\s*[:=]\s*(?:\"[^\"\n]*\"|'[^'\n]*'|[^\s,;'\"]+)")
_LONG_HEX_RE = re.compile(r"\b[0-9a-fA-F]{32,}\b")
_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def _today_utc() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def redact_secrets(text: str, settings: Settings | None = None) -> str:
    """Strip emails, API keys, passwords, admin paths, hex hashes, and configured secrets."""
    if not text:
        return ""
    out = str(text)
    if settings is not None:
        for val in (
            settings.secret_key,
            settings.admin_slug,
            settings.owner_password,
            settings.owner_email,
            settings.groq_api_key,
            settings.gemini_api_key,
            settings.openrouter_api_key,
        ):
            if val and len(val) >= 6:
                out = out.replace(val, "[REDACTED]")
    out = _PEM_RE.sub("[PRIVATE_KEY]", out)
    out = _JWT_RE.sub("[JWT]", out)
    out = _BEARER_RE.sub("Bearer [REDACTED]", out)
    out = _EMAIL_RE.sub("[EMAIL]", out)
    out = _KEY_TOKEN_RE.sub("[KEY]", out)
    out = _CTRL_PATH_RE.sub("/ctrl-[REDACTED]", out)
    out = _KV_PASSWORD_RE.sub(lambda m: f"{m.group(1)}=[REDACTED]", out)
    out = _KV_SECRET_RE.sub(lambda m: f"{m.group(1)}=[REDACTED]", out)
    out = _LONG_HEX_RE.sub("[HEX]", out)
    return out


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from raw LLM output (handles markdown fences)."""
    if not raw_text or not isinstance(raw_text, str):
        return None
    stripped = raw_text.strip()

    candidates: list[str] = [stripped]
    for match in _FENCE_RE.finditer(stripped):
        candidates.insert(0, match.group(1).strip())

    start = stripped.find("{")
    end = stripped.rfind("}")
    if 0 <= start < end:
        candidates.append(stripped[start : end + 1])

    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            continue
    return None


class FreeLLMRouter:
    """Async failover router across Groq -> Gemini -> OpenRouter -> deterministic fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings_override = settings
        self._transport = transport
        self._lock = threading.Lock()
        self._consec_failures: dict[str, int] = {"groq": 0, "gemini": 0, "openrouter": 0}
        self._cooldown_until: dict[str, float] = {"groq": 0.0, "gemini": 0.0, "openrouter": 0.0}

    def _cfg(self) -> Settings:
        return self._settings_override if self._settings_override is not None else get_settings()

    def _api_key(self, provider: str, cfg: Settings) -> str:
        if provider == "groq":
            return cfg.groq_api_key
        if provider == "gemini":
            return cfg.gemini_api_key
        if provider == "openrouter":
            return cfg.openrouter_api_key
        return ""

    def _model_name(self, provider: str) -> str:
        env_key = f"{provider.upper()}_MODEL"
        override = os.getenv(env_key, "").strip()
        return override if override else DEFAULT_MODELS[provider]

    def _is_cooled_down(self, provider: str) -> bool:
        with self._lock:
            return time.monotonic() < self._cooldown_until.get(provider, 0.0)

    def _record_success(self, provider: str) -> None:
        with self._lock:
            self._consec_failures[provider] = 0
            self._cooldown_until[provider] = 0.0

    def _record_failure(self, provider: str, *, force_cooldown: bool = False) -> None:
        with self._lock:
            cnt = self._consec_failures.get(provider, 0) + 1
            self._consec_failures[provider] = cnt
            if force_cooldown or cnt >= MAX_FAILURES_BEFORE_COOLDOWN:
                self._cooldown_until[provider] = time.monotonic() + COOLDOWN_SECONDS
                self._consec_failures[provider] = 0

    def _get_used_today(self, db_path: Path, provider: str, usage_date: str) -> int:
        if not db_path.is_file():
            return 0
        with get_connection(db_path, ensure_wal=False) as conn:
            row = conn.execute(
                "SELECT MAX(0, requests - failures) AS requests FROM llm_usage WHERE usage_date = ? AND provider = ? LIMIT 1;",
                (usage_date, provider),
            ).fetchone()
        return int(row["requests"]) if row is not None else 0

    def _increment_usage(self, db_path: Path, provider: str, usage_date: str, *, failed: bool) -> None:
        if not db_path.is_file():
            return
        with transaction(db_path) as conn:
            conn.execute(
                """
                INSERT INTO llm_usage (usage_date, provider, requests, failures)
                VALUES (?, ?, 1, ?)
                ON CONFLICT(usage_date, provider) DO UPDATE SET
                    requests = requests + 1,
                    failures = failures + excluded.failures;
                """,
                (usage_date, provider, 1 if failed else 0),
            )

    async def _call_provider(
        self,
        client: httpx.AsyncClient,
        provider: str,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
    ) -> tuple[str | None, int]:
        """Return (raw_text, http_status) from one provider."""
        if provider in {"groq", "openrouter"}:
            url = GROQ_URL if provider == "groq" else OPENROUTER_URL
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            if provider == "openrouter":
                headers["HTTP-Referer"] = "https://172-198-131-42.sslip.io"
                headers["X-Title"] = "Zero Money Terminal V2"
            body = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.2,
                "max_tokens": max_tokens,
            }
            resp = await client.post(url, headers=headers, json=body)
            if resp.status_code != 200:
                return None, resp.status_code
            data = resp.json()
            choices = data.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                return None, 200
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            return (content if isinstance(content, str) else None), 200

        if provider == "gemini":
            url = GEMINI_URL_TMPL.format(model=model)
            headers = {
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
            }
            body = {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": 0.2,
                    "maxOutputTokens": max(max_tokens, 1500),
                    "thinkingConfig": {"thinkingLevel": "MEDIUM"},
                    "responseMimeType": "application/json",
                },
            }
            resp = await client.post(url, headers=headers, json=body)
            if resp.status_code != 200:
                return None, resp.status_code
            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                return None, 200
            parts = ((candidates[0].get("content") or {}).get("parts")) or []
            text_chunks = [p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought") and isinstance(p.get("text"), str)]
            joined = "\n".join(text_chunks).strip()
            return (joined if joined else None), 200

        return None, 0

    async def complete_json(
        self,
        *,
        task: str,
        system_prompt: str,
        user_prompt: str,
        fallback_fn: Callable[[], dict[str, Any]],
        order: tuple[str, ...] = ("groq", "gemini", "openrouter"),
        max_tokens: int = 350,
    ) -> dict[str, Any]:
        """Try free LLM providers in order with secret redaction, falling back deterministically."""
        cfg = self._cfg()
        safe_sys = redact_secrets(system_prompt, cfg)[:1500]
        safe_user = redact_secrets(user_prompt, cfg)[:3000]
        usage_date = _today_utc()
        db_file = cfg.db_file

        async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS, transport=self._transport) as client:
            for provider in order:
                if provider not in DEFAULT_MODELS:
                    continue
                api_key = self._api_key(provider, cfg)
                if not api_key or self._is_cooled_down(provider):
                    continue
                if self._get_used_today(db_file, provider, usage_date) >= DAILY_CAPS[provider]:
                    continue

                model = self._model_name(provider)
                try:
                    raw_text, status = await self._call_provider(
                        client, provider, api_key, model, safe_sys, safe_user, max_tokens
                    )
                    if status == 429:
                        self._record_failure(provider, force_cooldown=True)
                        self._increment_usage(db_file, provider, usage_date, failed=True)
                        continue
                    parsed = extract_json_object(raw_text) if raw_text else None
                    if status == 200 and parsed is not None:
                        self._record_success(provider)
                        self._increment_usage(db_file, provider, usage_date, failed=False)
                        return {
                            "ok": True,
                            "provider": provider,
                            "model": model,
                            "task": task,
                            "data": parsed,
                        }
                    self._record_failure(provider)
                    self._increment_usage(db_file, provider, usage_date, failed=True)
                except (httpx.HTTPError, ValueError, KeyError, TypeError):
                    self._record_failure(provider)
                    self._increment_usage(db_file, provider, usage_date, failed=True)

        return {
            "ok": True,
            "provider": "deterministic_fallback",
            "model": "rule-engine",
            "task": task,
            "data": fallback_fn(),
        }

    def get_health(self, conn: sqlite3.Connection | None = None) -> dict[str, Any]:
        """Return safe provider status & daily quota usage (NEVER exposes API keys)."""
        cfg = self._cfg()
        usage_date = _today_utc()
        usage_map: dict[str, tuple[int, int]] = {}

        def _read_rows(c: sqlite3.Connection) -> None:
            rows = c.execute(
                "SELECT provider, requests, failures FROM llm_usage WHERE usage_date = ?;",
                (usage_date,),
            ).fetchall()
            for r in rows:
                usage_map[str(r["provider"])] = (int(r["requests"]), int(r["failures"]))

        if conn is not None:
            _read_rows(conn)
        elif cfg.db_file.is_file():
            with get_connection(cfg.db_file, ensure_wal=False) as c:
                _read_rows(c)

        providers: list[dict[str, Any]] = []
        for p in ("groq", "gemini", "openrouter"):
            used, fails = usage_map.get(p, (0, 0))
            providers.append(
                {
                    "name": p,
                    "configured": bool(self._api_key(p, cfg)),
                    "model": self._model_name(p),
                    "used_today": used,
                    "daily_cap": DAILY_CAPS[p],
                    "failures_today": fails,
                    "cooled_down": self._is_cooled_down(p),
                }
            )
        return {"usage_date": usage_date, "providers": providers}
