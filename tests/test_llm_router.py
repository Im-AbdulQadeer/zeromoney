"""Offline unit tests for Step 09 Free Multi-Provider LLM Router."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx

from app.core.config import Settings
from app.core.database import get_connection, init_db, transaction
from app.llm.router import (
    DAILY_CAPS,
    FreeLLMRouter,
    extract_json_object,
    redact_secrets,
)


def test_secret_redaction_strips_sensitive_data() -> None:
    cfg = Settings(
        secret_key="ultra_secret_key_xyz",
        admin_slug="hidden9911slug",
        owner_password="MySuperPassword!9",
        owner_email="owner@example.com",
        groq_api_key="gsk_abcdef1234567890",
    )
    raw = (
        "Email work.abdul.qadeer@gmail.com key gsk_abcdef1234567890 "
        "route /ctrl-hidden9911slug/login password=TopSecretValue "
        "hash deadbeef0123456789abcdef01234567 ultra_secret_key_xyz"
    )
    cleaned = redact_secrets(raw, cfg)
    for forbidden in (
        "work.abdul.qadeer@gmail.com",
        "gsk_abcdef1234567890",
        "hidden9911slug",
        "TopSecretValue",
        "deadbeef0123456789abcdef01234567",
        "ultra_secret_key_xyz",
    ):
        assert forbidden not in cleaned


def test_extract_json_handles_fences_and_garbage() -> None:
    assert extract_json_object('```json\n{"posture":"DEFENSIVE"}\n```') == {"posture": "DEFENSIVE"}
    assert extract_json_object('Here is output: {"score": 82, "ok": true} thanks') == {"score": 82, "ok": True}
    assert extract_json_object("no json here") is None
    assert extract_json_object("[1, 2, 3]") is None


def test_failover_chain_and_deterministic_fallback(tmp_path: Path) -> None:
    db_file = tmp_path / "llm.db"
    init_db(db_file)
    cfg = Settings(
        db_path=str(db_file),
        groq_api_key="gsk_test_key_00001",
        gemini_api_key="AIzaTestKey000000000002",
        openrouter_api_key="sk-or-test-key-00000003",
    )
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        # Ensure API key NEVER leaks in Gemini URL query string
        assert "key=" not in url
        if "groq.com" in url:
            return httpx.Response(429, json={"error": "rate limit"})
        if "generativelanguage.googleapis.com" in url:
            assert request.headers.get("x-goog-api-key") == "AIzaTestKey000000000002"
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": '{"posture":"BALANCED"}'}]}}]},
            )
        return httpx.Response(500)

    router = FreeLLMRouter(settings=cfg, transport=httpx.MockTransport(handler))
    res = asyncio.run(
        router.complete_json(
            task="ceo_brief",
            system_prompt="Return JSON",
            user_prompt="Market trending, email owner@test.com",
            fallback_fn=lambda: {"posture": "DEFENSIVE"},
            order=("groq", "gemini", "openrouter"),
        )
    )
    assert res["provider"] == "gemini"
    assert res["data"] == {"posture": "BALANCED"}
    assert len(calls) == 2 and "gemini-helium" in calls[1]

    # Health endpoint never exposes keys
    health = router.get_health()
    blob = str(health)
    assert "gsk_test_key" not in blob
    assert "AIzaTestKey" not in blob
    assert "sk-or-test" not in blob
    groq_row = next(p for p in health["providers"] if p["name"] == "groq")
    assert groq_row["cooled_down"] is True
    assert groq_row["failures_today"] == 1


def test_quota_cap_and_zero_keys_fallback(tmp_path: Path) -> None:
    db_file = tmp_path / "llm_cap.db"
    init_db(db_file)
    from app.llm.router import _today_utc

    with transaction(db_file) as conn:
        conn.execute(
            "INSERT INTO llm_usage (usage_date, provider, requests, failures) VALUES (?, 'groq', ?, 0);",
            (_today_utc(), DAILY_CAPS["groq"]),
        )

    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(500)

    cfg = Settings(db_path=str(db_file), groq_api_key="gsk_exhausted_key_1234")
    router = FreeLLMRouter(settings=cfg, transport=httpx.MockTransport(handler))
    res = asyncio.run(
        router.complete_json(
            task="audit",
            system_prompt="Return JSON",
            user_prompt="Check trade",
            fallback_fn=lambda: {"grade": "B"},
        )
    )
    assert called is False  # skipped exhausted provider!
    assert res["provider"] == "deterministic_fallback"
    assert res["data"] == {"grade": "B"}

    # Zero keys configured -> clean fallback
    empty_router = FreeLLMRouter(settings=Settings(db_path=str(db_file)))
    res2 = asyncio.run(
        empty_router.complete_json(
            task="plan",
            system_prompt="Return JSON",
            user_prompt="Plan day",
            fallback_fn=lambda: {"mode": "SAFE"},
        )
    )
    assert res2["provider"] == "deterministic_fallback"
    assert res2["data"] == {"mode": "SAFE"}

    with get_connection(db_file) as conn:
        row = conn.execute("SELECT requests FROM llm_usage WHERE provider='groq';").fetchone()
        assert int(row["requests"]) == DAILY_CAPS["groq"]
