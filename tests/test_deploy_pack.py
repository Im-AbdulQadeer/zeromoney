"""Tests verifying Step 17 Azure 1 GB RAM deployment pack safety."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"


def test_deploy_files_exist_and_have_no_secrets() -> None:
    expected = (
        "swap_setup.sh",
        "trading.service",
        "trading-watch.sh",
        "trading-watch.service",
        "trading-watch.timer",
        "setup_env.sh",
        "FIRST_INSTALL_NOTES.md",
    )
    for name in expected:
        p = DEPLOY / name
        assert p.is_file(), f"Missing deploy/{name}"
        text = p.read_text(encoding="utf-8")
        assert "gsk_" not in text
        assert "AIza" not in text
        assert "sk-or-" not in text
        assert "Caddyfile" not in text

    unit = (DEPLOY / "trading.service").read_text(encoding="utf-8")
    assert "--host 127.0.0.1 --port 8000 --workers 1" in unit
    assert "MemoryMax=700M" in unit
    assert "Restart=always" in unit


def test_shell_scripts_syntax_valid() -> None:
    bash = shutil.which("bash")
    if not bash:
        return
    scripts = (
        ROOT / "update.sh",
        DEPLOY / "swap_setup.sh",
        DEPLOY / "trading-watch.sh",
        DEPLOY / "setup_env.sh",
    )
    for sc in scripts:
        res = subprocess.run([bash, "-n", str(sc)], capture_output=True, text=True)
        assert res.returncode == 0, f"bash -n failed for {sc}: {res.stderr}"
