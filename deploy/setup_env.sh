#!/usr/bin/env bash
# Safe interactive .env creator — runs STRICTLY on your Azure server!
# Never commits or sends your credentials anywhere.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$PROJECT_DIR/.env"

if [ -f "$ENV_FILE" ]; then
  echo "[WARN] $ENV_FILE already exists!"
  read -rp "Overwrite it? (a timestamped backup .env.bak will be saved) [y/N]: " CONFIRM
  if [[ ! "$CONFIRM" =~ ^[Yy]$ ]]; then
    echo "Aborted. Existing .env untouched."
    exit 0
  fi
  cp "$ENV_FILE" "${ENV_FILE}.bak.$(date +%Y%m%d-%H%M%S)"
fi

echo "=== Zero Money V2 — Fresh Owner Setup ==="
read -rp "Fresh Owner Email (e.g. work.abdul.qadeer@gmail.com): " OWNER_EMAIL
read -rsp "Fresh NEW Owner Password (min 8 chars, hidden while typing): " OWNER_PASS
echo ""
read -rsp "Confirm Owner Password: " OWNER_PASS2
echo ""

if [ "$OWNER_PASS" != "$OWNER_PASS2" ]; then
  echo "[ERROR] Passwords do not match." >&2
  exit 1
fi
if [ "${#OWNER_PASS}" -lt 8 ]; then
  echo "[ERROR] Password must be at least 8 characters." >&2
  exit 1
fi

echo ""
echo "Optional Free AI Keys (press Enter to skip any — deterministic fallback works free!):"
read -rp "GROQ_API_KEY (optional): " GROQ_KEY
read -rp "GEMINI_API_KEY (optional): " GEMINI_KEY
read -rp "OPENROUTER_API_KEY (optional): " OR_KEY

SECRET_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
ADMIN_SLUG="$(python3 -c 'import secrets, string; a=string.ascii_lowercase+string.digits; print("".join(secrets.choice(a) for _ in range(18)))')"

export ZM_ENV_FILE="$ENV_FILE"
export ZM_SECRET_KEY="$SECRET_KEY"
export ZM_ADMIN_SLUG="$ADMIN_SLUG"
export ZM_OWNER_EMAIL="$OWNER_EMAIL"
export ZM_OWNER_PASS="$OWNER_PASS"
export ZM_GROQ_KEY="$GROQ_KEY"
export ZM_GEMINI_KEY="$GEMINI_KEY"
export ZM_OR_KEY="$OR_KEY"

python3 - <<'PY'
import os
from pathlib import Path

def q(val: str) -> str:
    return "'" + val.replace("\\", "\\\\").replace("'", "") + "'"

lines = [
    "APP_ENV=production",
    "HOST=127.0.0.1",
    "PORT=8000",
    "TIMEZONE=Asia/Karachi",
    "ENABLE_LIVE_FEEDS=true",
    f"SECRET_KEY={q(os.environ['ZM_SECRET_KEY'])}",
    f"ADMIN_SLUG={q(os.environ['ZM_ADMIN_SLUG'])}",
    f"OWNER_EMAIL={q(os.environ['ZM_OWNER_EMAIL'])}",
    f"OWNER_PASSWORD={q(os.environ['ZM_OWNER_PASS'])}",
    "DB_PATH=data/zeromoney.db",
    "BACKUP_DIR=backups",
    "BACKUP_RETENTION_DAYS=14",
    "DEFAULT_USD_PKR_RATE=278.0",
    "CONTACT_EMAIL=work.abdul.qadeer@gmail.com",
    "PORTFOLIO_URL=abdulqadeer.me",
    f"GROQ_API_KEY={q(os.environ['ZM_GROQ_KEY'])}",
    f"GEMINI_API_KEY={q(os.environ['ZM_GEMINI_KEY'])}",
    f"OPENROUTER_API_KEY={q(os.environ['ZM_OR_KEY'])}",
]
Path(os.environ["ZM_ENV_FILE"]).write_text("\n".join(lines) + "\n", encoding="utf-8")
PY

chmod 600 "$ENV_FILE"

echo ""
echo "=================================================================="
echo "[OK] Saved $ENV_FILE (chmod 600)"
echo "SAVE THIS SECRET ADMIN URL PRIVATELY (DO NOT SHARE ON GITHUB!):"
echo "  https://172-198-131-42.sslip.io/ctrl-${ADMIN_SLUG}/login"
echo "=================================================================="
echo "Next: sudo systemctl restart trading.service"
