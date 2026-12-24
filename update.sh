#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

SERVICE_NAME="trading.service"
HEALTH_URL="http://127.0.0.1:8000/health"
VENV_DIR="$PROJECT_DIR/.venv"

echo "==> Zero Money Trading Terminal V2: update started in $PROJECT_DIR"

# 1. Create/activate .venv and install missing dependencies quietly
if [[ ! -x "$VENV_DIR/bin/python3" ]]; then
  echo "[1/4] Creating virtual environment at .venv..."
  if ! python3 -m venv "$VENV_DIR"; then
    echo "[ERROR] Failed to create .venv. Ensure python3-venv is installed." >&2
    exit 1
  fi
else
  echo "[1/4] Using existing virtual environment at .venv..."
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

echo "[1/4] Installing missing Python dependencies from requirements.txt..."
python3 -m pip install --disable-pip-version-check --no-cache-dir --prefer-binary -q -r requirements.txt

# 2. Byte-compile all Python files in app/ and tests/
echo "[2/4] Running py_compile on app/ and tests/..."
mapfile -d '' py_files < <(find app tests -type f -name '*.py' -print0 | sort -z)
if [[ ${#py_files[@]} -eq 0 ]]; then
  echo "[ERROR] No Python files found in app/ or tests/." >&2
  exit 1
fi
python3 -m py_compile "${py_files[@]}"

# 3. Run pytest
echo "[3/4] Running pytest -q..."
python3 -m pytest -q

# 4. All checks passed: restart service if installed & active, then verify /health
echo "[4/4] All checks passed."

if ! command -v systemctl >/dev/null 2>&1; then
  echo "[INFO] systemctl not found; skipping service restart (first-time/local setup)."
  exit 0
fi

LOAD_STATE="$(systemctl show -p LoadState --value "$SERVICE_NAME" 2>/dev/null || true)"
if [[ -z "$LOAD_STATE" || "$LOAD_STATE" == "not-found" ]]; then
  echo "[INFO] First-time install detected: $SERVICE_NAME is not installed yet."
  echo "[INFO] Verification succeeded. Install and start $SERVICE_NAME when ready."
  exit 0
fi

if ! systemctl is-active --quiet "$SERVICE_NAME"; then
  ACTIVE_STATE="$(systemctl show -p ActiveState --value "$SERVICE_NAME" 2>/dev/null || echo 'unknown')"
  echo "[INFO] $SERVICE_NAME is installed but not active (state: $ACTIVE_STATE); skipping restart."
  exit 0
fi

echo "[4/4] Restarting $SERVICE_NAME..."
if [[ "$(id -u)" -eq 0 ]]; then
  systemctl restart "$SERVICE_NAME"
else
  sudo systemctl restart "$SERVICE_NAME"
fi

check_health() {
  python3 - "$HEALTH_URL" <<'PY'
import sys
import urllib.request

url = sys.argv[1]
try:
    with urllib.request.urlopen(url, timeout=2) as response:
        sys.exit(0 if response.status == 200 else 1)
except Exception:
    sys.exit(1)
PY
}

sleep 1
HEALTH_OK=0
for attempt in $(seq 1 20); do
  if systemctl is-active --quiet "$SERVICE_NAME" && check_health; then
    HEALTH_OK=1
    echo "[OK] $SERVICE_NAME is active and $HEALTH_URL returned HTTP 200 (attempt $attempt)."
    break
  fi
  sleep 1
done

if [[ "$HEALTH_OK" -ne 1 ]]; then
  echo "[ERROR] Health check failed: $HEALTH_URL did not return HTTP 200 after restarting $SERVICE_NAME." >&2
  exit 1
fi

echo "==> Update completed successfully."
