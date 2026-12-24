#!/usr/bin/env bash
# Lightweight health watchdog for Zero Money Trading Terminal V2
set -euo pipefail

HEALTH_URL="http://127.0.0.1:8000/health"
SERVICE="trading.service"

check_ok() {
  local code
  code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$HEALTH_URL" || true)"
  [ "$code" = "200" ]
}

if check_ok; then
  exit 0
fi

sleep 5
if check_ok; then
  exit 0
fi

logger -t trading-watch "Health check failed twice on $HEALTH_URL; restarting $SERVICE"
systemctl restart "$SERVICE"
