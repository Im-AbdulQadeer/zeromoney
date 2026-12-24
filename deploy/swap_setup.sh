#!/usr/bin/env bash
# Create a 2 GB swapfile on Ubuntu 24.04 (critical for 1 GB RAM Azure B2ats_v2)
set -euo pipefail

if swapon --show | grep -q '/swapfile'; then
  echo "[OK] /swapfile is already active."
  free -h
  exit 0
fi

echo "[1/4] Creating 2G /swapfile..."
if command -v fallocate >/dev/null 2>&1; then
  sudo fallocate -l 2G /swapfile || sudo dd if=/dev/zero of=/swapfile bs=1M count=2048 status=progress
else
  sudo dd if=/dev/zero of=/swapfile bs=1M count=2048 status=progress
fi

echo "[2/4] Setting permissions and formatting swap..."
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile

echo "[3/4] Persisting in /etc/fstab..."
if ! grep -q '^/swapfile ' /etc/fstab; then
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

echo "[4/4] Tuning vm.swappiness=20..."
sudo sysctl -w vm.swappiness=20 >/dev/null
if ! grep -q '^vm.swappiness=' /etc/sysctl.conf; then
  echo 'vm.swappiness=20' | sudo tee -a /etc/sysctl.conf >/dev/null
fi

echo "[OK] Swap active:"
free -h
