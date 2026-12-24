# Zero Money Trading Terminal V2 — Azure Go-Live Notes

Target: phase1-server (172.198.131.42, Ubuntu 24.04, B2ats_v2 1 GB RAM)
Domain: https://172-198-131-42.sslip.io (Caddy untouched — proxies 127.0.0.1:8000)

## 1. Enable 2 GB Swap (once)
    bash ~/trading/deploy/swap_setup.sh

## 2. Create Fresh Private .env & Owner Login (once)
    bash ~/trading/deploy/setup_env.sh
Save the printed hidden /ctrl-.../login URL privately on your laptop. NEVER upload .env to GitHub!

## 3. Install Upgraded trading.service + 2-min Watchdog Timer (once)
    sudo cp ~/trading/deploy/trading.service /etc/systemd/system/trading.service
    sudo cp ~/trading/deploy/trading-watch.service /etc/systemd/system/trading-watch.service
    sudo cp ~/trading/deploy/trading-watch.timer /etc/systemd/system/trading-watch.timer
    sudo systemctl daemon-reload
    sudo systemctl enable --now trading.service trading-watch.timer

## 4. Check Live Health & RAM
    curl -s http://127.0.0.1:8000/health && echo ""
    free -h

## 5. Daily Safety Habit
- Log into your hidden /ctrl-<slug>/ admin panel.
- Create your Viewer account(s) for public monitoring (1-device locked automatically).
- Download a backup .zip copy to your laptop regularly!
- After verifying your first Owner login works, you may optionally blank OWNER_PASSWORD='' in .env.
