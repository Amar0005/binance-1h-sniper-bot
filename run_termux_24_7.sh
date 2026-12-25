#!/data/data/com.termux/files/usr/bin/bash
termux-wake-lock || true

if [ ! -f ".env" ]; then
  echo "ERROR: .env file not found! Run: nano .env"
  exit 1
fi

set -a
source .env
set +a

echo "Starting 8-Coin 1h Sniper Bot in 24/7 auto-restart loop..."
while true; do
  python -u sniper_1h_bot.py --mode testnet --start-balance 500
  echo "Bot exited. Restarting in 15 seconds..."
  sleep 15
done
