#!/data/data/com.termux/files/usr/bin/bash
termux-wake-lock || true

if [ ! -f ".env" ]; then
  echo "ERROR: .env file not found! Run: nano .env"
  exit 1
fi

set -a
source .env
set +a

# Stop any previous instances cleanly
pkill -f "sniper_1h_bot.py" 2>/dev/null || true
pkill -f "binance_live_demo_bot.py" 2>/dev/null || true

echo "Starting BOTH Bots 24/7 on Binance Futures Demo (Egypt IP)..."

# Bot 1: 8-Coin 1h Sniper -> Sniper Telegram Bot
(
  while true; do
    TELEGRAM_BOT_TOKEN="$SNIPER_TELEGRAM_TOKEN" python -u sniper_1h_bot.py --mode testnet --start-balance 500 >> sniper.log 2>&1
    echo "[Sniper] Restarting in 15s..." >> sniper.log
    sleep 15
  done
) &

# Bot 2: BTCUSDT 5m Order-Flow Bot -> Amar Telegram Bot
(
  while true; do
    TELEGRAM_BOT_TOKEN="$BOT5M_TELEGRAM_TOKEN" python -u binance_live_demo_bot.py --mode testnet --min-conf 0.56 --qty 0.003 --heartbeat-candles 3 >> bot5m.log 2>&1
    echo "[5mBot] Restarting in 15s..." >> bot5m.log
    sleep 15
  done
) &

sleep 2
echo "BOTH BOTS ARE NOW RUNNING 24/7! Showing live logs (Ctrl+C only hides logs; bots keep running):"
tail -f sniper.log bot5m.log
