#!/data/data/com.termux/files/usr/bin/bash
termux-wake-lock || true

if [ ! -f ".env" ]; then
  echo "ERROR: .env file not found! Run: nano .env"
  exit 1
fi

set -a
source .env
set +a

# Kill any previous bot loops cleanly using saved PIDs + pkill
if [ -f ".bot_pids" ]; then
  while read -r pid; do
    kill "$pid" 2>/dev/null || true
  done < .bot_pids
  rm -f .bot_pids
fi
pkill -f "sniper_1h_bot.py" 2>/dev/null || true
pkill -f "binance_live_demo_bot.py" 2>/dev/null || true
sleep 1

echo "Starting BOTH Bots 24/7 on Binance Futures Demo (Egypt IP)..."

(
  while true; do
    TELEGRAM_BOT_TOKEN="$SNIPER_TELEGRAM_TOKEN" python -u sniper_1h_bot.py --mode testnet --start-balance 500 >> sniper.log 2>&1
    echo "[Sniper] Restarting in 15s..." >> sniper.log
    sleep 15
  done
) &
PID1=$!

(
  while true; do
    TELEGRAM_BOT_TOKEN="$BOT5M_TELEGRAM_TOKEN" python -u binance_live_demo_bot.py --mode testnet --min-conf 0.56 --qty 0.003 --heartbeat-candles 3 >> bot5m.log 2>&1
    echo "[5mBot] Restarting in 15s..." >> bot5m.log
    sleep 15
  done
) &
PID2=$!

printf "%s\n%s\n" "$PID1" "$PID2" > .bot_pids
sleep 2
echo "BOTH BOTS RUNNING CLEANLY (PIDs: $PID1, $PID2)! Showing live logs (Ctrl+C only hides logs):"
tail -f sniper.log bot5m.log
