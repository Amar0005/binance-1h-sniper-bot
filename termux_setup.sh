#!/data/data/com.termux/files/usr/bin/bash
set -e

echo "=== Setting up BOTH Bots (1h Sniper + 5m BTC Bot) on Android Termux ==="
termux-wake-lock || true

pkg update -y
pkg install -y tur-repo || true
pkg install -y python git cmake clang make libopenblas ninja python-numpy python-pandas

pip install --upgrade pip
pip install requests lightgbm

if [ ! -f ".env" ]; then
  cat << 'EOF' > .env
BINANCE_TESTNET_KEY=PUT_YOUR_BINANCE_DEMO_KEY_HERE
BINANCE_TESTNET_SECRET=PUT_YOUR_BINANCE_DEMO_SECRET_HERE
TELEGRAM_CHAT_ID=PUT_YOUR_CHAT_ID_HERE
SNIPER_TELEGRAM_TOKEN=PUT_SNIPER_BOT_TOKEN_HERE
BOT5M_TELEGRAM_TOKEN=PUT_5M_AMAR_BOT_TOKEN_HERE
EOF
  echo ""
  echo "Created .env file! Now edit it with your keys:"
  echo "  nano .env"
  echo "Then start BOTH bots 24/7 with:"
  echo "  bash run_both_termux.sh"
fi
