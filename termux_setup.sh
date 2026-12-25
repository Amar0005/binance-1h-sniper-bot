#!/data/data/com.termux/files/usr/bin/bash
set -e

echo "=== Setting up 8-Coin 1h Sniper Bot on Android Termux ==="
termux-wake-lock || true

pkg update -y
pkg install -y python git cmake clang make libopenblas libomp ninja python-numpy python-pandas

pip install --upgrade pip
pip install requests lightgbm

if [ ! -f ".env" ]; then
  cat << 'EOF' > .env
BINANCE_TESTNET_KEY=PUT_YOUR_KEY_HERE
BINANCE_TESTNET_SECRET=PUT_YOUR_SECRET_HERE
TELEGRAM_BOT_TOKEN=PUT_YOUR_TELEGRAM_TOKEN_HERE
TELEGRAM_CHAT_ID=PUT_YOUR_CHAT_ID_HERE
EOF
  echo ""
  echo "Created .env file! Now edit it with your 4 keys:"
  echo "  nano .env"
  echo "Then start the bot 24/7 with:"
  echo "  bash run_termux_24_7.sh"
fi
