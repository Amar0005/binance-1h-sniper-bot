#!/usr/bin/env python3
"""
Binance BTC/USDT [5m] Automated Demo Trading Bot (Full-Year LightGBM Order-Flow Model)

Runs continuously in CMD/PowerShell, synchronized to every 5-minute candle close:
  - Fetches latest 200 closed real BTCUSDT 5m candles from Binance (OHLCV + Order Flow)
  - Runs the full-year trained LightGBM classifier (lgbm_binance_5m.pkl)
  - Whenever confidence >= 56% (configurable via --min-conf), AUTOMATICALLY enters a Demo trade
  - Grades every trade on the next 5m candle close, updates live Demo balance, plays an audio beep,
    and logs every trade + every scanned candle to CSV.

Modes:
  1. --mode paper   (Default, zero API keys needed — live virtual Demo account on real Binance prices)
  2. --mode testnet (Official Binance Futures Testnet API auto-execution using BINANCE_TESTNET_KEY/SECRET)

Usage:
  python binance_live_demo_bot.py --min-conf 0.56 --stake 100
  python binance_live_demo_bot.py --mode testnet --min-conf 0.56 --qty 0.002
  python binance_live_demo_bot.py --once   (single live check & exit)
"""

import argparse
import csv
import datetime as dt
import hashlib
import hmac
import json
import os
import pickle
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import config
from binance_edge_study import build_binance_features

try:
    import winsound
except ImportError:
    winsound = None

KLINES_URL = "https://data-api.binance.vision/api/v3/klines"
TESTNET_BASE = "https://demo-fapi.binance.com"


def send_telegram(text: str, token: str, chat_id: str) -> None:
    if not token or not chat_id:
        return
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
            timeout=10,
        )
        if r.status_code != 200:
            print(f"  [Telegram HTTP {r.status_code}]: {r.text}")
    except Exception as exc:
        print(f"  [Telegram Error]: {exc}")


_LAST_ERR_SENT: dict[str, float] = {}


def alert_error(title: str, exc_or_msg, token: str, chat_id: str, cooldown_sec: int = 300) -> None:
    msg = str(exc_or_msg)
    print(f"  [ERROR] {title}: {msg}")
    if not token or not chat_id:
        return
    now = time.time()
    if now - _LAST_ERR_SENT.get(title, 0.0) < cooldown_sec:
        return
    _LAST_ERR_SENT[title] = now
    safe_msg = msg.replace("<", "&lt;").replace(">", "&gt;")[:350]
    send_telegram(f"⚠️ <b>{title}</b>\n<code>{safe_msg}</code>", token, chat_id)


def play_beep(signal: str) -> None:
    if winsound is None:
        return
    try:
        if signal == "UP":
            winsound.Beep(750, 140)
            winsound.Beep(1050, 180)
        else:
            winsound.Beep(580, 140)
            winsound.Beep(380, 180)
    except Exception:
        pass


def fetch_latest_closed_5m(symbol: str = "BTCUSDT", limit: int = 200) -> pd.DataFrame:
    r = requests.get(KLINES_URL, params={"symbol": symbol, "interval": "5m", "limit": limit}, timeout=15)
    r.raise_for_status()
    raw = r.json()
    now_ms = int(time.time() * 1000)

    rows = []
    for row in raw:
        close_time_ms = int(row[6])
        # Only include 100% CLOSED candles
        if close_time_ms > now_ms:
            continue
        rows.append(
            (
                int(row[0]) // 1000,
                float(row[1]),
                float(row[2]),
                float(row[3]),
                float(row[4]),
                float(row[5]),
                float(row[7]),
                int(row[8]),
                float(row[9]),
            )
        )

    df = pd.DataFrame(
        rows,
        columns=[
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
            "trades",
            "taker_buy_base",
        ],
    )
    df["datetime_utc"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)


def testnet_signed_request(method: str, path: str, params: dict, api_key: str, api_secret: str) -> dict | list:
    params = dict(params)
    params["timestamp"] = int(time.time() * 1000)
    query = urllib.parse.urlencode(params)
    sig = hmac.new(api_secret.encode("utf-8"), query.encode("utf-8"), hashlib.sha256).hexdigest()
    url = f"{TESTNET_BASE}{path}?{query}&signature={sig}"
    headers = {"X-MBX-APIKEY": api_key}
    r = requests.request(method, url, headers=headers, timeout=15)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text}")
    return r.json()


def testnet_signed_post(path: str, params: dict, api_key: str, api_secret: str) -> dict:
    return testnet_signed_request("POST", path, params, api_key, api_secret)


def main() -> None:
    parser = argparse.ArgumentParser(description="Binance BTCUSDT 5m Auto Demo Trading Bot.")
    parser.add_argument("--mode", choices=["paper", "testnet"], default="paper")
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--min-conf", type=float, default=0.56, help="Minimum confidence to enter trade (default: 0.56).")
    parser.add_argument("--start-balance", type=float, default=1000.0, help="Starting Demo balance ($).")
    parser.add_argument("--stake", type=float, default=100.0, help="Stake per trade for Fixed-Time Demo tracking ($).")
    parser.add_argument("--payout", type=float, default=0.85, help="Simulated Fixed-Time payout (default: 0.85).")
    parser.add_argument("--qty", type=float, default=0.002, help="BTC quantity per order in --mode testnet.")
    parser.add_argument("--once", action="store_true", help="Run one live check and exit (for testing).")
    parser.add_argument("--max-minutes", type=float, default=0.0, help="Auto-stop cleanly after N minutes (for GitHub Actions shifts).")
    parser.add_argument("--heartbeat-candles", type=int, default=3, help="Send a Telegram status heartbeat every N 5m candles (3 = 15 minutes).")
    parser.add_argument("--web-health", action="store_true", help="Run a lightweight HTTP /health server on $PORT (for Render/cloud hosting).")
    args = parser.parse_args()
    start_wall_time = time.time()

    bot_status = {"status": "starting", "symbol": args.symbol, "mode": args.mode, "wins": 0, "losses": 0, "last_candle": None}

    if args.web_health or os.environ.get("PORT"):
        port = int(os.environ.get("PORT", "10000"))

        class HealthHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(bot_status).encode("utf-8"))

            def log_message(self, format, *args):
                return

        def _serve():
            HTTPServer(("0.0.0.0", port), HealthHandler).serve_forever()

        threading.Thread(target=_serve, daemon=True).start()
        print(f"[Cloud Health Server] Listening on 0.0.0.0:{port}")

    model_path = config.ARTIFACTS_DIR / "binance_5m" / "lgbm_binance_5m.pkl"
    if not model_path.exists():
        print(f"ERROR: Trained model not found at {model_path}. Run binance_1yr_walkforward.py first.")
        sys.exit(1)

    with model_path.open("rb") as f:
        bundle = pickle.load(f)
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]

    api_key = os.environ.get("BINANCE_TESTNET_KEY", "")
    api_secret = os.environ.get("BINANCE_TESTNET_SECRET", "")
    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    tg_chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")

    active_mode = args.mode
    fallback_note = ""
    bal_str = f"${args.start_balance:,.2f} (Paper)"
    if active_mode == "testnet":
        if not api_key or not api_secret:
            print("ERROR: --mode testnet requires BINANCE_TESTNET_KEY and BINANCE_TESTNET_SECRET environment variables.")
            sys.exit(1)
        try:
            balances = testnet_signed_request("GET", "/fapi/v2/balance", {}, api_key, api_secret)
            usdt = next((b for b in balances if b.get("asset") == "USDT"), None)
            bal_str = f"${float(usdt['balance']):,.2f} USDT" if usdt else "Connected"
            print(f"[Binance Demo API Verified] Endpoint={TESTNET_BASE} | Demo Balance={bal_str}")
        except Exception as exc:
            err_msg = str(exc)
            print(f"[WARNING] Binance Demo API unreachable ({err_msg}).")
            if "451" in err_msg or "restricted location" in err_msg.lower():
                active_mode = "paper"
                fallback_note = "\n• Note: Cloud IP geo-blocked (451) → switched to Live Paper Demo automatically"
                print("[Auto-Fallback] Switched to PAPER mode (live Binance prices + full Telegram & CSV logging).")

    if tg_token and tg_chat_id:
        print("[Telegram] Notifications ENABLED.")
        send_telegram(
            f"🤖 <b>Binance Demo Bot Started</b>\n"
            f"• Mode: <code>{active_mode.upper()}</code>\n"
            f"• Pair: <code>{args.symbol} [5m]</code>\n"
            f"• Filter: <code>&gt;= {args.min_conf*100:.0f}%</code>\n"
            f"• Balance: <b>{bal_str}</b>{fallback_note}",
            tg_token,
            tg_chat_id,
        )

    log_dir = config.ARTIFACTS_DIR / "binance_5m"
    log_dir.mkdir(parents=True, exist_ok=True)
    trades_csv = log_dir / "live_bot_trades.csv"
    scan_csv = log_dir / "live_bot_all_candles.csv"

    if not trades_csv.exists():
        with trades_csv.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(
                [
                    "entry_time_utc",
                    "exit_time_utc",
                    "signal",
                    "confidence_pct",
                    "entry_price",
                    "exit_price",
                    "price_change_pct",
                    "outcome",
                    "ft_demo_balance",
                    "spot_0fee_balance",
                    "wins",
                    "losses",
                    "win_rate_pct",
                    "order_id",
                ]
            )

    if not scan_csv.exists():
        with scan_csv.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(
                ["candle_time_utc", "close", "up_prob_pct", "confidence_pct", "action"]
            )

    ft_balance = args.start_balance
    spot_balance = args.start_balance
    wins = 0
    losses = 0
    open_trade: dict | None = None
    last_processed_ts = 0
    candles_scanned = 0
    max_conf_window = 0.0
    error_reported = False

    print("=" * 80)
    print(f"BINANCE LIVE DEMO BOT STARTED | Mode={args.mode.upper()} | Symbol={args.symbol} [5m]")
    print(f"Min Confidence Filter: >= {args.min_conf*100:.1f}% | Start Demo Balance: ${args.start_balance:.2f}")
    print(f"Trades Log: {trades_csv}")
    print("=" * 80)

    while True:
        try:
            df = fetch_latest_closed_5m(args.symbol, limit=200)
            if len(df) < 120:
                print("Waiting for enough closed candles...")
                if args.once:
                    break
                time.sleep(5)
                continue

            cur_ts = int(df["timestamp"].iloc[-1])
            if cur_ts == last_processed_ts:
                if args.once:
                    break
                # Sleep until ~2 seconds after the next 5m boundary
                now = time.time()
                next_5m = ((int(now) // 300) + 1) * 300 + 2
                sleep_s = max(2.0, min(next_5m - now, 15.0))
                time.sleep(sleep_s)
                continue

            last_processed_ts = cur_ts
            cur_dt = df["datetime_utc"].iloc[-1].strftime("%Y-%m-%d %H:%M:%S")
            cur_close = float(df["close"].iloc[-1])
            bot_status.update({"status": "running", "last_candle": cur_dt, "last_close": cur_close, "wins": wins, "losses": losses})

            # 1. Close & grade any open trade from the previous 5m candle
            if open_trade is not None:
                entry_p = open_trade["entry_price"]
                sig = open_trade["signal"]
                actual_up = cur_close > entry_p
                won = (sig == "UP" and actual_up) or (sig == "DOWN" and not actual_up)
                signed_ret = ((cur_close - entry_p) / entry_p) if sig == "UP" else ((entry_p - cur_close) / entry_p)

                if active_mode == "testnet":
                    close_side = "SELL" if sig == "UP" else "BUY"
                    try:
                        testnet_signed_post(
                            "/fapi/v1/order",
                            {
                                "symbol": args.symbol,
                                "side": close_side,
                                "type": "MARKET",
                                "quantity": args.qty,
                                "reduceOnly": "true",
                            },
                            api_key,
                            api_secret,
                        )
                    except Exception as exc:
                        alert_error(f"5m Bot Close Order Error ({args.symbol})", exc, tg_token, tg_chat_id)

                if won:
                    wins += 1
                    ft_balance += args.stake * args.payout
                    outcome = "WIN"
                else:
                    losses += 1
                    ft_balance -= args.stake
                    outcome = "LOSS"

                spot_balance *= (1.0 + signed_ret)
                total = wins + losses
                wr = wins / total * 100.0

                with trades_csv.open("a", encoding="utf-8", newline="") as f:
                    csv.writer(f).writerow(
                        [
                            open_trade["entry_time_utc"],
                            cur_dt,
                            sig,
                            round(open_trade["confidence"] * 100.0, 2),
                            round(entry_p, 2),
                            round(cur_close, 2),
                            round(signed_ret * 100.0, 4),
                            outcome,
                            round(ft_balance, 2),
                            round(spot_balance, 2),
                            wins,
                            losses,
                            round(wr, 2),
                            open_trade.get("order_id", "PAPER"),
                        ]
                    )

                print(
                    f"  >>> CLOSED {sig:4s} | {entry_p:.2f} -> {cur_close:.2f} ({signed_ret*100:+.4f}%) | "
                    f"{outcome:4s} | Score: {wins}W/{losses}L ({wr:.1f}%) | "
                    f"FT Demo: ${ft_balance:.2f} | 0-Fee Demo: ${spot_balance:.2f}"
                )
                icon = "✅ WIN" if outcome == "WIN" else "❌ LOSS"
                send_telegram(
                    f"{icon} | <b>Closed {sig} ({args.symbol} 5m)</b>\n"
                    f"• Entry → Exit: <code>{entry_p:.2f} → {cur_close:.2f}</code> ({signed_ret*100:+.4f}%)\n"
                    f"• Score: <b>{wins}W / {losses}L ({wr:.1f}%)</b>\n"
                    f"• FT Demo: <code>${ft_balance:.2f}</code> | 0-Fee: <code>${spot_balance:.2f}</code>",
                    tg_token,
                    tg_chat_id,
                )
                open_trade = None

            # 2. Compute live prediction on the newly closed 5m candle
            feat_df = build_binance_features(df)
            X_last = feat_df.iloc[[-1]][feature_cols].to_numpy(dtype=np.float32)
            up_prob = float(model.predict(X_last)[0])
            conf = max(up_prob, 1.0 - up_prob)
            signal = "UP" if up_prob >= 0.5 else "DOWN"

            if conf >= args.min_conf:
                action = f"ENTER_{signal}"
                order_id = "PAPER"
                if active_mode == "testnet":
                    side = "BUY" if signal == "UP" else "SELL"
                    try:
                        res = testnet_signed_post(
                            "/fapi/v1/order",
                            {
                                "symbol": args.symbol,
                                "side": side,
                                "type": "MARKET",
                                "quantity": args.qty,
                            },
                            api_key,
                            api_secret,
                        )
                        order_id = str(res.get("orderId", "TESTNET"))
                    except Exception as exc:
                        alert_error(f"5m Bot Entry Order Error ({args.symbol} {signal})", exc, tg_token, tg_chat_id)
                        order_id = "ERROR"

                if order_id != "ERROR":
                    open_trade = {
                        "entry_time_utc": cur_dt,
                        "signal": signal,
                        "confidence": conf,
                        "entry_price": cur_close,
                        "order_id": order_id,
                    }
                    play_beep(signal)
                    print(
                        f"[{cur_dt} UTC] Close={cur_close:.2f} | UpProb={up_prob*100:.2f}% | "
                        f"Conf={conf*100:.2f}% -> *** AUTO-ENTER {signal} *** (Order={order_id})"
                    )
                    arrow = "🟢 ▲ LONG (UP)" if signal == "UP" else "🔴 ▼ SHORT (DOWN)"
                    send_telegram(
                        f"{arrow}\n"
                        f"• Pair: <code>{args.symbol} [5m]</code>\n"
                        f"• Entry Price: <b>${cur_close:,.2f}</b>\n"
                        f"• Confidence: <b>{conf*100:.2f}%</b> (UpProb={up_prob*100:.1f}%)\n"
                        f"• Order ID: <code>{order_id}</code>",
                        tg_token,
                        tg_chat_id,
                    )
            else:
                action = "SKIP"
                print(
                    f"[{cur_dt} UTC] Close={cur_close:.2f} | UpProb={up_prob*100:.2f}% | "
                    f"Conf={conf*100:.2f}% -> SKIP (< {args.min_conf*100:.0f}%)"
                )

            with scan_csv.open("a", encoding="utf-8", newline="") as f:
                csv.writer(f).writerow(
                    [cur_dt, round(cur_close, 2), round(up_prob * 100.0, 2), round(conf * 100.0, 2), action]
                )

            candles_scanned += 1
            max_conf_window = max(max_conf_window, conf)
            if (
                args.heartbeat_candles > 0
                and (candles_scanned == 1 or candles_scanned % args.heartbeat_candles == 0)
                and tg_token
                and tg_chat_id
            ):
                tot_tr = wins + losses
                wr_str = f"{(wins / tot_tr * 100.0):.1f}%" if tot_tr > 0 else "0.0%"
                send_telegram(
                    f"💓 <b>Status Update — Bot Alive ({args.symbol} 5m)</b>\n"
                    f"• Price: <b>${cur_close:,.2f}</b> (<code>{cur_dt} UTC</code>)\n"
                    f"• Scanned: <code>{candles_scanned}</code> candles | Peak Conf (last 15m): <b>{max_conf_window*100:.2f}%</b>\n"
                    f"• Trades: <b>{wins}W / {losses}L ({wr_str})</b>\n"
                    f"• FT Demo: <code>${ft_balance:.2f}</code> | 0-Fee: <code>${spot_balance:.2f}</code>",
                    tg_token,
                    tg_chat_id,
                )
                max_conf_window = 0.0

            if args.once:
                break
            if args.max_minutes > 0 and (time.time() - start_wall_time) >= args.max_minutes * 60.0 and open_trade is None:
                print(f"Reached --max-minutes={args.max_minutes:.0f} with no open trade. Exiting cleanly for next shift.")
                break

        except KeyboardInterrupt:
            print("\nBot stopped by user.")
            break
        except Exception as exc:
            alert_error("5m Bot Runtime Error", exc, tg_token, tg_chat_id)
            if args.once:
                break
            if args.max_minutes > 0 and (time.time() - start_wall_time) >= args.max_minutes * 60.0 and open_trade is None:
                print(f"Reached --max-minutes={args.max_minutes:.0f} with no open trade. Exiting cleanly for next shift.")
                break
            time.sleep(10)


if __name__ == "__main__":
    main()
