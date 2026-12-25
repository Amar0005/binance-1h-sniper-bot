#!/usr/bin/env python3
"""
8-Coin 1h Volatility-Gated Sniper Automated Demo Bot (Binance + Telegram)
Monitors BTC, ETH, SOL, BNB, XRP, ADA, DOGE, LINK on real Binance 1h candles:
  - Volatility Gate: ATR(14)/Close >= 1.2%
  - Confidence Gate: LightGBM Long/Short probability >= 57%
  - Auto TP = 1.4xATR | Auto SL = 1.8xATR | Max Hold = 24h
  - Max 5 concurrent trades + 10% Drawdown Protection Brake (0.5x size)
  - Supports Binance Futures Demo API (demo-fapi.binance.com) with Auto-Fallback to Live Paper Demo
    on geo-blocked US cloud IPs (HTTP 451), plus full Telegram alerts & CSV logging!
"""

import argparse
import csv
import datetime as dt
import hashlib
import hmac
import json
import math
import os
import pickle
import sys
import time
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import config
from quant_research_lab import build_rich_features, compute_atr

KLINES_URL = "https://data-api.binance.vision/api/v3/klines"
TESTNET_BASE = "https://demo-fapi.binance.com"

# Approximate Binance Futures step precision for clean order quantities
QTY_PRECISION = {
    "BTCUSDT": 3,
    "ETHUSDT": 3,
    "SOLUSDT": 1,
    "BNBUSDT": 2,
    "XRPUSDT": 0,
    "ADAUSDT": 0,
    "DOGEUSDT": 0,
    "LINKUSDT": 1,
}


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


def load_state(state_path: Path, default_balance: float) -> tuple[float, float, int, int, dict]:
    if not state_path.exists():
        return default_balance, default_balance, 0, 0, {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return (
            float(data.get("equity", default_balance)),
            float(data.get("peak_equity", default_balance)),
            int(data.get("wins", 0)),
            int(data.get("losses", 0)),
            dict(data.get("open_trades", {})),
        )
    except Exception as exc:
        print(f"[WARNING] Could not load state ({exc}); starting fresh.")
        return default_balance, default_balance, 0, 0, {}


def save_state(state_path: Path, equity: float, peak_equity: float, wins: int, losses: int, open_trades: dict) -> None:
    try:
        state_path.write_text(
            json.dumps(
                {
                    "equity": round(equity, 4),
                    "peak_equity": round(peak_equity, 4),
                    "wins": wins,
                    "losses": losses,
                    "open_trades": open_trades,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception as exc:
        print(f"[WARNING] Could not save state: {exc}")


def testnet_signed_request(method: str, path: str, params: dict, api_key: str, api_secret: str):
    params = dict(params)
    params["timestamp"] = int(time.time() * 1000)
    query = urllib.parse.urlencode(params)
    sig = hmac.new(api_secret.encode("utf-8"), query.encode("utf-8"), hashlib.sha256).hexdigest()
    url = f"{TESTNET_BASE}{path}?{query}&signature={sig}"
    r = requests.request(method, url, headers={"X-MBX-APIKEY": api_key}, timeout=15)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text}")
    return r.json()


def fetch_closed_1h(symbol: str, limit: int = 260) -> pd.DataFrame:
    r = requests.get(KLINES_URL, params={"symbol": symbol, "interval": "1h", "limit": limit}, timeout=15)
    r.raise_for_status()
    raw = r.json()
    now_ms = int(time.time() * 1000)
    rows = []
    for row in raw:
        if int(row[6]) > now_ms:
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
        columns=["timestamp", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_base"],
    )
    df["datetime_utc"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)


def fetch_live_price(symbol: str) -> float:
    r = requests.get("https://data-api.binance.vision/api/v3/ticker/price", params={"symbol": symbol}, timeout=10)
    r.raise_for_status()
    return float(r.json()["price"])


def calc_order_qty(symbol: str, notional_usd: float, price: float) -> float:
    prec = QTY_PRECISION.get(symbol, 2)
    qty = notional_usd / max(price, 1e-9)
    factor = 10 ** prec
    qty = math.ceil(qty * factor) / factor
    return int(qty) if prec == 0 else round(qty, prec)


def main() -> None:
    parser = argparse.ArgumentParser(description="8-Coin 1h Volatility-Gated Sniper Bot.")
    parser.add_argument("--mode", choices=["paper", "testnet"], default="testnet")
    parser.add_argument("--start-balance", type=float, default=500.0)
    parser.add_argument("--alloc", type=float, default=0.20, help="Fraction of equity per trade (0.20 = 20 pct).")
    parser.add_argument("--max-concurrent", type=int, default=5)
    parser.add_argument("--min-atr", type=float, default=None, help="Override min ATR pct (default from model: 0.012).")
    parser.add_argument("--min-conf", type=float, default=None, help="Override min confidence (default from model: 0.57).")
    parser.add_argument("--once", action="store_true", help="Scan all 8 coins once and exit.")
    parser.add_argument("--max-minutes", type=float, default=0.0, help="Auto-stop cleanly after N minutes (for GitHub Actions).")
    args = parser.parse_args()
    start_wall = time.time()

    bundle_path = Path(__file__).resolve().parent / "artifacts" / "sniper_1h" / "sniper_1h_lgbm.pkl"
    if not bundle_path.exists():
        print(f"ERROR: Model not found at {bundle_path}")
        sys.exit(1)

    with bundle_path.open("rb") as f:
        bundle = pickle.load(f)

    ml = bundle["model_long"]
    ms = bundle["model_short"]
    feature_cols = bundle["feature_cols"]
    universe = bundle["universe"]
    tp_mult = float(bundle["tp_mult"])
    sl_mult = float(bundle["sl_mult"])
    max_hold_h = int(bundle["max_hold_h"])
    min_atr = args.min_atr if args.min_atr is not None else float(bundle["min_atr_pct"])
    min_conf = args.min_conf if args.min_conf is not None else float(bundle["min_conf"])

    api_key = os.environ.get("BINANCE_TESTNET_KEY", "")
    api_secret = os.environ.get("BINANCE_TESTNET_SECRET", "")
    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    tg_chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")

    active_mode = args.mode
    fallback_note = ""
    bal_str = f"${args.start_balance:,.2f} (Paper)"
    if active_mode == "testnet":
        if not api_key or not api_secret:
            active_mode = "paper"
            fallback_note = "\n• Note: No Binance keys set → Live Paper Demo"
        else:
            try:
                bals = testnet_signed_request("GET", "/fapi/v2/balance", {}, api_key, api_secret)
                usdt = next((b for b in bals if b.get("asset") == "USDT"), None)
                bal_str = f"${float(usdt['balance']):,.2f} USDT" if usdt else "Connected"
                print(f"[Binance Demo API Verified] {TESTNET_BASE} | Balance={bal_str}")
            except Exception as exc:
                err_s = str(exc)
                print(f"[WARNING] Binance Demo API unreachable: {err_s}")
                if "451" in err_s or "restricted location" in err_s.lower():
                    active_mode = "paper"
                    fallback_note = "\n• Note: Cloud IP geo-blocked (451) → Live Paper Demo"

    log_dir = Path(__file__).resolve().parent / "artifacts" / "sniper_1h"
    log_dir.mkdir(parents=True, exist_ok=True)
    trades_csv = log_dir / "sniper_trades.csv"
    if not trades_csv.exists():
        with trades_csv.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(
                [
                    "entry_utc", "exit_utc", "symbol", "side", "confidence_pct", "atr_pct",
                    "entry_price", "tp_price", "sl_price", "exit_price", "exit_reason",
                    "net_ret_pct", "pnl_usd", "equity_usd", "wins", "losses", "order_id",
                ]
            )

    state_path = log_dir / "sniper_state.json"
    equity, peak_equity, wins, losses, open_trades = load_state(state_path, args.start_balance)
    last_scanned_hour = 0
    if open_trades:
        print(f"[State Restored] Equity=${equity:.2f} | {wins}W/{losses}L | Open Trades={list(open_trades.keys())}")

    print("=" * 84)
    print(f"8-COIN 1h SNIPER BOT STARTED | Mode={active_mode.upper()} | ATR>={min_atr*100:.1f}% | Conf>={min_conf*100:.0f}%")
    print(f"TP={tp_mult}xATR | SL={sl_mult}xATR | MaxHold={max_hold_h}h | Balance={bal_str}")
    print("=" * 84)

    send_telegram(
        f"🎯 <b>8-Coin 1h Sniper Bot Started</b>\n"
        f"• Mode: <code>{active_mode.upper()}</code>\n"
        f"• Coins: <code>BTC, ETH, SOL, BNB, XRP, ADA, DOGE, LINK</code>\n"
        f"• Gates: <code>ATR &gt;= {min_atr*100:.1f}%</code> | <code>Conf &gt;= {min_conf*100:.0f}%</code>\n"
        f"• TP/SL: <code>{tp_mult}x / {sl_mult}x ATR</code> | Balance: <b>{bal_str}</b>{fallback_note}",
        tg_token,
        tg_chat_id,
    )

    while True:
        try:
            # 1. Monitor any open trades every 5 minutes for TP / SL / 24h Time Exit
            now_ts = int(time.time())
            for sym in list(open_trades.keys()):
                tr = open_trades[sym]
                live_p = fetch_live_price(sym)
                side = tr["side"]
                exit_reason = None

                if side == "LONG":
                    if live_p >= tr["tp"]:
                        exit_reason = "TP_HIT"
                    elif live_p <= tr["sl"]:
                        exit_reason = "SL_HIT"
                else:
                    if live_p <= tr["tp"]:
                        exit_reason = "TP_HIT"
                    elif live_p >= tr["sl"]:
                        exit_reason = "SL_HIT"

                if exit_reason is None and (now_ts - tr["entry_ts"]) >= max_hold_h * 3600:
                    exit_reason = "TIME_24H"

                if exit_reason:
                    ep = tr["entry_price"]
                    raw_r = ((live_p - ep) / ep) if side == "LONG" else ((ep - live_p) / ep)
                    net_r = raw_r - 0.0004  # 0.04% Maker benchmark
                    pnl_usd = tr["notional_usd"] * net_r
                    equity += pnl_usd
                    peak_equity = max(peak_equity, equity)

                    if active_mode == "testnet" and tr.get("qty"):
                        close_side = "SELL" if side == "LONG" else "BUY"
                        try:
                            testnet_signed_request(
                                "POST",
                                "/fapi/v1/order",
                                {
                                    "symbol": sym,
                                    "side": close_side,
                                    "type": "MARKET",
                                    "quantity": tr["qty"],
                                    "reduceOnly": "true",
                                },
                                api_key,
                                api_secret,
                            )
                        except Exception as exc:
                            alert_error(f"Sniper Close Order Error ({sym})", exc, tg_token, tg_chat_id)

                    if net_r > 0:
                        wins += 1
                    else:
                        losses += 1
                    tot = wins + losses
                    wr = wins / tot * 100.0
                    exit_dt = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

                    with trades_csv.open("a", encoding="utf-8", newline="") as f:
                        csv.writer(f).writerow(
                            [
                                tr["entry_dt"], exit_dt, sym, side, tr["conf_pct"], tr["atr_pct"],
                                round(ep, 4), round(tr["tp"], 4), round(tr["sl"], 4), round(live_p, 4),
                                exit_reason, round(net_r * 100.0, 3), round(pnl_usd, 2),
                                round(equity, 2), wins, losses, tr["order_id"],
                            ]
                        )

                    icon = "✅" if net_r > 0 else "❌"
                    print(
                        f"  {icon} CLOSED {sym} {side} ({exit_reason}) | {ep:.4f} -> {live_p:.4f} "
                        f"({net_r*100:+.2f}% / ${pnl_usd:+.2f}) | Equity=${equity:.2f} | {wins}W/{losses}L ({wr:.1f}%)"
                    )
                    send_telegram(
                        f"{icon} <b>CLOSED {sym} {side} ({exit_reason})</b>\n"
                        f"• Entry → Exit: <code>{ep:.4f} → {live_p:.4f}</code> ({net_r*100:+.2f}%)\n"
                        f"• PnL: <b>${pnl_usd:+.2f}</b> | Demo Equity: <b>${equity:.2f}</b>\n"
                        f"• Score: <b>{wins}W / {losses}L ({wr:.1f}%)</b>",
                        tg_token,
                        tg_chat_id,
                    )
                    del open_trades[sym]
                    save_state(state_path, equity, peak_equity, wins, losses, open_trades)

            # 2. Scan all 8 coins once per new closed 1h candle
            btc_df = fetch_closed_1h("BTCUSDT", limit=260)
            cur_hour_ts = int(btc_df["timestamp"].iloc[-1])

            if cur_hour_ts > last_scanned_hour:
                last_scanned_hour = cur_hour_ts
                cur_dt = btc_df["datetime_utc"].iloc[-1].strftime("%Y-%m-%d %H:%M UTC")
                passed_vol = 0
                best_scan = ("NONE", 0.0, 0.0, "NONE")

                for sym in universe:
                    df = btc_df if sym == "BTCUSDT" else fetch_closed_1h(sym, limit=260)
                    if len(df) < 220:
                        continue
                    atr_arr = compute_atr(df, 14)
                    cur_close = float(df["close"].iloc[-1])
                    cur_atr = float(atr_arr[-1])
                    cur_ap = cur_atr / max(cur_close, 1e-9)

                    if cur_ap >= min_atr:
                        passed_vol += 1

                    feat_df = build_rich_features(df, btc_ref=btc_df if sym != "BTCUSDT" else None)
                    X_last = feat_df.iloc[[-1]][feature_cols].to_numpy(dtype=np.float32)
                    p_l = float(ml.predict(X_last)[0])
                    p_s = float(ms.predict(X_last)[0])
                    best_p = max(p_l, p_s)
                    best_side = "LONG" if p_l >= p_s else "SHORT"

                    if best_p > best_scan[1]:
                        best_scan = (sym, best_p, cur_ap, best_side)

                    if sym in open_trades or len(open_trades) >= args.max_concurrent:
                        continue

                    if cur_ap >= min_atr and best_p >= min_conf:
                        cur_dd = (peak_equity - equity) / max(peak_equity, 1e-9)
                        scale = 0.5 if cur_dd > 0.10 else 1.0
                        notional = max(105.0, equity * args.alloc * scale) if active_mode == "testnet" else equity * args.alloc * scale
                        tp_p = cur_close + tp_mult * cur_atr if best_side == "LONG" else cur_close - tp_mult * cur_atr
                        sl_p = cur_close - sl_mult * cur_atr if best_side == "LONG" else cur_close + sl_mult * cur_atr

                        order_id = "PAPER"
                        qty = None
                        if active_mode == "testnet":
                            qty = calc_order_qty(sym, notional, cur_close)
                            ord_side = "BUY" if best_side == "LONG" else "SELL"
                            try:
                                res = testnet_signed_request(
                                    "POST",
                                    "/fapi/v1/order",
                                    {"symbol": sym, "side": ord_side, "type": "MARKET", "quantity": qty},
                                    api_key,
                                    api_secret,
                                )
                                order_id = str(res.get("orderId", "TESTNET"))
                            except Exception as exc:
                                alert_error(f"Sniper Entry Order Error ({sym} {best_side})", exc, tg_token, tg_chat_id)
                                continue

                        open_trades[sym] = {
                            "entry_ts": now_ts,
                            "entry_dt": cur_dt,
                            "side": best_side,
                            "entry_price": cur_close,
                            "tp": tp_p,
                            "sl": sl_p,
                            "conf_pct": round(best_p * 100.0, 2),
                            "atr_pct": round(cur_ap * 100.0, 2),
                            "notional_usd": notional,
                            "qty": qty,
                            "order_id": order_id,
                        }
                        save_state(state_path, equity, peak_equity, wins, losses, open_trades)
                        arrow = "🟢 ▲ LONG" if best_side == "LONG" else "🔴 ▼ SHORT"
                        print(
                            f"[{cur_dt}] *** SNIPER ENTRY: {sym} {best_side} *** | Price={cur_close:.4f} | "
                            f"TP={tp_p:.4f} | SL={sl_p:.4f} | ATR={cur_ap*100:.2f}% | Conf={best_p*100:.1f}% | Order={order_id}"
                        )
                        send_telegram(
                            f"{arrow} <b>{sym} (1h Sniper)</b>\n"
                            f"• Entry: <b>${cur_close:,.4f}</b>\n"
                            f"• Take Profit: <code>${tp_p:,.4f}</code> (+{tp_mult*cur_ap*100:.2f}%)\n"
                            f"• Stop Loss: <code>${sl_p:,.4f}</code> (-{sl_mult*cur_ap*100:.2f}%)\n"
                            f"• Conf: <b>{best_p*100:.2f}%</b> | ATR: <code>{cur_ap*100:.2f}%</code> | Order: <code>{order_id}</code>",
                            tg_token,
                            tg_chat_id,
                        )

                # Hourly status summary on Telegram
                tot = wins + losses
                wr_s = f"{wins/tot*100:.1f}%" if tot else "0.0%"
                print(
                    f"[{cur_dt}] Hourly Scan Done | Vol-Active Coins={passed_vol}/8 | "
                    f"Top Signal={best_scan[0]} {best_scan[3]} ({best_scan[1]*100:.1f}%, ATR={best_scan[2]*100:.2f}%) | "
                    f"Open={len(open_trades)} | Equity=${equity:.2f}"
                )
                send_telegram(
                    f"💓 <b>1h Sniper Status ({cur_dt})</b>\n"
                    f"• Active Vol Coins (ATR&gt;={min_atr*100:.1f}%): <b>{passed_vol}/8</b>\n"
                    f"• Top Signal: <code>{best_scan[0]} {best_scan[3]}</code> (<b>{best_scan[1]*100:.1f}%</b>, ATR={best_scan[2]*100:.2f}%)\n"
                    f"• Open Positions: <b>{len(open_trades)}/{args.max_concurrent}</b>\n"
                    f"• Score: <b>{wins}W/{losses}L ({wr_s})</b> | Demo Equity: <b>${equity:.2f}</b>",
                    tg_token,
                    tg_chat_id,
                )

            if args.once:
                break
            if args.max_minutes > 0 and (time.time() - start_wall) >= args.max_minutes * 60.0:
                print(f"Reached --max-minutes={args.max_minutes:.0f}. Exiting cleanly for next shift.")
                send_telegram(
                    f"🔄 <b>1h Sniper Shift Complete</b>\n"
                    f"• Score this shift: <b>{wins}W/{losses}L</b> | Equity: <b>${equity:.2f}</b>\n"
                    f"• Next 5h shift starting automatically.",
                    tg_token,
                    tg_chat_id,
                )
                break

            time.sleep(300)  # Check TP/SL every 5 minutes

        except KeyboardInterrupt:
            print("\nSniper bot stopped by user.")
            break
        except Exception as exc:
            alert_error("1h Sniper Runtime Error", exc, tg_token, tg_chat_id)
            if args.once:
                break
            time.sleep(30)


if __name__ == "__main__":
    main()
