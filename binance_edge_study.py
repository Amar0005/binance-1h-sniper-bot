#!/usr/bin/env python3
"""
Pull REAL BTC/USDT historical OHLCV + Order-Flow data from Binance Public API
(no API key required) and run rigorous out-of-sample edge discovery across
1m, 5m, 15m, and 1h timeframes:
  1. Autocorrelation & microstructure comparison vs Olymp Trade OTC
  2. LightGBM Direction Classifier with Order-Flow (Taker Buy Ratio, Volume Shock,
     Trade Size, VWAP) evaluated across confidence thresholds
  3. Realistic Spot/Futures Risk-Reward (1:2 R:R with ATR Stop-Loss / Take-Profit
     and 0.1% trading fees) out-of-sample backtest!
"""

import math
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests

import config
from features import build_lgbm_features

warnings.filterwarnings("ignore")

BINANCE_ENDPOINTS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
]
DATA_OUT = config.PROJECT_DIR / "data_binance"


def fetch_binance_klines(symbol: str, interval: str, total_candles: int = 15000) -> pd.DataFrame:
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_OUT / f"{symbol}_{interval}.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        if len(df) >= int(total_candles * 0.9):
            df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True)
            print(f"[{interval}] Loaded cached {len(df):,} rows from {csv_path}")
            return df

    endpoint = None
    for url in BINANCE_ENDPOINTS:
        try:
            r = requests.get(url, params={"symbol": symbol, "interval": interval, "limit": 5}, timeout=10)
            if r.status_code == 200:
                endpoint = url
                break
        except Exception:
            continue
    if not endpoint:
        raise RuntimeError("Could not reach Binance public klines API.")

    print(f"[{interval}] Downloading ~{total_candles:,} real {symbol} candles from {endpoint}...")
    all_rows = []
    end_time = None

    while len(all_rows) < total_candles:
        params = {"symbol": symbol, "interval": interval, "limit": 1000}
        if end_time is not None:
            params["endTime"] = end_time
        r = requests.get(endpoint, params=params, timeout=20)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        all_rows.extend(batch)
        oldest_open_ms = int(batch[0][0])
        end_time = oldest_open_ms - 1
        if len(batch) < 1000:
            break
        time.sleep(0.08)

    # Deduplicate & sort ascending
    by_ts = {}
    for row in all_rows:
        ts_sec = int(row[0]) // 1000
        by_ts[ts_sec] = (
            ts_sec,
            float(row[1]),  # open
            float(row[2]),  # high
            float(row[3]),  # low
            float(row[4]),  # close
            float(row[5]),  # volume (BTC)
            float(row[7]),  # quote_volume (USDT)
            int(row[8]),    # trades count
            float(row[9]),  # taker_buy_base (BTC bought aggressively)
        )

    sorted_vals = [by_ts[k] for k in sorted(by_ts.keys())][-total_candles:]
    df = pd.DataFrame(
        sorted_vals,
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
    df.to_csv(csv_path, index=False)
    print(f"[{interval}] Saved {len(df):,} candles ({df['datetime_utc'].iloc[0]} -> {df['datetime_utc'].iloc[-1]})")
    return df


def build_binance_features(df: pd.DataFrame) -> pd.DataFrame:
    base_feats, _ = build_lgbm_features(df)
    eps = 1e-9

    vol = df["volume"].astype("float64")
    qvol = df["quote_volume"].astype("float64")
    trades = df["trades"].astype("float64")
    tbuy = df["taker_buy_base"].astype("float64")
    close = df["close"].astype("float64")

    extra = {}
    # 1. Order-flow aggression (Taker Buy Ratio: >0.5 means aggressive buyers dominate)
    tbr = tbuy / (vol + eps)
    extra["taker_buy_ratio"] = tbr
    extra["taker_buy_ratio_ma5"] = tbr.rolling(5, min_periods=5).mean()
    extra["taker_buy_ratio_ma20"] = tbr.rolling(20, min_periods=20).mean()
    extra["taker_buy_imbalance"] = (2.0 * tbuy - vol) / (vol + eps)
    extra["taker_imbalance_sum5"] = extra["taker_buy_imbalance"].rolling(5, min_periods=5).sum()

    # 2. Relative volume & trade intensity shocks
    for w in [10, 30, 60]:
        extra[f"rel_vol_{w}"] = vol / (vol.rolling(w, min_periods=w).mean() + eps)
        extra[f"rel_trades_{w}"] = trades / (trades.rolling(w, min_periods=w).mean() + eps)

    # 3. Average trade size (whale vs retail proxy)
    avg_sz = qvol / (trades + eps)
    extra["avg_trade_size_rel20"] = avg_sz / (avg_sz.rolling(20, min_periods=20).mean() + eps)

    # 4. Rolling VWAP distance
    for w in [20, 60]:
        vwap = qvol.rolling(w, min_periods=w).sum() / (vol.rolling(w, min_periods=w).sum() + eps)
        extra[f"close_over_vwap_{w}"] = (close / (vwap + eps)) - 1.0

    # 5. Signed volume flow (OBV delta normalized)
    ret_sign = np.sign(close.diff(1)).fillna(0.0)
    signed_vol = ret_sign * vol
    extra["obv_flow_10"] = signed_vol.rolling(10, min_periods=10).sum() / (vol.rolling(10, min_periods=10).sum() + eps)
    extra["obv_flow_30"] = signed_vol.rolling(30, min_periods=30).sum() / (vol.rolling(30, min_periods=30).sum() + eps)

    extra_df = pd.DataFrame(extra, index=df.index).astype("float32")
    return pd.concat([base_feats, extra_df], axis=1)


def simulate_rr_trades(
    df_test: pd.DataFrame,
    probs: np.ndarray,
    conf_thr: float = 0.55,
    sl_atr_mult: float = 1.0,
    tp_atr_mult: float = 2.0,
    fee_rt_pct: float = 0.001,  # 0.1% round-trip fee
    max_hold: int = 24,
) -> dict:
    """
    Realistic Spot/Futures 1:2 Risk-Reward backtest with ATR Stop-Loss & Take-Profit.
    One open position at a time (no overlapping trades).
    """
    close = df_test["close"].to_numpy(dtype=np.float64)
    high = df_test["high"].to_numpy(dtype=np.float64)
    low = df_test["low"].to_numpy(dtype=np.float64)

    # ATR(14)
    prev_c = np.roll(close, 1)
    prev_c[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    atr = pd.Series(tr).rolling(14, min_periods=1).mean().to_numpy()

    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    wins = 0
    losses = 0
    i = 0
    n = len(close)

    while i < n - max_hold - 1:
        p = probs[i]
        conf = max(p, 1.0 - p)
        if conf < conf_thr or atr[i] <= 0:
            i += 1
            continue

        is_long = p >= 0.5
        entry = close[i]
        sl_dist = sl_atr_mult * atr[i]
        tp_dist = tp_atr_mult * atr[i]

        exit_ret = None
        exit_j = i + max_hold
        for j in range(i + 1, min(n, i + max_hold + 1)):
            if is_long:
                if low[j] <= entry - sl_dist:
                    exit_ret = -(sl_dist / entry)
                    exit_j = j
                    break
                if high[j] >= entry + tp_dist:
                    exit_ret = +(tp_dist / entry)
                    exit_j = j
                    break
            else:
                if high[j] >= entry + sl_dist:
                    exit_ret = -(sl_dist / entry)
                    exit_j = j
                    break
                if low[j] <= entry - tp_dist:
                    exit_ret = +(tp_dist / entry)
                    exit_j = j
                    break

        if exit_ret is None:
            exit_price = close[min(n - 1, i + max_hold)]
            exit_ret = ((exit_price - entry) / entry) if is_long else ((entry - exit_price) / entry)

        net_ret = exit_ret - fee_rt_pct
        equity *= (1.0 + net_ret)
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak)
        if net_ret > 0:
            wins += 1
        else:
            losses += 1
        i = exit_j + 1

    total = wins + losses
    return {
        "trades": total,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round(wins / total * 100.0, 2) if total else 0.0,
        "net_return_pct": round((equity - 1.0) * 100.0, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
    }


def evaluate_binance_tf(interval: str, total_candles: int) -> None:
    df = fetch_binance_klines("BTCUSDT", interval, total_candles=total_candles)
    close = df["close"].astype("float64")
    ret1 = np.log(close.clip(lower=1e-9)).diff(1)
    ac1 = float(ret1.autocorr(lag=1))
    ac2 = float(ret1.autocorr(lag=2))
    ac3 = float(ret1.autocorr(lag=3))

    feat_df = build_binance_features(df)
    y = (close.shift(-1) > close).astype(np.float32).to_numpy()

    start = 110
    end = len(df) - 1
    X_all = feat_df.iloc[start:end].to_numpy(dtype=np.float32)
    y_all = y[start:end]
    m = len(y_all)

    tr_end = int(m * 0.70)
    va_end = int(m * 0.85)

    dtr = lgb.Dataset(X_all[:tr_end], label=y_all[:tr_end], feature_name=list(feat_df.columns))
    dva = lgb.Dataset(X_all[tr_end:va_end], label=y_all[tr_end:va_end], reference=dtr)

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 60,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_jobs": -1,
        "verbose": -1,
        "seed": 42,
    }
    model = lgb.train(
        params,
        dtr,
        num_boost_round=500,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )

    X_te, y_te = X_all[va_end:], y_all[va_end:]
    probs = model.predict(X_te)
    conf = np.maximum(probs, 1.0 - probs)
    correct = ((probs >= 0.5) == (y_te == 1.0))

    print(f"\n{'='*78}")
    print(f"BINANCE REAL BTCUSDT [{interval}] | Rows={len(df):,} | Test={len(y_te):,} | BestIter={model.best_iteration}")
    print(f"Autocorrelation: lag1={ac1:+.5f}, lag2={ac2:+.5f}, lag3={ac3:+.5f}")
    print(f"{'-'*78}")
    print(f"{'Confidence':>12s} | {'Trades':>8s} | {'Coverage':>8s} | {'WinRate%':>8s} | {'z vs 50%':>9s}")
    for thr in [0.50, 0.52, 0.54, 0.56, 0.58, 0.60]:
        mask = conf >= thr
        cnt = int(mask.sum())
        if cnt < 20:
            continue
        wins = int(correct[mask].sum())
        wr = wins / cnt * 100.0
        cov = cnt / len(y_te) * 100.0
        z50 = (wins / cnt - 0.5) / math.sqrt(0.25 / cnt)
        print(f"  >= {thr*100:5.1f}% | {cnt:8,d} | {cov:7.2f}% | {wr:7.2f}% | {z50:+9.2f}")

    # Test 1:2 Risk-Reward Spot/Futures backtest on unseen test slice
    df_test = df.iloc[start + va_end : end].reset_index(drop=True)
    print("  1:2 Risk/Reward (1xATR SL, 2xATR TP, 0.1% fee) Out-of-Sample:")
    for thr in [0.50, 0.53, 0.55]:
        rr = simulate_rr_trades(df_test, probs, conf_thr=thr)
        if rr["trades"] >= 10:
            print(
                f"    thr>={thr*100:.0f}% | trades={rr['trades']:4d} | WinRate={rr['win_rate_pct']:5.2f}% | "
                f"NetReturn={rr['net_return_pct']:+7.2f}% | MaxDD={rr['max_dd_pct']:5.2f}%"
            )

    imp = sorted(
        zip(feat_df.columns, model.feature_importance(importance_type="gain")),
        key=lambda x: x[1],
        reverse=True,
    )[:5]
    print("  Top Features:", ", ".join(f"{k}({v:.0f})" for k, v in imp))


def main() -> None:
    for interval, n_candles in [("1m", 20000), ("5m", 20000), ("15m", 20000), ("1h", 20000)]:
        evaluate_binance_tf(interval, n_candles)


if __name__ == "__main__":
    main()
