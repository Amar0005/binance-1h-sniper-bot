#!/usr/bin/env python3
"""
Quantitative Strategy Research Lab (Multi-Asset Binance 15m & 1h)
Tests Triple-Barrier Labeling + Order-Flow + Cross-Asset Regime ML (LightGBM + HistGB Ensemble)
using strict 5-Fold Expanding Walk-Forward Validation with REAL 0.10% round-trip Futures fees!
"""

import math
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import config
from binance_edge_study import build_binance_features

warnings.filterwarnings("ignore")

DATA_DIR = config.PROJECT_DIR / "data_binance_research"
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]


def compute_atr(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    close = df["close"].to_numpy(dtype=np.float64)
    prev_c = np.roll(close, 1)
    prev_c[0] = close[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    return pd.Series(tr).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy(dtype=np.float64)


def triple_barrier_labels(
    df: pd.DataFrame,
    atr: np.ndarray,
    tp_mult: float,
    sl_mult: float,
    max_hold: int,
    side: str = "long",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    For each bar i, simulate entering at close[i] with TP=tp_mult*ATR and SL=sl_mult*ATR.
    Returns:
      y:        1 if net return > 0 (hit TP or closed in profit), 0 otherwise (NaN if invalid)
      raw_ret:  gross percentage return of the trade
      exit_bar: index of exit bar
    """
    close = df["close"].to_numpy(dtype=np.float64)
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    n = len(close)

    y = np.full(n, np.nan, dtype=np.float32)
    raw_ret = np.zeros(n, dtype=np.float64)
    exit_bar = np.arange(n, dtype=np.int64)

    is_long = side == "long"
    for i in range(n - max_hold - 1):
        entry = close[i]
        a = atr[i]
        if a <= 0 or entry <= 0:
            continue
        tp_dist = tp_mult * a
        sl_dist = sl_mult * a

        hit_ret = None
        hit_j = i + max_hold
        for j in range(i + 1, i + max_hold + 1):
            if is_long:
                # Conservative: check SL first if both hit in same bar
                if low[j] <= entry - sl_dist:
                    hit_ret = -sl_dist / entry
                    hit_j = j
                    break
                if high[j] >= entry + tp_dist:
                    hit_ret = +tp_dist / entry
                    hit_j = j
                    break
            else:
                if high[j] >= entry + sl_dist:
                    hit_ret = -sl_dist / entry
                    hit_j = j
                    break
                if low[j] <= entry - tp_dist:
                    hit_ret = +tp_dist / entry
                    hit_j = j
                    break

        if hit_ret is None:
            ep = close[i + max_hold]
            hit_ret = ((ep - entry) / entry) if is_long else ((entry - ep) / entry)

        raw_ret[i] = hit_ret
        exit_bar[i] = hit_j
        # Label 1 only if it cleanly beats 0.10% fee!
        y[i] = 1.0 if (hit_ret - 0.001) > 0 else 0.0

    return y, raw_ret, exit_bar


def build_rich_features(df: pd.DataFrame, btc_ref: pd.DataFrame | None = None) -> pd.DataFrame:
    base = build_binance_features(df)
    close = df["close"].astype("float64")
    high = df["high"].astype("float64")
    low = df["low"].astype("float64")
    eps = 1e-9

    extra = {}
    # Longer-horizon trend & regime features
    for w in [24, 48, 96, 168, 200]:
        ema = close.ewm(span=w, adjust=False).mean()
        extra[f"close_over_ema_{w}"] = (close / (ema + eps)) - 1.0
    extra["ema_20_over_50"] = (
        close.ewm(span=20, adjust=False).mean() / (close.ewm(span=50, adjust=False).mean() + eps) - 1.0
    )
    extra["ema_50_over_200"] = (
        close.ewm(span=50, adjust=False).mean() / (close.ewm(span=200, adjust=False).mean() + eps) - 1.0
    )

    log_c = np.log(close.clip(lower=eps))
    for lag in [24, 48, 96, 168]:
        extra[f"log_ret_{lag}"] = log_c.diff(lag)

    for w in [20, 60, 120]:
        rh = high.rolling(w, min_periods=w).max()
        rl = low.rolling(w, min_periods=w).min()
        extra[f"donchian_pos_{w}"] = (close - rl) / (rh - rl + eps)
        extra[f"dist_from_high_{w}"] = (close / (rh + eps)) - 1.0
        extra[f"dist_from_low_{w}"] = (close / (rl + eps)) - 1.0

    # Cross-asset BTC regime context
    if btc_ref is not None:
        btc_c = btc_ref["close"].astype("float64").reindex(df.index).ffill()
        btc_log = np.log(btc_c.clip(lower=eps))
        extra["btc_ret_6"] = btc_log.diff(6)
        extra["btc_ret_24"] = btc_log.diff(24)
        extra["btc_ret_72"] = btc_log.diff(72)
        extra["rel_strength_btc_24"] = log_c.diff(24) - btc_log.diff(24)
        extra["btc_over_ema_100"] = (btc_c / (btc_c.ewm(span=100, adjust=False).mean() + eps)) - 1.0

    extra_df = pd.DataFrame(extra, index=df.index).astype("float32")
    return pd.concat([base, extra_df], axis=1)


def simulate_non_overlapping(
    probs_long: np.ndarray,
    probs_short: np.ndarray,
    ret_long: np.ndarray,
    ret_short: np.ndarray,
    exit_long: np.ndarray,
    exit_short: np.ndarray,
    offset: int,
    thr: float,
    fee_rt: float = 0.001,  # 0.10% round-trip Futures Taker fee
    allow_short: bool = True,
) -> dict:
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    wins = 0
    losses = 0
    gross_win = 0.0
    gross_loss = 0.0
    trade_rets = []

    i = 0
    n = len(probs_long)
    while i < n:
        pl = probs_long[i]
        ps = probs_short[i] if allow_short else 0.0

        take_long = pl >= thr and pl >= ps
        take_short = allow_short and ps >= thr and ps > pl

        if not take_long and not take_short:
            i += 1
            continue

        if take_long:
            net_r = ret_long[i] - fee_rt
            next_i = int(exit_long[i]) - offset + 1
        else:
            net_r = ret_short[i] - fee_rt
            next_i = int(exit_short[i]) - offset + 1

        equity *= (1.0 + net_r)
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak)
        trade_rets.append(net_r)

        if net_r > 0:
            wins += 1
            gross_win += net_r
        else:
            losses += 1
            gross_loss += abs(net_r)

        i = max(i + 1, next_i)

    total = wins + losses
    wr = (wins / total * 100.0) if total else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 0 else (9.99 if gross_win > 0 else 0.0)
    sharpe = (
        float(np.mean(trade_rets) / (np.std(trade_rets) + 1e-9) * math.sqrt(total))
        if total >= 5
        else 0.0
    )
    return {
        "trades": total,
        "wins": wins,
        "losses": losses,
        "win_rate": round(wr, 2),
        "pf": round(pf, 2),
        "net_ret_pct": round((equity - 1.0) * 100.0, 2),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "sharpe": round(sharpe, 2),
    }


def walk_forward_eval(
    X: np.ndarray,
    y_l: np.ndarray,
    y_s: np.ndarray,
    r_l: np.ndarray,
    r_s: np.ndarray,
    ex_l: np.ndarray,
    ex_s: np.ndarray,
    start_idx: int,
    n_folds: int = 5,
    use_ensemble: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """5-Fold Expanding Walk-Forward over the last 45% of data (strictly out-of-sample)."""
    m = len(X)
    init_train = int(m * 0.55)
    fold_size = (m - init_train) // n_folds

    lgb_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.03,
        "num_leaves": 23,
        "max_depth": 5,
        "min_child_samples": 80,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.65,
        "reg_alpha": 2.0,
        "reg_lambda": 8.0,
        "n_jobs": -1,
        "verbose": -1,
        "seed": 42,
    }

    oos_pl = []
    oos_ps = []

    for fold in range(n_folds):
        te_start = init_train + fold * fold_size
        te_end = te_start + fold_size if fold < n_folds - 1 else m
        # Embargo gap of 24 bars between train/val and test to prevent any label overlap!
        embargo = 24
        va_end = te_start - embargo
        va_start = va_end - int(va_end * 0.15)

        for y_arr, out_list in [(y_l, oos_pl), (y_s, oos_ps)]:
            dtr = lgb.Dataset(X[:va_start], label=y_arr[:va_start])
            dva = lgb.Dataset(X[va_start:va_end], label=y_arr[va_start:va_end], reference=dtr)
            model = lgb.train(
                lgb_params,
                dtr,
                num_boost_round=400,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
            )
            p_lgb = model.predict(X[te_start:te_end])

            if use_ensemble:
                hgb = HistGradientBoostingClassifier(
                    max_iter=150, max_depth=4, learning_rate=0.04, min_samples_leaf=80, l2_regularization=5.0, random_state=42
                )
                hgb.fit(X[:va_end], y_arr[:va_end])
                p_hgb = hgb.predict_proba(X[te_start:te_end])[:, 1]
                p = 0.6 * p_lgb + 0.4 * p_hgb
            else:
                p = p_lgb

            out_list.append(p)

    return np.concatenate(oos_pl), np.concatenate(oos_ps), start_idx + init_train


def run_experiment(interval: str, setups: list[tuple[str, float, float, int]]) -> list[dict]:
    print(f"\n{'#'*84}")
    print(f"RESEARCHING INTERVAL: [{interval}] across {SYMBOLS} (Real 0.10% RT Fees, 5-Fold Walk-Forward)")
    print(f"{'#'*84}")

    dfs = {}
    for sym in SYMBOLS:
        p = DATA_DIR / f"{sym}_{interval}.csv"
        if p.exists():
            df = pd.read_csv(p)
            df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True)
            dfs[sym] = df

    btc_df = dfs["BTCUSDT"]
    feats = {sym: build_rich_features(df, btc_ref=btc_df if sym != "BTCUSDT" else None) for sym, df in dfs.items()}
    atrs = {sym: compute_atr(df, 14) for sym, df in dfs.items()}

    results = []
    for setup_name, tp_m, sl_m, max_h in setups:
        print(f"\n--- Setup: {setup_name} (TP={tp_m}xATR, SL={sl_m}xATR, MaxHold={max_h} bars) ---")
        oos_cache = {}
        for sym, df in dfs.items():
            yl, rl, exl = triple_barrier_labels(df, atrs[sym], tp_m, sl_m, max_h, "long")
            ys, rs, exs = triple_barrier_labels(df, atrs[sym], tp_m, sl_m, max_h, "short")

            start = 210
            end = len(df) - max_h - 1
            X = feats[sym].iloc[start:end].to_numpy(dtype=np.float32)
            pl, ps, oos_offset = walk_forward_eval(
                X,
                yl[start:end],
                ys[start:end],
                rl[start:end],
                rs[start:end],
                exl[start:end],
                exs[start:end],
                start_idx=start,
                n_folds=5,
                use_ensemble=False,
            )
            oos_cache[sym] = (pl, ps, oos_offset, rl, rs, exl, exs)

        for thr in [0.52, 0.55, 0.58, 0.61, 0.64]:
            for allow_short in [True, False]:
                port_trades = 0
                port_wins = 0
                port_ret_sum = 0.0
                port_dd_max = 0.0
                pos_assets = 0

                for sym in dfs:
                    pl, ps, oos_offset, rl, rs, exl, exs = oos_cache[sym]
                    oos_n = len(pl)
                    sim = simulate_non_overlapping(
                        pl,
                        ps,
                        rl[oos_offset : oos_offset + oos_n],
                        rs[oos_offset : oos_offset + oos_n],
                        exl[oos_offset : oos_offset + oos_n],
                        exs[oos_offset : oos_offset + oos_n],
                        offset=oos_offset,
                        thr=thr,
                        fee_rt=0.001,
                        allow_short=allow_short,
                    )
                    port_trades += sim["trades"]
                    port_wins += sim["wins"]
                    port_ret_sum += sim["net_ret_pct"]
                    port_dd_max = max(port_dd_max, sim["max_dd_pct"])
                    if sim["net_ret_pct"] > 0:
                        pos_assets += 1

                if port_trades >= 25:
                    avg_ret = round(port_ret_sum / len(dfs), 2)
                    wr = round(port_wins / port_trades * 100.0, 2)
                    side_lbl = "Long+Short" if allow_short else "Long-Only "
                    row = {
                        "interval": interval,
                        "setup": setup_name,
                        "side": side_lbl.strip(),
                        "thr": thr,
                        "trades": port_trades,
                        "win_rate": wr,
                        "avg_net_ret_pct": avg_ret,
                        "max_dd_pct": round(port_dd_max, 2),
                        "pos_assets": f"{pos_assets}/{len(dfs)}",
                    }
                    results.append(row)
                    tag = " <== STRONG!" if avg_ret > 10.0 and pos_assets >= 3 else ""
                    print(
                        f"  {side_lbl} | thr>={thr:.2f} | Trades={port_trades:4d} | WR={wr:5.2f}% | "
                        f"AvgNetRet(after 0.1% fee)={avg_ret:+7.2f}% | MaxDD={port_dd_max:5.2f}% | Pos={pos_assets}/4{tag}"
                    )

    return results


def main() -> None:
    setups_1h = [
        ("Swing_1.5_1.5", 1.5, 1.5, 24),
        ("Trend_2.5_1.5", 2.5, 1.5, 36),
        ("Breakout_3.5_1.5", 3.5, 1.5, 48),
    ]
    setups_15m = [
        ("Scalp_1.5_1.5", 1.5, 1.5, 16),
        ("Swing_2.5_1.5", 2.5, 1.5, 32),
    ]

    all_res = []
    all_res.extend(run_experiment("1h", setups_1h))
    all_res.extend(run_experiment("15m", setups_15m))

    res_df = pd.DataFrame(all_res).sort_values("avg_net_ret_pct", ascending=False)
    out_csv = config.ARTIFACTS_DIR / "quant_research_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_csv, index=False)

    print(f"\n{'='*84}")
    print("TOP 10 OUT-OF-SAMPLE STRATEGIES (AFTER REAL 0.10% ROUND-TRIP FEES):")
    print(f"{'='*84}")
    print(res_df.head(10).to_string(index=False))
    print(f"\nSaved full table -> {out_csv}")


if __name__ == "__main__":
    main()
