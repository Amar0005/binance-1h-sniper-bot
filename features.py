"""Leak-free technical, lag, and calendar feature engineering for OHLC data."""

import numpy as np
import pandas as pd


def load_ohlc_csv(csv_path, max_rows: int = 0) -> pd.DataFrame:
    """Load BTCUSD_OTC CSV sorted chronologically; optionally keep the most recent max_rows."""
    df = pd.read_csv(
        csv_path,
        usecols=["timestamp", "datetime_utc", "open", "high", "low", "close"],
        dtype={
            "timestamp": "int64",
            "open": "float32",
            "high": "float32",
            "low": "float32",
            "close": "float32",
        },
    )
    if max_rows and len(df) > max_rows:
        df = df.iloc[-max_rows:].reset_index(drop=True)
    df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True)
    return df


def build_lgbm_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Build strictly causal (past-only) features from OHLC data.
    Returns (features_df, feature_column_names).
    """
    close = df["close"].astype("float64")
    open_ = df["open"].astype("float64")
    high = df["high"].astype("float64")
    low = df["low"].astype("float64")
    eps = 1e-9

    feats = {}

    # 1. Log returns over multiple lags
    log_c = np.log(close.clip(lower=eps))
    ret1 = log_c.diff(1)
    for lag in [1, 2, 3, 5, 10, 15, 30, 60]:
        feats[f"log_ret_{lag}"] = log_c.diff(lag)

    # Lagged 1-step returns
    for k in [1, 2, 3, 4, 5]:
        feats[f"ret1_lag_{k}"] = ret1.shift(k)

    # 2. Candle anatomy
    feats["body_ratio"] = (close - open_) / (close + eps)
    feats["hl_range"] = (high - low) / (close + eps)
    feats["upper_wick"] = (high - np.maximum(open_, close)) / (close + eps)
    feats["lower_wick"] = (np.minimum(open_, close) - low) / (close + eps)
    feats["close_pos_in_bar"] = (close - low) / (high - low + eps)

    # 3. Moving averages & ratios
    for w in [5, 10, 20, 50, 100]:
        sma = close.rolling(w, min_periods=w).mean()
        ema = close.ewm(span=w, adjust=False).mean()
        feats[f"close_over_sma_{w}"] = (close / (sma + eps)) - 1.0
        feats[f"close_over_ema_{w}"] = (close / (ema + eps)) - 1.0

    # 4. Rolling volatility & Bollinger Bands
    for w in [5, 15, 30, 60]:
        feats[f"vol_{w}"] = ret1.rolling(w, min_periods=w).std()

    bb_mid = close.rolling(20, min_periods=20).mean()
    bb_std = close.rolling(20, min_periods=20).std()
    feats["bb_width_20"] = (4.0 * bb_std) / (bb_mid + eps)
    feats["bb_pctb_20"] = (close - (bb_mid - 2.0 * bb_std)) / (4.0 * bb_std + eps)

    # 5. RSI (7 and 14)
    delta = close.diff(1)
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    for w in [7, 14]:
        avg_gain = gain.ewm(alpha=1.0 / w, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1.0 / w, adjust=False).mean()
        rs = avg_gain / (avg_loss + eps)
        feats[f"rsi_{w}"] = 100.0 - (100.0 / (1.0 + rs))

    # 6. MACD (12, 26, 9) normalized by close
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = (ema12 - ema26) / (close + eps)
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    feats["macd"] = macd
    feats["macd_hist"] = macd - macd_sig

    # 7. ATR(14) normalized by close
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    feats["atr_14_ratio"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean() / (close + eps)

    # 8. Cyclical time-of-day features
    dt_col = df["datetime_utc"]
    sec_in_day = (
        dt_col.dt.hour * 3600 + dt_col.dt.minute * 60 + dt_col.dt.second
    ).astype("float64")
    feats["tod_sin"] = np.sin(2.0 * np.pi * sec_in_day / 86400.0)
    feats["tod_cos"] = np.cos(2.0 * np.pi * sec_in_day / 86400.0)
    dow = dt_col.dt.dayofweek.astype("float64")
    feats["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    feats["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    feat_df = pd.DataFrame(feats, index=df.index).astype("float32")
    return feat_df, list(feat_df.columns)
