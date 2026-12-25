"""Central configuration for BTCUSD_OTC multi-timeframe forecasting."""

from pathlib import Path

DATA_DIR = Path(r"C:\Users\MTM\Downloads\BTCUSD_OTC_ALL")
PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"

ALL_TIMEFRAMES = ["5s", "10s", "15s", "20s", "30s", "1m"]

TIMEFRAME_SECONDS = {
    "5s": 5,
    "10s": 10,
    "15s": 15,
    "20s": 20,
    "30s": 30,
    "1m": 60,
}

TIMEFRAME_PANDAS_FREQ = {
    "5s": "5s",
    "10s": "10s",
    "15s": "15s",
    "20s": "20s",
    "30s": "30s",
    "1m": "1min",
}

# Modeling defaults (tuned for NVIDIA Quadro P1000 4 GB VRAM)
CONTEXT_LENGTH = 128
HORIZON = 12  # Predict next 12 candles (+1 candle used for Up/Down direction)
DEFAULT_MAX_ROWS = 250_000  # Use most recent 250k rows per timeframe by default (0 = all rows)

# Chronological split ratios (strictly no shuffling / no leakage)
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

# Number of evaluation windows for Chronos-2 & Ensemble comparison on Val / Test
DEFAULT_EVAL_WINDOWS = 100


def csv_path_for(tf: str) -> Path:
    return DATA_DIR / f"BTCUSD_OTC_{tf}_FULL.csv"
