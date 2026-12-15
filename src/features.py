from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

FEATURE_COLUMNS = [
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "sma_10_ratio",
    "sma_50_ratio",
    "rsi_14",
    "volatility_21d",
    "range_pct",
    "volume_ratio_20d",
]
TARGET_COLUMN = "target"


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder's smoothing), from 0 to 100.

    Each value uses only the current and past closes.
    """
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    relative_strength = avg_gain / avg_loss
    return 100 - 100 / (1 + relative_strength)


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """Build model inputs from OHLCV data.

    The row of day t only uses information available at the close of day t.
    The first rows contain NaN while the rolling windows fill up.
    """
    close = data["Close"]
    daily_return = close.pct_change()

    features = pd.DataFrame(index=data.index)
    features["ret_1d"] = daily_return
    features["ret_5d"] = close.pct_change(5)
    features["ret_20d"] = close.pct_change(20)
    features["sma_10_ratio"] = close / close.rolling(10).mean() - 1
    features["sma_50_ratio"] = close / close.rolling(50).mean() - 1
    features["rsi_14"] = compute_rsi(close, period=14)
    features["volatility_21d"] = daily_return.rolling(21).std()
    features["range_pct"] = (data["High"] - data["Low"]) / close
    features["volume_ratio_20d"] = data["Volume"] / data["Volume"].rolling(20).mean() - 1

    return features[FEATURE_COLUMNS]


def build_target(data: pd.DataFrame) -> pd.Series:
    """Direction of the next day: 1 if tomorrow's close is higher than today's, else 0.

    The last row has no next day, so its target is NaN.
    """
    close = data["Close"]
    next_close = close.shift(-1)
    target = (next_close > close).astype(float)
    target[next_close.isna()] = float("nan")
    target.name = TARGET_COLUMN
    return target


def build_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Features and target together, without incomplete rows."""
    dataset = build_features(data).join(build_target(data))
    return dataset.dropna()


def main() -> None:
    """Read the raw data defined in config.yaml and save the modeling dataset."""
    from src.data import load_config  # imported here so tests do not need yfinance

    settings = load_config()["data"]
    ticker = settings["ticker"]
    interval = settings["interval"]

    raw_path = RAW_DATA_DIR / f"{ticker}_{interval}.csv"
    data = pd.read_csv(raw_path, index_col="Date", parse_dates=True)

    dataset = build_dataset(data)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSED_DATA_DIR / f"{ticker}_{interval}_features.csv"
    dataset.to_csv(output_path, index=True)

    print(f"{ticker}: {len(dataset)} rows, {dataset.index.min().date()} to {dataset.index.max().date()}")
    print(f"Days with target = 1: {dataset[TARGET_COLUMN].mean():.1%}")
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
