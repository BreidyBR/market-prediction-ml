import numpy as np
import pandas as pd
import pytest

from src.features import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_dataset,
    build_features,
    build_target,
    compute_rsi,
)


@pytest.fixture
def market_data() -> pd.DataFrame:
    """Synthetic daily prices with a fixed seed, long enough for every rolling window."""
    rng = np.random.default_rng(42)
    n_days = 300
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n_days)))
    index = pd.bdate_range("2020-01-01", periods=n_days)
    return pd.DataFrame(
        {
            "Open": close * (1 + rng.normal(0, 0.002, n_days)),
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, n_days).astype(float),
        },
        index=index,
    )


def test_target_is_next_day_direction():
    data = pd.DataFrame({"Close": [10.0, 11.0, 10.0, 12.0, 13.0]})
    target = build_target(data)
    assert target.iloc[:4].tolist() == [1.0, 0.0, 1.0, 1.0]
    assert np.isnan(target.iloc[-1])


def test_features_do_not_use_future_data(market_data):
    """Features of day t must be identical if every later day is removed."""
    full_features = build_features(market_data)
    for t in [60, 120, 200, 299]:
        truncated_features = build_features(market_data.iloc[: t + 1])
        pd.testing.assert_series_equal(
            truncated_features.iloc[-1],
            full_features.iloc[t],
            check_names=False,
        )


def test_changing_future_prices_does_not_change_past_features(market_data):
    original = build_features(market_data)
    modified_data = market_data.copy()
    modified_data.iloc[200:, modified_data.columns.get_loc("Close")] *= 3
    modified = build_features(modified_data)
    pd.testing.assert_frame_equal(original.iloc[:200], modified.iloc[:200])


def test_ret_1d_matches_manual_calculation(market_data):
    features = build_features(market_data)
    expected = market_data["Close"].iloc[10] / market_data["Close"].iloc[9] - 1
    assert features["ret_1d"].iloc[10] == pytest.approx(expected)


def test_rsi_stays_between_0_and_100(market_data):
    rsi = compute_rsi(market_data["Close"]).dropna()
    assert len(rsi) > 0
    assert rsi.between(0, 100).all()


def test_dataset_has_no_missing_values_and_expected_columns(market_data):
    dataset = build_dataset(market_data)
    assert list(dataset.columns) == FEATURE_COLUMNS + [TARGET_COLUMN]
    assert not dataset.isna().any().any()
    assert set(dataset[TARGET_COLUMN].unique()) <= {0.0, 1.0}


def test_dataset_drops_last_day_without_target(market_data):
    dataset = build_dataset(market_data)
    assert dataset.index.max() < market_data.index.max()
