"""Tests for technical indicators and multi-method Support & Resistance engine."""

import numpy as np
import pandas as pd

from src.features.technicals import add_technical_indicators, compute_support_resistance


def test_support_resistance_ordering_and_bounds():
    rng = np.random.default_rng(7)
    n = 70
    dates = pd.date_range("2026-09-01", periods=n, freq="B")
    base = 100.0 + np.cumsum(rng.normal(0.05, 1.4, size=n))
    df = pd.DataFrame(
        {
            "trade_date": dates,
            "open": base + rng.normal(0, 0.4, size=n),
            "high": base + np.abs(rng.normal(1.2, 0.5, size=n)),
            "low": base - np.abs(rng.normal(1.2, 0.5, size=n)),
            "close": base,
            "volume": rng.integers(1_000_000, 5_000_000, size=n),
            "log_return_1d": np.insert(np.diff(np.log(base)), 0, 0.0),
        }
    )

    tech_df = add_technical_indicators(df)
    sr = compute_support_resistance(tech_df, ticker="0700.HK")

    assert sr.atr_14 > 0
    assert sr.secondary_support <= sr.nearest_support < sr.current_price
    assert sr.current_price < sr.nearest_resistance <= sr.secondary_resistance
    assert sr.value_area_low <= sr.volume_poc <= sr.value_area_high
    assert sr.risk_reward_ratio > 0
    assert 0.0 <= tech_df["rsi_14"].iloc[-1] <= 100.0
