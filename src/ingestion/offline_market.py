"""Deterministic synthetic market data for offline demonstrations, never live fallback."""
import numpy as np
import pandas as pd
from src.ingestion.market_data import _session_close_utc, exchange_calendar


def synthetic_market_data(assets, lookback_days=90):
    rng = np.random.default_rng(20261209)
    result = {}
    for asset in assets:
        dates = exchange_calendar(asset.exchange).sessions_in_range("2025-01-02", "2026-01-01")[:max(60, lookback_days)]
        close = (350 if asset.exchange == "HKEX" else 70000) * np.exp(np.cumsum(rng.normal(0, .015, len(dates))))
        df = pd.DataFrame({"trade_date": dates, "close": close, "open": close * .999,
            "high": close * 1.012, "low": close * .988, "volume": rng.integers(100000, 2000000, len(dates)),
            "ticker": asset.ticker, "exchange": asset.exchange, "asset_name": asset.name,
            "currency": "HKD" if asset.exchange == "HKEX" else "KRW"})
        df["close_utc"] = [_session_close_utc(d, asset.exchange) for d in dates]
        df["return_1d"] = df.close.pct_change()
        df["log_return_1d"] = np.log(df.close / df.close.shift())
        df["target_close_n1"] = df.close.shift(-1)
        df["target_return_n1"] = df.close.shift(-1) / df.close - 1
        df["target_log_return_n1"] = np.log(df.close.shift(-1) / df.close)
        df["target_available_utc"] = df.close_utc.shift(-1)
        df["target_direction_n1"] = (df.target_return_n1 > 0).astype(float)
        result[asset.ticker] = df
    return result
