"""Market OHLCV price bar ingestion via Yahoo Finance with strict UTC session-close alignment."""

from __future__ import annotations

import logging
import time as time_module
from functools import lru_cache
from datetime import datetime, time, timezone
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
import yfinance as yf
import exchange_calendars as xcals

from src.config.assets import ASSETS, EXCHANGE_CONFIG, AssetSpec

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def exchange_calendar(exchange: str):
    return xcals.get_calendar({"HKEX": "XHKG", "KRX": "XKRX"}[exchange])


def _session_close_utc(trading_date: pd.Timestamp, exchange: str) -> pd.Timestamp:
    """Map a local exchange trading date to its exact UTC market-close timestamp.

    HKEX closes at 16:00 HKT (08:00 UTC); KRX closes at 15:30 KST (06:30 UTC).
    """
    return exchange_calendar(exchange).session_close(pd.Timestamp(trading_date).normalize().tz_localize(None))


def fetch_asset_ohlcv(asset: AssetSpec, lookback_days: int = 90) -> pd.DataFrame:
    """Download daily OHLCV bars for a single equity and align timestamps to UTC market close."""
    now = pd.Timestamp.now(tz="UTC")
    start = (now - pd.Timedelta(days=max(lookback_days, 45))).date().isoformat()
    end = (now + pd.Timedelta(days=1)).date().isoformat()
    raw = None
    for attempt in range(3):
        raw = yf.download(asset.ticker, start=start, end=end, interval="1d", auto_adjust=True,
                          progress=False, threads=False, timeout=20)
        if raw is not None and not raw.empty:
            break
        if attempt < 2:
            time_module.sleep(2 ** attempt)
    if raw is None or raw.empty:
        raise RuntimeError(f"Yahoo Finance returned no OHLCV data for {asset.ticker}.")

    # Flatten MultiIndex columns produced by newer yfinance versions
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [col[0] for col in raw.columns]

    df = raw.reset_index().rename(
        columns={
            "Date": "trade_date",
            "Datetime": "trade_date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.tz_localize(None).dt.normalize()
    df = df.sort_values("trade_date").drop_duplicates(subset=["trade_date"]).reset_index(drop=True)
    df = df.dropna(subset=["open", "high", "low", "close"])
    if (df[["open", "high", "low", "close"]] <= 0).any().any() or (df.high < df.low).any():
        raise RuntimeError(f"Invalid OHLC prices for {asset.ticker}")

    df["ticker"] = asset.ticker
    df["exchange"] = asset.exchange
    df["asset_name"] = asset.name
    df["currency"] = EXCHANGE_CONFIG[asset.exchange].currency
    calendar = exchange_calendar(asset.exchange)
    df = df[df.trade_date.apply(calendar.is_session)].copy()
    df["close_utc"] = df["trade_date"].apply(lambda d: _session_close_utc(d, asset.exchange))

    df = df[df["close_utc"] <= pd.Timestamp.now(tz="UTC")].copy().reset_index(drop=True)
    if len(df) < 30:
        raise RuntimeError(f"Insufficient completed market bars for {asset.ticker}")
    df["target_available_utc"] = df["close_utc"].shift(-1)

    # Forward n+1 targets (strictly shifted backward onto row n so row n predicts n+1)
    df["return_1d"] = df["close"].pct_change()
    df["log_return_1d"] = np.log(df["close"] / df["close"].shift(1))
    df["target_close_n1"] = df["close"].shift(-1)
    df["target_return_n1"] = (df["close"].shift(-1) / df["close"]) - 1.0
    df["target_log_return_n1"] = np.log(df["close"].shift(-1) / df["close"])
    df["target_direction_n1"] = (df["target_return_n1"] > 0).astype(float)
    df.loc[df["target_return_n1"].isna(), "target_direction_n1"] = np.nan

    return df


def fetch_all_market_data(
    assets: Iterable[AssetSpec] | None = None,
    lookback_days: int = 90,
) -> Dict[str, pd.DataFrame]:
    """Fetch OHLCV DataFrames for all requested assets."""
    target_assets: List[AssetSpec] = list(assets) if assets is not None else list(ASSETS)
    market_data: Dict[str, pd.DataFrame] = {}
    for asset in target_assets:
        logger.info("Fetching %d-day OHLCV bars for %s (%s)...", lookback_days, asset.ticker, asset.name)
        market_data[asset.ticker] = fetch_asset_ohlcv(asset, lookback_days=lookback_days)
    return market_data
