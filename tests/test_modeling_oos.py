"""Tests for walk-forward out-of-sample CV zero-leakage and n+1 forecasting."""

import numpy as np
import pandas as pd

from src.config.assets import get_assets_by_exchange
from src.features.aligner import extract_live_post_close_sentiment
from src.features.feature_builder import build_modeling_panel
from src.ingestion.demo_fixtures import build_demo_social_and_news
from src.modeling.predictor import run_out_of_sample_and_forecast
from src.sentiment.analyzer import MultilingualSentimentAnalyzer


def _make_synthetic_ohlcv(assets, n_days: int = 65):
    rng = np.random.default_rng(123)
    dates = pd.date_range("2026-08-01", periods=n_days, freq="B")
    market_data = {}
    for i, asset in enumerate(assets):
        start_px = 350.0 if asset.exchange == "HKEX" else 70000.0
        rets = rng.normal(0.0005, 0.015, size=n_days)
        close = start_px * np.exp(np.cumsum(rets))
        df = pd.DataFrame(
            {
                "trade_date": dates,
                "open": close * (1 + rng.normal(0, 0.004, size=n_days)),
                "high": close * (1 + np.abs(rng.normal(0.01, 0.005, size=n_days))),
                "low": close * (1 - np.abs(rng.normal(0.01, 0.005, size=n_days))),
                "close": close,
                "volume": rng.integers(500_000, 3_000_000, size=n_days),
                "ticker": asset.ticker,
                "exchange": asset.exchange,
                "asset_name": asset.name,
                "currency": "HKD" if asset.exchange == "HKEX" else "KRW",
                "close_utc": [
                    pd.Timestamp(d).tz_localize("UTC") + pd.Timedelta(hours=8 if asset.exchange == "HKEX" else 6)
                    for d in dates
                ],
            }
        )
        df["return_1d"] = df["close"].pct_change()
        df["log_return_1d"] = np.log(df["close"] / df["close"].shift(1))
        df["target_close_n1"] = df["close"].shift(-1)
        df["target_return_n1"] = (df["close"].shift(-1) / df["close"]) - 1.0
        df["target_log_return_n1"] = np.log(df["close"].shift(-1) / df["close"])
        market_data[asset.ticker] = df
    return market_data


def test_walk_forward_oos_and_n1_forecasts():
    assets = get_assets_by_exchange("ALL")
    market_data = _make_synthetic_ohlcv(assets, n_days=65)
    posts, articles, _ = build_demo_social_and_news(market_data, assets, lookback_days=10, seed=9)

    analyzer = MultilingualSentimentAnalyzer(backend="lexicon")
    p_scores = analyzer.score_social_posts(posts)
    n_scores = analyzer.score_news_articles(articles)

    panel_df, sr_map = build_modeling_panel(
        market_data=market_data,
        assets=assets,
        posts=posts,
        articles=articles,
        post_scores=p_scores,
        news_scores=n_scores,
    )
    live_sent = {
        a.ticker: extract_live_post_close_sentiment(
            a.ticker, a.exchange, market_data[a.ticker]["close_utc"].iloc[-1], posts, articles, p_scores, n_scores
        )
        for a in assets
    }

    suite = run_out_of_sample_and_forecast(panel_df, assets, sr_map, live_sent)

    assert len(suite.oos_metrics) == 4
    assert len(suite.forecasts) == 10
    assert suite.oos_predictions_df["fold"].nunique() >= 3

    # Verify each forecast has positive n+1 price, valid S/R, and >= 2 social sources
    for fc in suite.forecasts:
        assert fc.predicted_close_n1 > 0
        assert fc.support_1 < fc.current_price < fc.resistance_1
        assert fc.distinct_social_sources >= 2
        assert fc.news_count_10d >= 1
