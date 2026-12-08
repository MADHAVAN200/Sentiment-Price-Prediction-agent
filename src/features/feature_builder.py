"""Combines aligned sentiment, technicals, and S/R proximity into the modeling panel."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config.assets import AssetSpec
from src.features.aligner import align_sentiment_to_bars
from src.features.technicals import SupportResistanceResult, add_technical_indicators, compute_support_resistance
from src.ingestion.schemas import NewsArticle, SocialPost
from src.sentiment.analyzer import ScoredItem

TECHNICAL_FEATURES: List[str] = [
    "return_1d",
    "momentum_3d",
    "momentum_5d",
    "price_vs_ema10",
    "price_vs_ema20",
    "rsi_14",
    "macd_hist_pct",
    "atr_pct",
    "bb_position",
    "volatility_10d",
    "volume_ratio_20",
    "intraday_range_pct",
    "is_hkex",
]

SENTIMENT_FEATURES: List[str] = [
    "social_mentions",
    "social_distinct_sources",
    "social_sentiment_mean",
    "social_sentiment_weighted",
    "social_sentiment_std",
    "social_bull_ratio",
    "social_bear_ratio",
    "log_social_engagement",
    "log_social_views",
    "log_author_followers",
    "news_count",
    "news_sentiment_weighted",
    "composite_sentiment",
    "composite_sentiment_ma3",
    "sentiment_momentum_3d",
    "mention_surge_z",
    "source_1_sentiment",
    "source_2_sentiment",
    "source_3_sentiment",
    "has_sentiment_data",
]

ALL_FEATURES: List[str] = TECHNICAL_FEATURES + SENTIMENT_FEATURES


def build_modeling_panel(
    market_data: Dict[str, pd.DataFrame],
    assets: List[AssetSpec],
    posts: List[SocialPost],
    articles: List[NewsArticle],
    post_scores: Dict[str, ScoredItem],
    news_scores: Dict[str, ScoredItem],
) -> Tuple[pd.DataFrame, Dict[str, SupportResistanceResult]]:
    """Build unified causal panel DataFrame across all assets + latest S/R levels per ticker."""
    asset_frames: List[pd.DataFrame] = []
    sr_map: Dict[str, SupportResistanceResult] = {}

    for asset in assets:
        raw_df = market_data[asset.ticker]
        tech_df = add_technical_indicators(raw_df)
        sr_map[asset.ticker] = compute_support_resistance(tech_df, asset.ticker)

        aligned = align_sentiment_to_bars(
            ticker=asset.ticker,
            exchange=asset.exchange,
            price_df=tech_df,
            posts=posts,
            articles=articles,
            post_scores=post_scores,
            news_scores=news_scores,
        )
        aligned["is_hkex"] = 1.0 if asset.exchange == "HKEX" else 0.0
        aligned["log_social_engagement"] = np.log1p(aligned["social_engagement_total"].clip(lower=0))
        aligned["log_social_views"] = np.log1p(aligned["social_views_total"].clip(lower=0))
        aligned["log_author_followers"] = np.log1p(aligned["social_followers_avg"].clip(lower=0))
        asset_frames.append(aligned)

    panel = pd.concat(asset_frames, ignore_index=True)
    panel = panel.sort_values(["trade_date", "ticker"]).reset_index(drop=True)

    # Clean numeric NaNs in feature columns
    for col in ALL_FEATURES:
        if col not in panel.columns:
            panel[col] = 0.0
        panel[col] = panel[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return panel, sr_map
