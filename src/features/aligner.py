"""Strict UTC causal alignment of social posts and Exa news to exchange trading bars."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config.assets import EXCHANGE_CONFIG
from src.ingestion.schemas import NewsArticle, SocialPost
from src.sentiment.analyzer import ScoredItem


def _weighted_avg(values: List[float], weights: List[float]) -> float:
    if not values:
        return 0.0
    w_sum = float(sum(weights))
    if w_sum <= 0:
        return float(np.mean(values))
    return float(sum(v * w for v, w in zip(values, weights)) / w_sum)


def _assign_bar_index(event_utc: datetime, bar_closes_utc: List[pd.Timestamp]) -> int | None:
    """Assign an event timestamp (UTC) to the earliest trading bar closing at or after event_utc.

    If event_utc > bar_closes_utc[-1], returns None (it is post-close live information for n+1!).
    This strictly enforces causality: nothing published after bar_close[t] can leak into bar[t].
    """
    ts = pd.Timestamp(event_utc)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")

    for idx, close_ts in enumerate(bar_closes_utc):
        if ts <= close_ts:
            return idx
    return None


def align_sentiment_to_bars(
    ticker: str,
    exchange: str,
    price_df: pd.DataFrame,
    posts: List[SocialPost],
    articles: List[NewsArticle],
    post_scores: Dict[str, ScoredItem],
    news_scores: Dict[str, ScoredItem],
) -> pd.DataFrame:
    """Align social posts & news articles in UTC to each trading bar in `price_df`.

    Returns a DataFrame indexed identically to `price_df` with causal sentiment features.
    """
    df = price_df.copy().reset_index(drop=True)
    bar_closes = [pd.Timestamp(ts).tz_convert("UTC") if pd.Timestamp(ts).tzinfo else pd.Timestamp(ts).tz_localize("UTC") for ts in df["close_utc"]]
    expected_sources = list(EXCHANGE_CONFIG[exchange].social_sources)

    ticker_posts = [p for p in posts if p.ticker == ticker]
    ticker_news = [a for a in articles if a.ticker == ticker]

    bar_posts: Dict[int, List[SocialPost]] = {i: [] for i in range(len(df))}
    bar_news: Dict[int, List[NewsArticle]] = {i: [] for i in range(len(df))}

    for post in ticker_posts:
        idx = _assign_bar_index(post.created_at_utc, bar_closes)
        if idx is not None:
            bar_posts[idx].append(post)

    for art in ticker_news:
        idx = _assign_bar_index(art.published_at_utc, bar_closes)
        if idx is not None:
            bar_news[idx].append(art)

    rows = []
    for idx in range(len(df)):
        p_list = bar_posts[idx]
        n_list = bar_news[idx]

        p_scores = [post_scores[p.post_id].score for p in p_list if p.post_id in post_scores]
        p_weights = [post_scores[p.post_id].weight for p in p_list if p.post_id in post_scores]

        n_scores = [news_scores[a.article_id].score for a in n_list if a.article_id in news_scores]
        n_weights = [news_scores[a.article_id].weight for a in n_list if a.article_id in news_scores]

        social_mean = float(np.mean(p_scores)) if p_scores else 0.0
        social_weighted = _weighted_avg(p_scores, p_weights)
        news_mean = float(np.mean(n_scores)) if n_scores else 0.0
        news_weighted = _weighted_avg(n_scores, n_weights)

        if p_scores and n_scores:
            composite = 0.70 * social_weighted + 0.30 * news_weighted
        elif p_scores:
            composite = social_weighted
        elif n_scores:
            composite = news_weighted
        else:
            composite = 0.0

        bull_count = sum(1 for s in p_scores if s >= 0.08)
        bear_count = sum(1 for s in p_scores if s <= -0.08)
        total_p = len(p_scores)

        # Source-specific breakdown (source_1 & source_2 per exchange)
        src_metrics = {}
        for s_idx, src_name in enumerate(expected_sources[:3], start=1):
            src_posts = [p for p in p_list if p.source == src_name and p.post_id in post_scores]
            s_vals = [post_scores[p.post_id].score for p in src_posts]
            s_wts = [post_scores[p.post_id].weight for p in src_posts]
            src_metrics[f"source_{s_idx}_mentions"] = len(src_posts)
            src_metrics[f"source_{s_idx}_sentiment"] = _weighted_avg(s_vals, s_wts)

        rows.append(
            {
                "social_mentions": len(p_list),
                "social_distinct_sources": len({p.source for p in p_list}),
                "social_sentiment_mean": social_mean,
                "social_sentiment_weighted": social_weighted,
                "social_sentiment_std": float(np.std(p_scores)) if len(p_scores) > 1 else 0.0,
                "social_bull_ratio": float(bull_count / total_p) if total_p > 0 else 0.0,
                "social_bear_ratio": float(bear_count / total_p) if total_p > 0 else 0.0,
                "social_engagement_total": int(sum(p.likes + p.reposts + p.comments for p in p_list)),
                "social_views_total": int(sum(p.views for p in p_list)),
                "social_followers_avg": float(np.mean([p.author_followers for p in p_list])) if p_list else 0.0,
                "news_count": len(n_list),
                "news_sentiment_mean": news_mean,
                "news_sentiment_weighted": news_weighted,
                "composite_sentiment": float(composite),
                "has_sentiment_data": int((len(p_list) + len(n_list)) > 0),
                **src_metrics,
            }
        )

    sent_df = pd.DataFrame(rows)
    merged = pd.concat([df, sent_df], axis=1)

    # Rolling 3-day & 5-day sentiment momentum and mention surge z-score (strictly backward-looking)
    merged["composite_sentiment_ma3"] = merged["composite_sentiment"].rolling(3, min_periods=1).mean()
    merged["sentiment_momentum_3d"] = merged["composite_sentiment"] - merged["composite_sentiment_ma3"]
    mention_mean = merged["social_mentions"].rolling(10, min_periods=1).mean()
    mention_std = merged["social_mentions"].rolling(10, min_periods=1).std().fillna(0.0)
    merged["mention_surge_z"] = np.where(
        mention_std > 1e-6,
        (merged["social_mentions"] - mention_mean) / mention_std,
        0.0,
    )
    return merged


def extract_live_post_close_sentiment(
    ticker: str,
    exchange: str,
    latest_close_utc: pd.Timestamp,
    posts: List[SocialPost],
    articles: List[NewsArticle],
    post_scores: Dict[str, ScoredItem],
    news_scores: Dict[str, ScoredItem],
) -> Dict[str, float]:
    """Summarize all social/news activity across the full 10-day window & any post-close events."""
    t_posts = [p for p in posts if p.ticker == ticker]
    t_news = [a for a in articles if a.ticker == ticker]

    p_scores = [post_scores[p.post_id].score for p in t_posts if p.post_id in post_scores]
    p_weights = [post_scores[p.post_id].weight for p in t_posts if p.post_id in post_scores]
    n_scores = [news_scores[a.article_id].score for a in t_news if a.article_id in news_scores]
    n_weights = [news_scores[a.article_id].weight for a in t_news if a.article_id in news_scores]

    social_w = _weighted_avg(p_scores, p_weights)
    news_w = _weighted_avg(n_scores, n_weights)
    if p_scores and n_scores:
        composite = 0.70 * social_w + 0.30 * news_w
    elif p_scores:
        composite = social_w
    elif n_scores:
        composite = news_w
    else:
        composite = 0.0

    # Also compute post-close fresh delta if posts arrived after latest bar close
    close_ts = pd.Timestamp(latest_close_utc)
    if close_ts.tzinfo is None:
        close_ts = close_ts.tz_localize("UTC")
    else:
        close_ts = close_ts.tz_convert("UTC")

    post_close_posts = [p for p in t_posts if pd.Timestamp(p.created_at_utc) > close_ts]
    post_close_news = [a for a in t_news if pd.Timestamp(a.published_at_utc) > close_ts]

    expected_sources = list(EXCHANGE_CONFIG[exchange].social_sources)
    src_breakdown = {}
    for s_idx, src_name in enumerate(expected_sources[:3], start=1):
        s_posts = [p for p in t_posts if p.source == src_name and p.post_id in post_scores]
        src_breakdown[f"source_{s_idx}_name"] = src_name
        src_breakdown[f"source_{s_idx}_mentions"] = len(s_posts)
        src_breakdown[f"source_{s_idx}_sentiment"] = _weighted_avg(
            [post_scores[p.post_id].score for p in s_posts],
            [post_scores[p.post_id].weight for p in s_posts],
        )

    return {
        "total_social_mentions_10d": len(t_posts),
        "distinct_social_sources": len({p.source for p in t_posts}),
        "total_news_10d": len(t_news),
        "social_sentiment_10d": social_w,
        "news_sentiment_10d": news_w,
        "composite_sentiment_10d": float(composite),
        "bull_posts_10d": sum(1 for s in p_scores if s >= 0.08),
        "bear_posts_10d": sum(1 for s in p_scores if s <= -0.08),
        "total_engagement_10d": int(sum(p.likes + p.reposts + p.comments for p in t_posts)),
        "total_views_10d": int(sum(p.views for p in t_posts)),
        "avg_author_followers": float(np.mean([p.author_followers for p in t_posts])) if t_posts else 0.0,
        "post_close_events": len(post_close_posts) + len(post_close_news),
        **src_breakdown,
    }
