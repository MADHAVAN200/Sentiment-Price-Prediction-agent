"""Tests for UTC timestamp parsing and strict causal bar alignment."""

from datetime import datetime, timedelta, timezone

import pandas as pd

from src.features.aligner import align_sentiment_to_bars
from src.ingestion.apify_scraper import HKT, KST, parse_timestamp_to_utc
from src.ingestion.schemas import NewsArticle, SocialPost
from src.sentiment.analyzer import MultilingualSentimentAnalyzer


def test_localized_timestamps_convert_to_utc():
    ref = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)

    # Naver Finance KST string: 2026.12.07 15:30 KST == 06:30 UTC
    dt_naver = parse_timestamp_to_utc("2026.12.07 15:30", default_tz=KST, reference_now_utc=ref)
    assert dt_naver == datetime(2026, 12, 7, 6, 30, tzinfo=timezone.utc)

    # HK portal HKT string: 2026-12-07 16:00 HKT == 08:00 UTC
    dt_hk = parse_timestamp_to_utc("2026-12-07 16:00", default_tz=HKT, reference_now_utc=ref)
    assert dt_hk == datetime(2026, 12, 7, 8, 0, tzinfo=timezone.utc)

    # Relative Korean & Chinese strings
    dt_rel_ko = parse_timestamp_to_utc("30분 전", default_tz=KST, reference_now_utc=ref)
    assert dt_rel_ko == ref - timedelta(minutes=30)

    dt_rel_hk = parse_timestamp_to_utc("2小時前", default_tz=HKT, reference_now_utc=ref)
    assert dt_rel_hk == ref - timedelta(hours=2)


def test_causal_utc_bar_alignment_prevents_lookahead():
    # Two HKEX trading days closing at 08:00 UTC
    price_df = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2026-12-03", "2026-12-04"]),
            "close_utc": [
                pd.Timestamp("2026-12-03T08:00:00Z"),
                pd.Timestamp("2026-12-04T08:00:00Z"),
            ],
            "close": [400.0, 410.0],
        }
    )

    posts = [
        # Pre-close on Dec 3 (07:55 UTC) -> belongs to Dec 3 bar (index 0)
        SocialPost(
            post_id="p_before",
            ticker="0700.HK",
            exchange="HKEX",
            source="lihkg",
            actor_id="apify/playwright-scraper",
            text="Tencent 利好 爆升",
            created_at_utc=datetime(2026, 12, 3, 7, 55, tzinfo=timezone.utc),
            likes=10,
        ),
        # Post-close on Dec 3 (08:05 UTC = 16:05 HKT) -> MUST NOT leak into Dec 3; aligns to Dec 4 (index 1)
        SocialPost(
            post_id="p_after",
            ticker="0700.HK",
            exchange="HKEX",
            source="aastocks",
            actor_id="apify/cheerio-scraper",
            text="Tencent 穿位 暴跌 止蝕",
            created_at_utc=datetime(2026, 12, 3, 8, 5, tzinfo=timezone.utc),
            likes=20,
        ),
    ]
    articles = [
        NewsArticle(
            article_id="n_dec4",
            ticker="0700.HK",
            exchange="HKEX",
            url="https://news.example/1",
            title="Tencent earnings beat",
            published_at_utc=datetime(2026, 12, 4, 2, 0, tzinfo=timezone.utc),
        )
    ]

    analyzer = MultilingualSentimentAnalyzer(backend="lexicon")
    p_scores = analyzer.score_social_posts(posts)
    n_scores = analyzer.score_news_articles(articles)

    aligned = align_sentiment_to_bars(
        ticker="0700.HK",
        exchange="HKEX",
        price_df=price_df,
        posts=posts,
        articles=articles,
        post_scores=p_scores,
        news_scores=n_scores,
    )

    assert aligned.loc[0, "social_mentions"] == 1
    assert aligned.loc[0, "social_sentiment_weighted"] > 0.3  # Only p_before
    assert aligned.loc[0, "news_count"] == 0

    assert aligned.loc[1, "social_mentions"] == 1
    assert aligned.loc[1, "social_sentiment_weighted"] < -0.3  # Only p_after
    assert aligned.loc[1, "news_count"] == 1
