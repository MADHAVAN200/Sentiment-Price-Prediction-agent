"""Tests for multilingual financial sentiment scoring (EN, ZH-HK, KO) and weighting."""

from datetime import datetime, timezone

from src.ingestion.schemas import SocialPost
from src.sentiment.analyzer import compute_social_weight, score_multilingual_text


def test_multilingual_sentiment_polarity():
    assert score_multilingual_text("Strong breakout and guidance raised, bullish rally!") > 0.4
    assert score_multilingual_text("Target cut, margin pressure and bearish selloff") < -0.4

    # Traditional Chinese / Cantonese (HKEX)
    assert score_multilingual_text("騰訊業績勝預期，大行上調目標價，睇好爆升！") > 0.4
    assert score_multilingual_text("穿位插水，散水走貨小心蟹貨止蝕") < -0.4

    # Korean (KRX)
    assert score_multilingual_text("삼성전자 실적개선 호재로 외국인 순매수 상한가 돌파 기대") > 0.4
    assert score_multilingual_text("공매도 증가 악재로 급락 손절 물량 출회") < -0.4


def test_negation_flips_polarity():
    pos = score_multilingual_text("bullish breakout")
    neg = score_multilingual_text("not bullish breakout")
    assert pos > 0.3
    assert neg < 0.0


def test_engagement_and_follower_weighting():
    now = datetime.now(timezone.utc)
    low_eng = SocialPost(
        post_id="low",
        ticker="0700.HK",
        exchange="HKEX",
        source="lihkg",
        actor_id="test",
        text="Tencent bullish",
        created_at_utc=now,
        author_followers=5,
        likes=0,
        reposts=0,
        views=10,
    )
    high_eng = SocialPost(
        post_id="high",
        ticker="0700.HK",
        exchange="HKEX",
        source="lihkg",
        actor_id="test",
        text="Tencent bullish",
        created_at_utc=now,
        author_followers=10000,
        likes=200,
        reposts=40,
        views=8000,
    )
    assert compute_social_weight(high_eng) > compute_social_weight(low_eng) * 2.0
