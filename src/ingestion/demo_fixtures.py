"""Deterministic demo/test fixture generator aligned to real Yahoo Finance dates.

ONLY used when explicitly invoked via '--mode demo' or automated unit tests so
the full UTC alignment, multilingual NLP, support/resistance, walk-forward OOS model,
and visual report generation can be verified without live API tokens.
Never called silently in '--mode live'.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config.assets import EXCHANGE_CONFIG, AssetSpec
from src.ingestion.schemas import ApifyRunRecord, NewsArticle, SocialPost

_HK_BULL_SNIPPETS = [
    "{cashtag} {local_name} 業績勝預期，大行上調目標價，資金流入強勁睇好突破！",
    "{name} ({short}) strong momentum breakout on LIHKG buzz, institutional buying & upgrade.",
    "{local_name} 回購加碼利好股價，成交量配合，短線追入目標看高一線。",
    "Bullish accumulation in {ticker}; earnings guidance beat and margin expansion.",
]

_HK_BEAR_SNIPPETS = [
    "{cashtag} {local_name} 穿位插水，大戶散水走貨，小心蟹貨止蝕。",
    "{name} ({short}) downgrade risk and weak macro consumption weighing on {ticker}.",
    "{local_name} 沽壓沉重睇淡後市，反彈乏力小心再試低位。",
]

_KR_BULL_SNIPPETS = [
    "{cashtag} {local_name} 실적 개선 및 외국인 순매수 유입! 호재 반영하며 상한가 돌파 기대.",
    "{name} ({short}) HBM & AI order momentum driving strong institutional upgrade.",
    "{local_name} 저점 매수세 유입, 목표가 상향 호재로 우상향 반등 시작.",
    "Strong earnings beat and margin expansion outlook for {name} ({ticker}).",
]

_KR_BEAR_SNIPPETS = [
    "{cashtag} {local_name} 공매도 증가 및 악재 우려로 급락, 손절 물량 출회.",
    "{name} ({short}) margin pressure and weak guidance; cautious short-term selloff.",
    "{local_name} 고점 부담에 차익 매도 쏟아지며 하락 전환, 주의 필요.",
]


def build_demo_social_and_news(
    market_data: Dict[str, pd.DataFrame],
    assets: List[AssetSpec],
    lookback_days: int = 10,
    seed: int = 42,
) -> Tuple[List[SocialPost], List[NewsArticle], List[ApifyRunRecord]]:
    """Generate deterministic multilingual social posts & Exa news aligned to real bar dates."""
    rng = np.random.default_rng(seed)
    posts: List[SocialPost] = []
    articles: List[NewsArticle] = []

    now_utc = datetime.now(timezone.utc)

    for idx, asset in enumerate(assets):
        df = market_data[asset.ticker]
        recent_bars = df.tail(max(lookback_days, 10)).copy()
        exch_spec = EXCHANGE_CONFIG[asset.exchange]
        sources = list(exch_spec.social_sources)

        for bar_idx, row in recent_bars.iterrows():
            trade_dt = pd.Timestamp(row["trade_date"]).to_pydatetime().replace(tzinfo=timezone.utc)
            close_hour = exch_spec.market_close_utc_hour
            close_min = exch_spec.market_close_utc_minute

            # Use actual 1d price momentum + controlled noise so demo posts reflect realistic market chatter
            ret_1d = float(row.get("return_1d") or 0.0)
            asset_bias = 0.15 if idx % 2 == 0 else -0.05
            bull_prob = float(np.clip(0.52 + 12.0 * ret_1d + asset_bias, 0.15, 0.88))

            # Generate 4-9 posts per day split across BOTH exchange social sources
            n_posts = int(rng.integers(4, 10))
            for p_i in range(n_posts):
                source = sources[p_i % len(sources)]
                is_bull = bool(rng.random() < bull_prob)
                if asset.exchange == "HKEX":
                    templates = _HK_BULL_SNIPPETS if is_bull else _HK_BEAR_SNIPPETS
                    lang = "zh-hk"
                else:
                    templates = _KR_BULL_SNIPPETS if is_bull else _KR_BEAR_SNIPPETS
                    lang = "ko"

                tmpl = templates[int(rng.integers(0, len(templates)))]
                text = tmpl.format(
                    cashtag=asset.cashtags[0],
                    local_name=asset.local_name,
                    name=asset.name,
                    short=asset.short_code,
                    ticker=asset.ticker,
                )

                # Place some posts before market close (same-day bar) and some after close (next-day bar)
                hour_offset = int(rng.integers(-5, 5))
                post_ts = trade_dt.replace(hour=close_hour, minute=close_min, second=0) + timedelta(
                    hours=hour_offset, minutes=int(rng.integers(0, 55))
                )
                if post_ts > now_utc:
                    post_ts = now_utc - timedelta(minutes=int(rng.integers(5, 120)))

                likes = int(rng.integers(5, 180))
                views = int(likes * rng.integers(8, 35))
                comments = int(rng.integers(1, 35))
                followers = int(rng.integers(50, 8500))
                actor_id = "apify/playwright-scraper" if source in ("lihkg", "daum_finance") else "apify/cheerio-scraper"
                pid = hashlib.sha256(f"demo|{source}|{asset.ticker}|{bar_idx}|{p_i}".encode()).hexdigest()[:16]

                posts.append(
                    SocialPost(
                        post_id=pid,
                        ticker=asset.ticker,
                        exchange=asset.exchange,
                        source=source,
                        actor_id=actor_id,
                        url=f"https://example.org/{source}/{asset.short_code}/{pid}",
                        title=text[:75],
                        text=text,
                        created_at_utc=post_ts,
                        author=f"{source}_trader_{int(rng.integers(100, 999))}",
                        author_followers=followers,
                        likes=likes,
                        reposts=int(rng.integers(0, 25)),
                        views=views,
                        comments=comments,
                        matched_query=asset.cashtags[0] if p_i % 2 == 0 else asset.local_name,
                        language=lang,
                        is_demo_fixture=True,
                    )
                )

            # Generate 1-2 Exa news articles every 2 trading days
            if int(bar_idx) % 2 == 0:
                is_bull_news = bool(rng.random() < bull_prob)
                headline = (
                    f"{asset.name} ({asset.ticker}) beats consensus on margin strength and guidance upgrade"
                    if is_bull_news
                    else f"{asset.name} ({asset.ticker}) faces headwinds amid cautious sector outlook and target cut"
                )
                pub_ts = trade_dt.replace(hour=max(1, close_hour - 2), minute=15, second=0)
                if pub_ts > now_utc:
                    pub_ts = now_utc - timedelta(hours=2)
                aid = hashlib.sha256(f"demo|exa|{asset.ticker}|{bar_idx}".encode()).hexdigest()[:16]
                articles.append(
                    NewsArticle(
                        article_id=aid,
                        ticker=asset.ticker,
                        exchange=asset.exchange,
                        source="exa",
                        url=f"https://news.example.org/{asset.short_code}/{aid}",
                        title=headline,
                        text=headline,
                        highlights=headline,
                        published_at_utc=pub_ts,
                        domain="reuters.com" if is_bull_news else "bloomberg.com",
                        exa_score=float(round(rng.uniform(0.75, 0.96), 3)),
                        is_demo_fixture=True,
                    )
                )

    run_records = [
        ApifyRunRecord(
            exchange="HKEX",
            source="lihkg",
            actor_id="apify/playwright-scraper",
            run_id="demo-fixture-lihkg",
            dataset_id="demo-dataset-lihkg",
            status="DEMO_FIXTURE",
            items_fetched=sum(1 for p in posts if p.source == "lihkg"),
            notes="Demo mode fixture using live Yahoo Finance dates",
        ),
        ApifyRunRecord(
            exchange="HKEX",
            source="aastocks",
            actor_id="apify/cheerio-scraper",
            run_id="demo-fixture-aastocks",
            dataset_id="demo-dataset-aastocks",
            status="DEMO_FIXTURE",
            items_fetched=sum(1 for p in posts if p.source == "aastocks"),
            notes="Demo mode fixture using live Yahoo Finance dates",
        ),
        ApifyRunRecord(
            exchange="KRX",
            source="naver_finance",
            actor_id="apify/cheerio-scraper",
            run_id="demo-fixture-naver",
            dataset_id="demo-dataset-naver",
            status="DEMO_FIXTURE",
            items_fetched=sum(1 for p in posts if p.source == "naver_finance"),
            notes="Demo mode fixture using live Yahoo Finance dates",
        ),
        ApifyRunRecord(
            exchange="KRX",
            source="daum_finance",
            actor_id="apify/playwright-scraper",
            run_id="demo-fixture-daum",
            dataset_id="demo-dataset-daum",
            status="DEMO_FIXTURE",
            items_fetched=sum(1 for p in posts if p.source == "daum_finance"),
            notes="Demo mode fixture using live Yahoo Finance dates",
        ),
    ]
    return posts, articles, run_records
