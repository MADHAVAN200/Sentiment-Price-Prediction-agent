"""Exa.com news ingestion for complementary asset sentiment."""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timedelta, timezone
from typing import Dict, Iterable, List, Optional
from urllib.parse import urlparse

from dateutil import parser as dateutil_parser
from exa_py import Exa

from src.config.assets import ASSETS, AssetSpec
from src.config.settings import Settings, get_settings
from src.ingestion.schemas import NewsArticle

logger = logging.getLogger(__name__)


def _parse_exa_date(raw_date: Optional[str]) -> Optional[datetime]:
    if not raw_date:
        return None
    try:
        dt = dateutil_parser.parse(raw_date)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (ValueError, TypeError):
        return None


class ExaNewsIngestor:
    """Ingests recent relevant financial news per ticker using Exa.com (`exa-py`)."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        if not self.settings.exa_api_key:
            raise ValueError(
                "EXA_API_KEY is required for live Exa.com news ingestion. "
                "Set it in .env or run with '--mode demo' to test using sample news payloads."
            )
        self.client = Exa(api_key=self.settings.exa_api_key)

    def fetch_asset_news(
        self,
        asset: AssetSpec,
        lookback_days: Optional[int] = None,
    ) -> List[NewsArticle]:
        """Search Exa.com for recent news and highlights for a single equity."""
        days = lookback_days or self.settings.lookback_social_days
        start_dt = datetime.now(timezone.utc) - timedelta(days=days)
        start_iso = start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        query = (
            f"recent {asset.name} {asset.ticker} {asset.local_name} "
            f"stock price earnings analyst outlook market news"
        )
        objective = (
            f"Retrieve recent financial news, earnings updates, analyst ratings, and market catalysts "
            f"for {asset.name} ({asset.ticker}) in the last {days} days for sentiment scoring; "
            f"prioritize primary announcements and reputable financial news outlets."
        )
        logger.info("Querying Exa.com news for %s (%s) since %s...", asset.ticker, asset.name, start_iso)

        response = self.client.search(
            query,
            type="auto",
            objective=objective,
            num_results=self.settings.max_news_per_asset,
            start_published_date=start_iso,
            end_published_date=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            contents={"highlights": True},
        )

        articles: List[NewsArticle] = []
        seen_urls: set[str] = set()
        for res in getattr(response, "results", []):
            url = str(getattr(res, "url", "") or "").strip()
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)

            title = str(getattr(res, "title", "") or url).strip()
            highlights_raw = getattr(res, "highlights", None)
            if isinstance(highlights_raw, list):
                highlights = " ".join(str(h).strip() for h in highlights_raw if h)
            else:
                highlights = str(highlights_raw or "").strip()
            text = str(getattr(res, "text", "") or "").strip()
            pub_utc = _parse_exa_date(getattr(res, "published_date", None))
            if pub_utc is None or not start_dt <= pub_utc <= datetime.now(timezone.utc):
                continue
            domain = urlparse(url).netloc
            article_id = hashlib.sha256(f"{asset.ticker}|{url}".encode("utf-8")).hexdigest()[:16]

            articles.append(
                NewsArticle(
                    article_id=article_id,
                    ticker=asset.ticker,
                    exchange=asset.exchange,
                    source="exa",
                    url=url,
                    title=title,
                    text=text,
                    highlights=highlights,
                    published_at_utc=pub_utc,
                    domain=domain,
                    author=getattr(res, "author", None),
                    exa_score=float(getattr(res, "score", 0.0) or 0.0),
                )
            )
        return articles

    def fetch_all_news(
        self,
        assets: Iterable[AssetSpec] | None = None,
        lookback_days: Optional[int] = None,
    ) -> List[NewsArticle]:
        """Fetch Exa.com news articles across all configured assets."""
        target_assets = list(assets) if assets is not None else list(ASSETS)
        all_articles: Dict[str, NewsArticle] = {}
        for asset in target_assets:
            for art in self.fetch_asset_news(asset, lookback_days=lookback_days):
                all_articles[art.article_id] = art
        logger.info("Total Exa.com news articles fetched: %d", len(all_articles))
        return list(all_articles.values())
