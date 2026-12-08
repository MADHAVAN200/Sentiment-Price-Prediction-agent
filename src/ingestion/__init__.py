"""Data ingestion package for Apify social scraping, Exa.com news, and market bars."""

from src.ingestion.schemas import ApifyRunRecord, NewsArticle, SocialPost

__all__ = [
    "ApifyRunRecord",
    "NewsArticle",
    "SocialPost",
]
