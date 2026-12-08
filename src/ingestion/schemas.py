"""Normalized data contracts for social posts, Exa news, and Apify run metadata."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field, field_validator


def ensure_utc(dt: datetime) -> datetime:
    """Ensure a datetime object is timezone-aware in UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class SocialPost(BaseModel):
    """Unified social post schema across LIHKG, AAStocks, Naver Finance, Daum Finance, and Telegram."""

    post_id: str
    ticker: str
    exchange: str
    source: str
    actor_id: str
    url: str = ""
    title: str = ""
    text: str
    created_at_utc: datetime
    author: str = "anonymous"
    author_followers: int = Field(default=0, ge=0)
    likes: int = Field(default=0, ge=0)
    reposts: int = Field(default=0, ge=0)
    views: int = Field(default=0, ge=0)
    comments: int = Field(default=0, ge=0)
    matched_query: str = ""
    language: str = "unknown"
    is_demo_fixture: bool = False
    unavailable_metrics: list[str] = Field(default_factory=list)
    collected_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    content_kind: str = "discussion"
    bullish_votes: int = Field(default=0, ge=0)
    bearish_votes: int = Field(default=0, ge=0)

    @field_validator("created_at_utc", mode="after")
    @classmethod
    def _validate_utc(cls, v: datetime) -> datetime:
        return ensure_utc(v)

    @property
    def combined_text(self) -> str:
        """Title + body text concatenated for NLP sentiment scoring."""
        if self.title and self.title.strip() not in self.text:
            return f"{self.title.strip()} — {self.text.strip()}".strip()
        return self.text.strip()


class NewsArticle(BaseModel):
    """Unified news article schema ingested from Exa.com."""

    article_id: str
    ticker: str
    exchange: str
    source: str = "exa"
    url: str
    title: str
    text: str = ""
    highlights: str = ""
    published_at_utc: datetime
    domain: str = ""
    author: Optional[str] = None
    exa_score: float = 0.0
    is_demo_fixture: bool = False
    collected_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("published_at_utc", mode="after")
    @classmethod
    def _validate_utc(cls, v: datetime) -> datetime:
        return ensure_utc(v)

    @property
    def combined_text(self) -> str:
        """Title + highlights/snippet for news sentiment scoring."""
        body = self.highlights.strip() or self.text[:1000].strip()
        if body:
            return f"{self.title.strip()}. {body}"
        return self.title.strip()


class ApifyRunRecord(BaseModel):
    """Reproducibility audit record for every Apify actor invocation."""

    exchange: str
    source: str
    actor_id: str
    run_id: str
    dataset_id: str
    status: str
    items_fetched: int = 0
    started_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    notes: str = ""
