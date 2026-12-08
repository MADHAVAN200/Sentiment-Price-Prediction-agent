"""Runtime configuration loaded from environment variables and defaults."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings with .env support."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # API Tokens (required in live mode)
    apify_api_token: str = Field(default="", alias="APIFY_API_TOKEN")
    exa_api_key: str = Field(default="", alias="EXA_API_KEY")

    # Apify Actor selection
    apify_actor_mode: str = Field(default="official", alias="APIFY_ACTOR_MODE")
    apify_lihkg_actor_id: str = Field(default="apify/playwright-scraper", alias="APIFY_LIHKG_ACTOR_ID")
    apify_aastocks_actor_id: str = Field(default="apify/cheerio-scraper", alias="APIFY_AASTOCKS_ACTOR_ID")
    apify_naver_actor_id: str = Field(default="apify/cheerio-scraper", alias="APIFY_NAVER_ACTOR_ID")
    apify_daum_actor_id: str = Field(default="apify/playwright-scraper", alias="APIFY_DAUM_ACTOR_ID")
    apify_telegram_actor_id: str = Field(default="apify/cheerio-scraper", alias="APIFY_TELEGRAM_ACTOR_ID")

    # Optional dedicated Apify Store community Actor IDs (used when APIFY_ACTOR_MODE="store")
    apify_store_lihkg_actor_id: str = Field(
        default="claude_code_reviewer/lihkg-scraper", alias="APIFY_STORE_LIHKG_ACTOR_ID"
    )
    apify_store_naver_actor_id: str = Field(
        default="hgservices/naver-stock-discussion-scraper", alias="APIFY_STORE_NAVER_ACTOR_ID"
    )

    # Public financial Telegram channels per exchange (scraped via t.me/s/<ch>?q=<query>)
    hkex_telegram_channels: str = Field(
        default="StockIntelligenceNews,rthk_new_c", alias="HKEX_TELEGRAM_CHANNELS"
    )
    krx_telegram_channels: str = Field(
        default="companyreport,HanaResearch,KiwoomResearch,KyoboRSC", alias="KRX_TELEGRAM_CHANNELS"
    )

    # Scraping & pipeline windows
    lookback_social_days: int = Field(default=10, alias="LOOKBACK_SOCIAL_DAYS")
    lookback_price_days: int = Field(default=90, alias="LOOKBACK_PRICE_DAYS")
    max_posts_per_source_asset: int = Field(default=40, alias="MAX_POSTS_PER_SOURCE_ASSET")
    max_news_per_asset: int = Field(default=12, alias="MAX_NEWS_PER_ASSET")
    use_apify_proxy: bool = Field(default=True, alias="USE_APIFY_PROXY")
    enable_lihkg: bool = Field(default=False, alias="ENABLE_LIHKG")
    krx_supplemental_channels: str = Field(default="GamestockEasy", alias="KRX_SUPPLEMENTAL_CHANNELS")

    # Sentiment backend: "lexicon" (fast, deterministic multilingual) | "transformer" | "hybrid"
    sentiment_backend: str = Field(default="lexicon", alias="SENTIMENT_BACKEND")

    # Paths
    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2])

    @property
    def data_raw_dir(self) -> Path:
        path = self.project_root / "data" / "raw"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def data_processed_dir(self) -> Path:
        path = self.project_root / "data" / "processed"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def reports_dir(self) -> Path:
        path = self.project_root / "reports"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def figures_dir(self) -> Path:
        path = self.reports_dir / "figures"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get_actor_map(self) -> Dict[str, str]:
        """Return the resolved Apify Actor IDs for each social source."""
        if self.apify_actor_mode.lower() == "store":
            return {
                "lihkg": self.apify_store_lihkg_actor_id,
                "aastocks": self.apify_aastocks_actor_id,
                "naver_finance": self.apify_store_naver_actor_id,
                "daum_finance": self.apify_daum_actor_id,
                "telegram": self.apify_telegram_actor_id,
            }
        return {
            "lihkg": self.apify_lihkg_actor_id,
            "aastocks": self.apify_aastocks_actor_id,
            "naver_finance": self.apify_naver_actor_id,
            "daum_finance": self.apify_daum_actor_id,
            "telegram": self.apify_telegram_actor_id,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
