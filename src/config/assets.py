"""Exchange and asset definitions for HKEX (Hang Seng) and KRX."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ExchangeSpec:
    """Exchange metadata including UTC market close cutoff and required social sources."""

    code: str
    name: str
    timezone: str
    currency: str
    market_close_utc_hour: int
    market_close_utc_minute: int
    social_sources: tuple[str, ...]
    benchmark_ticker: str


@dataclass(frozen=True)
class AssetSpec:
    """Tracked equity metadata with ticker, cashtags, and multilingual search keywords."""

    ticker: str  # Yahoo Finance ticker (e.g. 0700.HK, 005930.KS)
    exchange: str  # HKEX or KRX
    code: str  # 5-digit HK (00700) or 6-digit KRX (005930)
    short_code: str  # 4-digit HK (0700) or 6-digit KRX (005930)
    name: str
    local_name: str
    sector: str
    cashtags: tuple[str, ...]
    keywords: tuple[str, ...]

    @property
    def all_search_terms(self) -> List[str]:
        """Return unique ticker, cashtag, and keyword queries for scraping & news search."""
        seen: set[str] = set()
        terms: List[str] = []
        for item in (self.ticker, self.short_code, *self.cashtags, *self.keywords):
            if item not in seen:
                seen.add(item)
                terms.append(item)
        return terms


EXCHANGE_CONFIG: Dict[str, ExchangeSpec] = {
    "HKEX": ExchangeSpec(
        code="HKEX",
        name="Hong Kong Exchanges (Hang Seng)",
        timezone="Asia/Hong_Kong",
        currency="HKD",
        # HKEX regular close is 16:00 HKT (UTC+8) -> 08:00 UTC
        market_close_utc_hour=8,
        market_close_utc_minute=0,
        # Minimum 2 distinct social sources from the HKEX list (using 3 live sources)
        social_sources=("lihkg", "aastocks", "telegram"),
        benchmark_ticker="^HSI",
    ),
    "KRX": ExchangeSpec(
        code="KRX",
        name="Korea Exchange (KOSPI)",
        timezone="Asia/Seoul",
        currency="KRW",
        # KRX regular close is 15:30 KST (UTC+9) -> 06:30 UTC
        market_close_utc_hour=6,
        market_close_utc_minute=30,
        # Minimum 2 distinct social sources from the KRX list (using 3 live sources)
        social_sources=("naver_finance", "daum_finance", "telegram"),
        benchmark_ticker="^KS11",
    ),
}


ASSETS: tuple[AssetSpec, ...] = (
    # --- 5 Hang Seng / HKEX Blue-Chip Assets ---
    AssetSpec(
        ticker="0700.HK",
        exchange="HKEX",
        code="00700",
        short_code="0700",
        name="Tencent Holdings",
        local_name="騰訊控股",
        sector="Communication Services",
        cashtags=("$0700", "$0700.HK", "$TCEHY"),
        keywords=("Tencent", "騰訊", "騰訊控股", "0700", "700"),
    ),
    AssetSpec(
        ticker="9988.HK",
        exchange="HKEX",
        code="09988",
        short_code="9988",
        name="Alibaba Group",
        local_name="阿里巴巴",
        sector="Consumer Discretionary",
        cashtags=("$9988", "$9988.HK", "$BABA"),
        keywords=("Alibaba", "阿里巴巴", "阿里", "9988"),
    ),
    AssetSpec(
        ticker="3690.HK",
        exchange="HKEX",
        code="03690",
        short_code="3690",
        name="Meituan",
        local_name="美團",
        sector="Consumer Discretionary",
        cashtags=("$3690", "$3690.HK"),
        keywords=("Meituan", "美團", "3690"),
    ),
    AssetSpec(
        ticker="1810.HK",
        exchange="HKEX",
        code="01810",
        short_code="1810",
        name="Xiaomi Corp",
        local_name="小米集團",
        sector="Technology",
        cashtags=("$1810", "$1810.HK"),
        keywords=("Xiaomi", "小米", "小米集團", "1810"),
    ),
    AssetSpec(
        ticker="0005.HK",
        exchange="HKEX",
        code="00005",
        short_code="0005",
        name="HSBC Holdings",
        local_name="匯豐控股",
        sector="Financials",
        cashtags=("$0005", "$0005.HK", "$HSBC"),
        keywords=("HSBC", "匯豐", "匯豐控股", "0005", "5號仔"),
    ),
    # --- 5 KRX / KOSPI Blue-Chip Assets ---
    AssetSpec(
        ticker="005930.KS",
        exchange="KRX",
        code="005930",
        short_code="005930",
        name="Samsung Electronics",
        local_name="삼성전자",
        sector="Technology",
        cashtags=("$005930", "$005930.KS"),
        keywords=("Samsung Electronics", "삼성전자", "삼전", "005930"),
    ),
    AssetSpec(
        ticker="000660.KS",
        exchange="KRX",
        code="000660",
        short_code="000660",
        name="SK Hynix",
        local_name="SK하이닉스",
        sector="Technology",
        cashtags=("$000660", "$000660.KS"),
        keywords=("SK Hynix", "SK하이닉스", "하이닉스", "000660"),
    ),
    AssetSpec(
        ticker="035420.KS",
        exchange="KRX",
        code="035420",
        short_code="035420",
        name="NAVER Corp",
        local_name="네이버",
        sector="Communication Services",
        cashtags=("$035420", "$035420.KS"),
        keywords=("NAVER", "네이버", "035420"),
    ),
    AssetSpec(
        ticker="035720.KS",
        exchange="KRX",
        code="035720",
        short_code="035720",
        name="Kakao Corp",
        local_name="카카오",
        sector="Communication Services",
        cashtags=("$035720", "$035720.KS"),
        keywords=("Kakao", "카카오", "035720"),
    ),
    AssetSpec(
        ticker="005380.KS",
        exchange="KRX",
        code="005380",
        short_code="005380",
        name="Hyundai Motor",
        local_name="현대차",
        sector="Consumer Discretionary",
        cashtags=("$005380", "$005380.KS"),
        keywords=("Hyundai Motor", "현대차", "현대자동차", "005380"),
    ),
)


def get_assets_by_exchange(exchange: str | None = None) -> List[AssetSpec]:
    """Return all configured assets, or filter by exchange ('HKEX' or 'KRX')."""
    if exchange is None or exchange.upper() == "ALL":
        return list(ASSETS)
    target = exchange.upper()
    if target not in EXCHANGE_CONFIG:
        raise ValueError(f"Unsupported exchange '{exchange}'. Expected one of {list(EXCHANGE_CONFIG)}.")
    return [asset for asset in ASSETS if asset.exchange == target]


def get_asset_by_ticker(ticker: str) -> AssetSpec:
    """Lookup an AssetSpec by exact Yahoo Finance ticker."""
    for asset in ASSETS:
        if asset.ticker.upper() == ticker.upper():
            return asset
    raise KeyError(f"Unknown ticker: {ticker}")
