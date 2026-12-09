"""Tests for Apify live-mode token guardrails and end-to-end report generation."""

from pathlib import Path

import pytest

from src.config.settings import Settings
from src.ingestion.apify_scraper import ApifySocialScraper
from src.ingestion.exa_news import ExaNewsIngestor
from src.pipeline import run_pipeline


def test_live_mode_fails_loudly_without_tokens():
    empty_settings = Settings(_env_file=None, apify_api_token="", exa_api_key="")
    with pytest.raises(ValueError, match="APIFY_API_TOKEN"):
        ApifySocialScraper(settings=empty_settings)
    with pytest.raises(ValueError, match="EXA_API_KEY"):
        ExaNewsIngestor(settings=empty_settings)


def test_demo_end_to_end_pipeline_outputs(tmp_path: Path, monkeypatch):
    def network_forbidden(*args, **kwargs):
        raise AssertionError("Demo must not call live market data")
    monkeypatch.setattr("src.pipeline.fetch_all_market_data", network_forbidden)
    cfg = Settings(
        _env_file=None,
        apify_api_token="",
        exa_api_key="",
        sentiment_backend="lexicon",
        project_root=tmp_path,
        lookback_social_days=10,
        lookback_price_days=60,
    )
    result = run_pipeline(mode="demo", exchange="ALL", settings=cfg)

    assert result["posts_count"] > 0
    assert result["news_count"] > 0
    assert len(result["suite"].forecasts) == 10

    for key in ("html", "markdown", "csv", "json", "chart_ranking", "chart_sr", "chart_oos", "chart_importance"):
        out_file = result["report_paths"][key]
        assert out_file.exists(), f"Missing generated output: {key}"
        assert out_file.stat().st_size > 0

    html_text = result["report_paths"]["html"].read_text(encoding="utf-8")
    assert "HKEX — Ranked by Sentiment Score" in html_text
    assert "KRX — Ranked by Sentiment Score" in html_text
    assert "apify/playwright-scraper" in html_text
    assert "apify/cheerio-scraper" in html_text
    assert "SYNTHETIC DEMO" in html_text
    assert "INSUFFICIENT SENTIMENT HISTORY" in html_text
    assert all("fallback" in f.forecast_model for f in result["suite"].forecasts)
    assert (result["run_dir"] / "run.json").exists()
    assert (result["run_dir"] / "reports" / "forward_outcomes.json").exists()
