"""End-to-end orchestrator for the HengSeng & KRX Sentiment Price Prediction Pipeline."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
import shutil
import uuid
import hashlib
import importlib.metadata
from pathlib import Path
from typing import Dict, Optional

from src.config.assets import get_assets_by_exchange
from src.config.settings import Settings, get_settings
from src.features.aligner import extract_live_post_close_sentiment
from src.features.feature_builder import build_modeling_panel
from src.ingestion.apify_scraper import ApifySocialScraper
from src.ingestion.demo_fixtures import build_demo_social_and_news
from src.ingestion.exa_news import ExaNewsIngestor
from src.ingestion.market_data import fetch_all_market_data
from src.ingestion.offline_market import synthetic_market_data
from src.ingestion.quality import audit_sources
from src.ingestion.history import merge_history
from src.ingestion.replay import load_snapshot
from src.reporting.forecast_ledger import record_and_evaluate
from src.modeling.predictor import run_out_of_sample_and_forecast
from src.reporting.visual_report import generate_all_reports
from src.sentiment.analyzer import MultilingualSentimentAnalyzer

logger = logging.getLogger(__name__)


def run_pipeline(
    mode: str = "live",
    exchange: str = "ALL",
    lookback_social_days: Optional[int] = None,
    lookback_price_days: Optional[int] = None,
    sentiment_backend: Optional[str] = None,
    settings: Optional[Settings] = None,
    replay_dir: Optional[Path] = None,
    resume_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Run the complete pipeline: Ingestion -> Sentiment -> UTC Alignment -> OOS Model -> Visual Reports."""
    cfg = settings or get_settings()
    if mode not in ("live", "demo", "replay"):
        raise ValueError("mode must be live, demo or replay")
    if mode == "replay" and replay_dir is None:
        raise ValueError("replay mode requires --replay-dir")
    if resume_dir is not None and mode != "live":
        raise ValueError("--resume-dir is only supported in live mode")
    base_root = cfg.project_root
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
    cfg = cfg.model_copy(update={"project_root": base_root / "runs" / run_id})
    cfg.project_root.mkdir(parents=True, exist_ok=False)
    (cfg.project_root / "run.json").write_text(json.dumps({"run_id": run_id, "mode": mode, "status": "started"}), encoding="utf-8")
    assets = get_assets_by_exchange(exchange)
    social_days = cfg.lookback_social_days if lookback_social_days is None else lookback_social_days
    price_days = cfg.lookback_price_days if lookback_price_days is None else lookback_price_days
    backend = sentiment_backend or cfg.sentiment_backend
    is_demo = mode.lower() == "demo"
    if social_days < 1 or price_days < 45:
        raise ValueError("social-days must be positive and price-days must be at least 45")
    if mode == "live" and (not cfg.apify_api_token or not cfg.exa_api_key):
        raise ValueError("APIFY_API_TOKEN and EXA_API_KEY are required for live mode")

    logger.info("Starting pipeline in %s mode for %d assets (%s).", mode.upper(), len(assets), exchange)

    # 1. Market Price Bars (always real Yahoo Finance data)
    replay_as_of = None
    if mode == "replay":
        market_data, posts, articles, run_records, replay_as_of = load_snapshot(Path(replay_dir), assets)
    else:
        market_data = (synthetic_market_data if is_demo else fetch_all_market_data)(assets=assets, lookback_days=price_days)
    for ticker, frame in market_data.items():
        frame.to_csv(cfg.data_raw_dir / f"market_{ticker}.csv", index=False)

    # 2. Social & News Ingestion
    if is_demo:
        posts, articles, run_records = build_demo_social_and_news(
            market_data=market_data,
            assets=assets,
            lookback_days=social_days,
        )
    elif mode == "live":
        apify_scraper = ApifySocialScraper(settings=cfg)
        if resume_dir:
            _, posts, articles, run_records, _ = load_snapshot(Path(resume_dir), assets)
            # Keep the original evidence immutable; copy it into this new collection.
            for evidence in (Path(resume_dir) / "data" / "raw").glob("actor_*.json"):
                shutil.copy2(evidence, cfg.data_raw_dir / evidence.name)
            _, _, prior_quality = audit_sources(posts, articles, assets, social_days)
            missing = [a for a in assets if len(prior_quality["coverage"][a.ticker]["sources"]) < 2]
            from datetime import timedelta
            for exch in ("HKEX", "KRX"):
                selected = [a for a in missing if a.exchange == exch]
                if selected:
                    channels = cfg.hkex_telegram_channels if exch == "HKEX" else cfg.krx_supplemental_channels
                    posts.extend(apify_scraper.scrape_telegram_channels(exch, channels.split(","), selected, datetime.now(timezone.utc) - timedelta(days=social_days)))
            run_records += apify_scraper.run_records
        else:
            posts, run_records = apify_scraper.scrape_all(assets=assets, lookback_days=social_days)
        for filename, values in (("social_posts.json", posts), ("apify_run_manifest.json", run_records)):
            (cfg.data_raw_dir / filename).write_text(json.dumps([x.model_dump(mode="json") for x in values], ensure_ascii=False, indent=2), encoding="utf-8")

        if not resume_dir:
            exa_ingestor = ExaNewsIngestor(settings=cfg)
            articles = exa_ingestor.fetch_all_news(assets=assets, lookback_days=social_days)

    # Persist raw ingestion artifacts & Apify reproducibility manifest
    (cfg.data_raw_dir / "social_posts.json").write_text(
        json.dumps([p.model_dump(mode="json") for p in posts], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (cfg.data_raw_dir / "exa_news.json").write_text(
        json.dumps([a.model_dump(mode="json") for a in articles], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (cfg.data_raw_dir / "apify_run_manifest.json").write_text(
        json.dumps([r.model_dump(mode="json") for r in run_records], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    audit_now = replay_as_of
    if is_demo:
        audit_now = max(p.created_at_utc for p in posts)
    posts, articles, quality = audit_sources(posts, articles, assets, social_days, audit_now)
    (cfg.reports_dir / "data_quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    metadata = {"run_id": run_id, "mode": mode, "social_days": social_days,
                "price_days": price_days, "sentiment_backend": backend,
                "created_at_utc": datetime.now(timezone.utc).isoformat(), "quality_passed": quality["passed"]}
    metadata["code_sha256"] = {str(p.relative_to(base_root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (base_root / "src").rglob("*.py")}
    metadata["source_as_of_utc"] = (replay_as_of or audit_now or datetime.now(timezone.utc)).isoformat()
    metadata["resumed_from"] = str(resume_dir) if resume_dir else None
    metadata["dependency_versions"] = {name: importlib.metadata.version(name) for name in ("pandas", "numpy", "scikit-learn", "apify-client", "exa-py", "yfinance", "exchange-calendars")}
    (cfg.project_root / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if not quality["passed"]:
        raise ValueError("Data quality gate failed: " + "; ".join(quality["errors"]) + f". Audit: {cfg.reports_dir / 'data_quality.json'}")
    for filename, values in (("accepted_social.json", posts), ("accepted_news.json", articles)):
        (cfg.data_raw_dir / filename).write_text(json.dumps([x.model_dump(mode="json") for x in values], ensure_ascii=False, indent=2), encoding="utf-8")

    # 3. Multilingual Financial Sentiment Scoring
    analyzer = MultilingualSentimentAnalyzer(backend=backend)
    history_posts, history_news = posts, articles
    if mode == "live":
        earliest = min(frame.close_utc.min() for frame in market_data.values()).to_pydatetime()
        history_posts, history_news = merge_history(base_root, posts, articles, earliest)
    post_scores = analyzer.score_social_posts(history_posts)
    news_scores = analyzer.score_news_articles(history_news)

    # 4. Strict UTC Causal Alignment + Technicals + Support/Resistance
    panel_df, sr_map = build_modeling_panel(
        market_data=market_data,
        assets=assets,
        posts=history_posts,
        articles=history_news,
        post_scores=post_scores,
        news_scores=news_scores,
    )
    panel_path = cfg.data_processed_dir / "modeling_panel.csv"
    panel_df.to_csv(panel_path, index=False, encoding="utf-8-sig")

    current_post_scores = analyzer.score_social_posts(posts)
    current_news_scores = analyzer.score_news_articles(articles)
    live_sentiment_map = {
        asset.ticker: extract_live_post_close_sentiment(
            ticker=asset.ticker,
            exchange=asset.exchange,
            latest_close_utc=market_data[asset.ticker]["close_utc"].iloc[-1],
            posts=posts,
            articles=articles,
            post_scores=current_post_scores,
            news_scores=current_news_scores,
        )
        for asset in assets
    }

    # 5. Walk-Forward Out-of-Sample Validation & n+1 Price Forecast
    suite = run_out_of_sample_and_forecast(
        panel_df=panel_df,
        assets=assets,
        sr_map=sr_map,
        live_sentiment_map=live_sentiment_map,
    )
    suite.validation_notes.append("Social collection is capped; consult data_quality.json for observed per-ticker coverage. Missing engagement is excluded rather than estimated.")
    if is_demo:
        suite.validation_notes.insert(0, "SYNTHETIC DEMO: prices, posts and news are fixtures. These metrics are software checks, not evidence of predictive performance.")
    elif mode == "replay":
        suite.validation_notes.insert(0, f"ARCHIVED REPLAY: snapshot from {replay_as_of.isoformat()}; not newly issued live trading evidence.")
    elif any(datetime.fromisoformat(f.target_close_utc) <= datetime.now(timezone.utc) for f in suite.forecasts):
        suite.validation_notes.insert(0, "STALE MARKET DATA: at least one predicted target session has already closed. Those forecasts are retrospective, not actionable forward predictions.")
    outcome_rows = record_and_evaluate(base_root, suite.forecasts, market_data, run_id, mode)
    (cfg.reports_dir / "forward_outcomes.json").write_text(json.dumps(outcome_rows, indent=2), encoding="utf-8")

    # 6. Visual & Tabular Reports
    report_paths: Dict[str, Path] = generate_all_reports(
        suite=suite,
        run_records=run_records,
        settings=cfg,
        is_demo_mode=is_demo,
        run_mode=mode,
    )
    # The successful latest report is a convenience copy; run archives are never overwritten.
    latest_reports = base_root / {"demo": "demo_reports", "live": "reports", "replay": "replay_reports"}[mode]
    shutil.copytree(cfg.reports_dir, latest_reports, dirs_exist_ok=True)
    metadata["status"] = "completed"
    (cfg.project_root / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "mode": mode,
        "posts_count": len(posts),
        "news_count": len(articles),
        "run_records": run_records,
        "suite": suite,
        "report_paths": report_paths,
        "panel_path": panel_path,
        "run_id": run_id,
        "run_dir": cfg.project_root,
        "data_quality": quality,
    }
