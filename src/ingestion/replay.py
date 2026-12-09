"""Offline replay of a captured collection; never relabeled as new live evidence."""
import json
from pathlib import Path
import pandas as pd
from src.ingestion.schemas import SocialPost, NewsArticle, ApifyRunRecord


def load_snapshot(run_dir: Path, assets):
    raw = run_dir / "data" / "raw"
    metadata = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if metadata.get("mode") not in ("live", "replay"):
        raise ValueError("Replay requires a captured live collection")
    market = {}
    for asset in assets:
        frame = pd.read_csv(raw / f"market_{asset.ticker}.csv")
        frame.trade_date = pd.to_datetime(frame.trade_date)
        frame.close_utc = pd.to_datetime(frame.close_utc, utc=True)
        frame["target_available_utc"] = frame.close_utc.shift(-1)
        market[asset.ticker] = frame
    posts = [SocialPost.model_validate(p) for p in json.loads((raw / "social_posts.json").read_text(encoding="utf-8"))]
    articles = [NewsArticle.model_validate(a) for a in json.loads((raw / "exa_news.json").read_text(encoding="utf-8"))]
    records = [ApifyRunRecord.model_validate(r) for r in json.loads((raw / "apify_run_manifest.json").read_text(encoding="utf-8"))]
    # Schema migration: recover observed votes from preserved raw actor evidence.
    votes = {}
    for path in raw.glob("actor_HKEX_aastocks_*.json"):
        for row in json.loads(path.read_text(encoding="utf-8")).get("items", []):
            votes[(row.get("ticker"), row.get("url"))] = row
    from src.ingestion.apify_scraper import _safe_int
    for post in posts:
        if post.content_kind == "community_votes":
            row = votes.get((post.ticker, post.url))
            if row:
                post.bullish_votes = _safe_int(row.get("bullishVotes"))
                post.bearish_votes = _safe_int(row.get("bearishVotes"))
    return market, posts, articles, records, pd.Timestamp(metadata.get("source_as_of_utc", metadata["created_at_utc"])).to_pydatetime()
