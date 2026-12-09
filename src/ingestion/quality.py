"""Explicit source quality gates; invalid data never becomes a successful run."""
from collections import Counter
from datetime import datetime, timedelta, timezone
import re

from src.config.assets import AssetSpec


def relevant_text(text: str, asset: AssetSpec) -> bool:
    """Match names or bounded ticker codes, avoiding numeric substring matches."""
    for term in asset.all_search_terms:
        if term.isdigit():
            if re.search(r"(?<!\d)0*" + re.escape(term.lstrip("0") or "0") + r"(?!\d)", text):
                return True
        elif term.lower() in text.lower():
            return True
    return False


def audit_sources(posts, articles, assets, days=10, now=None):
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)
    valid, rejected = [], Counter()
    by_ticker = {a.ticker: a for a in assets}
    seen = set()
    for post in posts:
        reason = None
        if post.ticker not in by_ticker:
            reason = "unknown_ticker"
        elif not cutoff <= post.created_at_utc <= now:
            reason = "outside_time_window"
        elif not post.url or len(post.text.strip()) < 4:
            reason = "missing_content_or_url"
        elif post.content_kind not in ("discussion", "community_votes"):
            reason = "not_social_discussion"
        elif post.content_kind == "community_votes" and post.bullish_votes + post.bearish_votes == 0:
            reason = "missing_observed_votes"
        elif post.source in ("lihkg", "telegram") and not relevant_text(post.combined_text, by_ticker[post.ticker]):
            reason = "irrelevant"
        elif post.source == "naver_finance" and not relevant_text(post.combined_text, by_ticker[post.ticker]) and not re.search(r"주식|주가|매수|매도|배당|실적|증권|증시|상승|하락|손절|상한|하한|외국인|기관|반도체|매출|목표가|순매수|순매도|투자|수익|손실|HBM|earnings|stock|price", post.combined_text, re.IGNORECASE):
            reason = "off_topic_board_post"
        key = (post.ticker, post.source, post.url)
        if key in seen:
            reason = "duplicate_url"
        if reason:
            rejected[reason] += 1
        else:
            seen.add(key)
            valid.append(post)
    valid_news = [a for a in articles if a.ticker in by_ticker and cutoff <= a.published_at_utc <= now]
    coverage = {}
    errors = []
    for asset in assets:
        rows = [p for p in valid if p.ticker == asset.ticker]
        sources = dict(Counter(p.source for p in rows))
        news_count = sum(a.ticker == asset.ticker for a in valid_news)
        coverage[asset.ticker] = {"sources": sources, "news_count": news_count,
            "observed_days": len({p.created_at_utc.date() for p in rows}),
            "unavailable_metrics": dict(Counter(m for p in rows for m in p.unavailable_metrics))}
        if len(sources) < 2:
            errors.append(f"{asset.ticker}: only {len(sources)} usable social sources; need two")
        if not news_count:
            errors.append(f"{asset.ticker}: no dated news in requested window")
    audit = {"as_of_utc": now.isoformat(), "window_days": days, "coverage": coverage,
        "rejected": dict(rejected), "errors": errors, "passed": not errors,
        "coverage_note": "Observed sample coverage, not an assertion of exhaustive collection."}
    return valid, valid_news, audit
