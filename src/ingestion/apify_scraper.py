"""Apify-based multi-source social media scraper for HKEX and KRX equities.

Supports 3 distinct social sources per exchange (minimum 2 required):
  - HKEX: LIHKG (lihkg) + AAStocks/ETNet (aastocks) + Telegram HK channels (telegram)
  - KRX:  Naver Finance Stock Discussion Boards (naver_finance) + Daum Finance Forums (daum_finance) + Telegram KR channels (telegram)

All timestamps are normalized to UTC and filtered strictly to the last `lookback_days` days.
Every Apify Actor invocation records its Actor ID, Run ID, and Dataset ID for full reproducibility.
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import quote

from apify_client import ApifyClient
from dateutil import parser as dateutil_parser

from src.config.assets import ASSETS, AssetSpec
from src.config.settings import Settings, get_settings
from src.ingestion.schemas import ApifyRunRecord, SocialPost
from src.ingestion.quality import relevant_text

logger = logging.getLogger(__name__)

HKT = timezone(timedelta(hours=8))
KST = timezone(timedelta(hours=9))


def _parse_timestamp_to_utc(
    raw_value: Any,
    default_tz: timezone = timezone.utc,
    reference_now_utc: Optional[datetime] = None,
) -> Optional[datetime]:
    """Parse Unix epochs, ISO strings, Naver/AAStocks/ETNet formats, or relative strings into UTC."""
    if raw_value is None or raw_value == "":
        return None

    now_utc = reference_now_utc or datetime.now(timezone.utc)

    if isinstance(raw_value, (int, float)):
        ts = float(raw_value)
        if ts > 1e12:
            ts /= 1000.0
        if ts <= 0:
            return None
        return datetime.fromtimestamp(ts, tz=timezone.utc)

    text = str(raw_value).strip()
    if not text:
        return None

    # AAStocks compact data-nt format: YYYYMMDDHHMM (12 digits)
    if re.fullmatch(r"\d{12}", text):
        try:
            dt = datetime.strptime(text, "%Y%m%d%H%M").replace(tzinfo=default_tz)
            return dt.astimezone(timezone.utc)
        except ValueError:
            pass

    # Pure numeric Unix epoch string (10 or 13 digits)
    if re.fullmatch(r"\d{10,13}", text):
        ts = float(text)
        if ts > 1e12:
            ts /= 1000.0
        return datetime.fromtimestamp(ts, tz=timezone.utc)

    # Relative Korean / Chinese / English timestamps
    rel_patterns = [
        (r"(\d+)\s*(?:초\s*전|秒前|s\s*ago)", "seconds"),
        (r"(\d+)\s*(?:분\s*전|分鐘前|분전|m\s*ago|min\s*ago)", "minutes"),
        (r"(\d+)\s*(?:시간\s*전|小時前|시간전|h\s*ago|hr\s*ago)", "hours"),
        (r"(\d+)\s*(?:일\s*전|日前|天前|d\s*ago|days?\s*ago)", "days"),
        (r"(\d+)\s*(?:個月前|개월\s*전|mo\s*ago)", "months"),
        (r"(\d+)\s*(?:年前|년\s*전|yr\s*ago)", "years"),
    ]
    for pattern, unit in rel_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            val = int(match.group(1))
            if unit == "months":
                return now_utc - timedelta(days=val * 30)
            if unit == "years":
                return now_utc - timedelta(days=val * 365)
            return now_utc - timedelta(**{unit: val})

    if "방금" in text or "剛剛" in text or "just now" in text.lower():
        return now_utc

    # ETNet DD/MM/YYYY HH:MM format (must check before generic parser so day/month aren't swapped)
    etnet_match = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{4})\s+(\d{1,2}):(\d{2})$", text)
    if etnet_match:
        d, m, y, hh, mm = (
            int(etnet_match.group(1)),
            int(etnet_match.group(2)),
            int(etnet_match.group(3)),
            int(etnet_match.group(4)),
            int(etnet_match.group(5)),
        )
        return datetime(y, m, d, hh, mm, 0, tzinfo=default_tz).astimezone(timezone.utc)

    # Naver/AAStocks YYYY.MM.DD HH:MM or YYYY/MM/DD HH:MM
    ymd_match = re.match(r"^(\d{4})[./-](\d{1,2})[./-](\d{1,2})\s+(\d{1,2}):(\d{2})(?::(\d{2}))?$", text)
    if ymd_match:
        y, m, d, hh, mm, ss = (
            int(ymd_match.group(1)),
            int(ymd_match.group(2)),
            int(ymd_match.group(3)),
            int(ymd_match.group(4)),
            int(ymd_match.group(5)),
            int(ymd_match.group(6) or 0),
        )
        return datetime(y, m, d, hh, mm, ss, tzinfo=default_tz).astimezone(timezone.utc)

    # Short MM.DD HH:MM or HH:MM (today format)
    mmdd_hhmm = re.match(r"^(\d{1,2})[./-](\d{1,2})\s+(\d{1,2}):(\d{2})$", text)
    if mmdd_hhmm:
        local_now = now_utc.astimezone(default_tz)
        dt = datetime(
            local_now.year,
            int(mmdd_hhmm.group(1)),
            int(mmdd_hhmm.group(2)),
            int(mmdd_hhmm.group(3)),
            int(mmdd_hhmm.group(4)),
            tzinfo=default_tz,
        )
        if dt > local_now + timedelta(days=1):
            dt = dt.replace(year=local_now.year - 1)
        return dt.astimezone(timezone.utc)

    hhmm_only = re.match(r"^(\d{1,2}):(\d{2})$", text)
    if hhmm_only:
        local_now = now_utc.astimezone(default_tz)
        dt = local_now.replace(hour=int(hhmm_only.group(1)), minute=int(hhmm_only.group(2)), second=0, microsecond=0)
        return dt.astimezone(timezone.utc)

    try:
        parsed = dateutil_parser.parse(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=default_tz)
        return parsed.astimezone(timezone.utc)
    except (ValueError, TypeError, OverflowError):
        return None


def parse_timestamp_to_utc(raw_value, default_tz=timezone.utc, reference_now_utc=None):
    """A malformed provider row cannot abort an otherwise usable source."""
    try:
        return _parse_timestamp_to_utc(raw_value, default_tz, reference_now_utc)
    except (ValueError, TypeError, OverflowError, OSError):
        return None


def _safe_int(value: Any, default: int = 0) -> int:
    """Convert engagement strings like '1,234', '2.4K', '1.2만' to integer."""
    if value is None or value == "":
        return default
    if isinstance(value, (int, float)):
        return max(0, int(value))
    s = str(value).strip().upper().replace(",", "")
    try:
        if s.endswith("K"):
            return max(0, int(float(s[:-1]) * 1_000))
        if s.endswith("M"):
            return max(0, int(float(s[:-1]) * 1_000_000))
        if s.endswith("만") or s.endswith("萬"):
            return max(0, int(float(s[:-1]) * 10_000))
        digits = re.findall(r"\d+", s)
        return int(digits[0]) if digits else default
    except (ValueError, IndexError):
        return default


def _make_post_id(source: str, ticker: str, url: str, title: str, created_iso: str) -> str:
    raw = f"{source}|{ticker}|{url}|{title[:80]}|{created_iso}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _match_asset_query(text: str, asset: AssetSpec) -> str:
    """Return the first ticker, cashtag, or keyword matched in text, else asset.ticker."""
    lower = text.lower()
    for term in asset.all_search_terms:
        if term.lower() in lower:
            return term
    return asset.ticker


class ApifySocialScraper:
    """Executes real Apify Actors per exchange/source and normalizes outputs into SocialPost."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        if not self.settings.apify_api_token:
            raise ValueError(
                "APIFY_API_TOKEN is required for live Apify scraping. "
                "Set it in .env or run with '--mode demo' to test using sample social payloads."
            )
        self.client = ApifyClient(token=self.settings.apify_api_token)
        self.actor_map = self.settings.get_actor_map()
        self.run_records: List[ApifyRunRecord] = []

    def _proxy_config(self) -> Dict[str, Any]:
        return {"useApifyProxy": bool(self.settings.use_apify_proxy)}

    def _run_actor(
        self,
        actor_id: str,
        run_input: Dict[str, Any],
        exchange: str,
        source: str,
        notes: str = "",
        timeout_seconds: int = 240,
    ) -> List[Dict[str, Any]]:
        """Invoke an Apify Actor synchronously and collect its dataset items."""
        logger.info("Running Apify Actor '%s' for %s/%s...", actor_id, exchange, source)
        run_info = self.client.actor(actor_id).call(
            run_input=run_input,
            run_timeout=timedelta(seconds=timeout_seconds),
            max_total_charge_usd=Decimal("2.00"),
            logger=None,
        )
        if not run_info:
            raise RuntimeError(f"Apify Actor {actor_id} returned an empty run response.")

        if isinstance(run_info, dict):
            dataset_id = str(run_info.get("defaultDatasetId", ""))
            run_id = str(run_info.get("id", ""))
            status = str(run_info.get("status", "UNKNOWN"))
        else:
            dataset_id = str(getattr(run_info, "default_dataset_id", "") or "")
            run_id = str(getattr(run_info, "id", "") or "")
            status = str(getattr(run_info, "status", "UNKNOWN") or "UNKNOWN")

        items: List[Dict[str, Any]] = []
        if dataset_id:
            items = list(self.client.dataset(dataset_id).iterate_items())
        evidence = {"actor_id": actor_id, "run_id": run_id, "dataset_id": dataset_id,
                    "status": status, "input": run_input, "items": items}
        (self.settings.data_raw_dir / f"actor_{exchange}_{source}_{run_id}.json").write_text(
            json.dumps(evidence, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

        self.run_records.append(
            ApifyRunRecord(
                exchange=exchange,
                source=source,
                actor_id=actor_id,
                run_id=run_id,
                dataset_id=dataset_id,
                status=status,
                items_fetched=len(items),
                notes=notes,
            )
        )
        logger.info(
            "Actor '%s' finished (run_id=%s, status=%s, items=%d).",
            actor_id,
            run_id,
            status,
            len(items),
        )
        if status != "SUCCEEDED":
            raise RuntimeError(f"Actor {actor_id} did not succeed: {status}")
        return items

    # ------------------------------------------------------------------
    # HKEX Source 1: LIHKG
    # ------------------------------------------------------------------
    def scrape_lihkg(self, assets: List[AssetSpec], cutoff_utc: datetime) -> List[SocialPost]:
        """Scrape LIHKG stock/finance discussions using sorted search & category 15."""
        actor_id = self.actor_map["lihkg"]

        if "lihkg-scraper" in actor_id:
            all_keywords = []
            for asset in assets:
                all_keywords.extend([asset.short_code, asset.local_name, asset.name.split()[0]])
            run_input = {
                "keywords": list(dict.fromkeys(all_keywords)),
                "categories": ["15"],
                "maxItems": self.settings.max_posts_per_source_asset * len(assets),
                "proxyConfiguration": self._proxy_config(),
            }
            try:
                items = self._run_actor(actor_id, run_input, "HKEX", "lihkg", "Store LIHKG scraper")
                return self._normalize_lihkg_items(items, assets, actor_id, cutoff_utc)
            except Exception as exc:
                logger.warning("Store LIHKG actor failed (%s); falling back to apify/playwright-scraper.", exc)
                actor_id = self.settings.apify_lihkg_actor_id

        start_urls = []
        for asset in assets:
            for query in (asset.local_name[:2], asset.short_code):
                start_urls.append(
                    {
                        "url": f"https://lihkg.com/search?q={quote(query)}&sort=desc_reply_time&type=thread",
                        "userData": {"ticker": asset.ticker, "query": query},
                    }
                )
        start_urls.append(
            {
                "url": "https://lihkg.com/category/15",
                "userData": {"ticker": "MARKET", "query": "category_15"},
            }
        )

        page_function = """
        async function pageFunction({ page, request }) {
            const apiPayloads = [];
            page.on('response', async (res) => {
                try {
                    const u = res.url();
                    if (u.includes('/api_v2/thread/') && res.status() === 200) {
                        const j = await res.json();
                        if (j && j.response && Array.isArray(j.response.items)) {
                            apiPayloads.push(...j.response.items);
                        }
                    }
                } catch (_) {}
            });

            await page.waitForTimeout(4500);
            if (request.url.includes('/search?')) {
                const sortBtn = await page.$('text=回覆新至舊');
                if (sortBtn) {
                    await sortBtn.click().catch(() => {});
                    await page.waitForTimeout(2500);
                }
            }

            if (apiPayloads.length > 0) {
                return apiPayloads.slice(0, 35).map(t => ({
                    title: t.title || '',
                    text: t.title || '',
                    url: 'https://lihkg.com/thread/' + t.thread_id + '/page/1',
                    create_time: t.create_time,
                    like_count: t.like_count || 0,
                    dislike_count: t.dislike_count || 0,
                    no_of_reply: t.no_of_reply || 0,
                    author: t.user_nickname || 'lihkg_user',
                    author_level: (t.user && t.user.level) || 1,
                    ticker: request.userData.ticker,
                    matched_query: request.userData.query,
                }));
            }

            const domRows = await page.evaluate(() => {
                const out = [];
                const seen = new Set();
                for (const a of document.querySelectorAll('a[href*="/thread/"]')) {
                    const href = a.getAttribute('href') || '';
                    if (seen.has(href)) continue;
                    seen.add(href);
                    const p = a.closest('div[class]')?.parentElement;
                    const txt = p ? p.innerText.replace(/\\n+/g, ' | ').trim() : '';
                    if (!txt) continue;
                    const parts = txt.split(' | ').map(s => s.trim()).filter(Boolean);
                    const relTime = parts.find(s => /(分鐘前|小時前|日前|個月前|年前|剛剛)/.test(s)) || '';
                    const author = parts[0] || 'lihkg_user';
                    const title = parts.slice().reverse().find(s => !/(台|頁|選擇頁數)$/.test(s) && s.length > 3) || txt.slice(0, 120);
                    out.push({
                        url: href.startsWith('http') ? href : 'https://lihkg.com' + href,
                        title,
                        text: txt.slice(0, 400),
                        create_time: relTime,
                        author,
                    });
                }
                return out.slice(0, 35);
            });

            return domRows.map(r => ({
                ...r,
                ticker: request.userData.ticker,
                matched_query: request.userData.query,
            }));
        }
        """

        run_input = {
            "startUrls": start_urls,
            "waitUntil": "domcontentloaded",
            "navigationTimeoutSecs": 35,
            "pageFunction": page_function,
            "maxRequestsPerCrawl": len(start_urls) + 2,
            "proxyConfiguration": self._proxy_config(),
        }
        items = self._run_actor(actor_id, run_input, "HKEX", "lihkg", "Playwright LIHKG scraper")
        return self._normalize_lihkg_items(items, assets, actor_id, cutoff_utc)

    def _normalize_lihkg_items(
        self,
        items: List[Dict[str, Any]],
        assets: List[AssetSpec],
        actor_id: str,
        cutoff_utc: datetime,
    ) -> List[SocialPost]:
        posts: List[SocialPost] = []
        asset_by_ticker = {a.ticker: a for a in assets}

        for row in items:
            title = str(row.get("title") or "").strip()
            text = str(row.get("text") or row.get("msg") or title).strip()
            if not text:
                continue

            ticker_hint = row.get("ticker", "MARKET")
            matched_assets: List[Tuple[AssetSpec, str]] = []
            if ticker_hint in asset_by_ticker and relevant_text(f"{title} {text}", asset_by_ticker[ticker_hint]):
                asset = asset_by_ticker[ticker_hint]
                matched_assets.append((asset, str(row.get("matched_query") or asset.short_code)))
            else:
                for asset in assets:
                    if relevant_text(f"{title} {text}", asset):
                        matched_assets.append((asset, _match_asset_query(f"{title} {text}", asset)))

            if not matched_assets:
                continue

            ts = (
                parse_timestamp_to_utc(row.get("create_time"), HKT)
                or parse_timestamp_to_utc(row.get("createdAt"), HKT)
            )
            if not ts or ts < cutoff_utc:
                continue

            likes = _safe_int(row.get("like_count") or row.get("likes"))
            comments = _safe_int(row.get("no_of_reply") or row.get("comments"))
            author_level = _safe_int(row.get("author_level") or row.get("level"), default=1)
            followers = _safe_int(row.get("author_followers"))
            url = str(row.get("url") or "")

            for asset, query in matched_assets:
                posts.append(
                    SocialPost(
                        post_id=_make_post_id("lihkg", asset.ticker, url, title, ts.isoformat()),
                        ticker=asset.ticker,
                        exchange="HKEX",
                        source="lihkg",
                        actor_id=actor_id,
                        url=url,
                        title=title,
                        text=text,
                        created_at_utc=ts,
                        author=str(row.get("author") or row.get("user_nickname") or "lihkg_user"),
                        author_followers=followers,
                        likes=likes,
                        reposts=0,
                        views=_safe_int(row.get("views")),
                        unavailable_metrics=[k for k in ("views", "author_followers", "reposts") if k not in row],
                        comments=comments,
                        matched_query=query,
                        language="zh-hk",
                    )
                )
        return posts

    # ------------------------------------------------------------------
    # HKEX Source 2: AAStocks & ETNet
    # ------------------------------------------------------------------
    def scrape_aastocks(self, assets: List[AssetSpec], cutoff_utc: datetime) -> List[SocialPost]:
        """Scrape AAStocks (with retail 利好/利淡 votes) & ETNet feeds via Apify Cheerio Scraper."""
        actor_id = self.actor_map["aastocks"]
        start_urls = []
        for asset in assets:
            start_urls.append(
                {
                    "url": f"https://www.aastocks.com/tc/stocks/analysis/stock-aafn/{asset.code}/0/all/1",
                    "userData": {"ticker": asset.ticker, "portal": "aastocks", "query": asset.code},
                }
            )
            start_urls.append(
                {
                    "url": f"https://www.etnet.com.hk/www/tc/stocks/realtime/quote_news_list.php?code={asset.short_code}",
                    "userData": {"ticker": asset.ticker, "portal": "etnet", "query": asset.short_code},
                }
            )

        page_function = """
        async function pageFunction({ $, request }) {
            const results = [];
            const portal = request.userData.portal;
            if (portal === 'aastocks') {
                $('div[ref]').each((_, el) => {
                    const $el = $(el);
                    const $link = $el.find('div.newshead4 a').first();
                    const title = ($link.attr('title') || $link.text() || '').replace(/\\s+/g, ' ').trim();
                    if (!title || title.length < 4) return;
                    const href = $link.attr('href') || '';
                    const $vote = $el.find('div.div_VoteTotal').first();
                    const dataNt = $vote.attr('data-nt') || '';
                    const recommends = $el.find('.divRecommend .value').first().text().trim() || '0';
                    const bullishVotes = $el.find('.divBullish .value').first().text().trim() || '0';
                    const bearishVotes = $el.find('.divBearish .value').first().text().trim() || '0';
                    const bodyText = $el.text().replace(/\\s+/g, ' ').trim();
                    results.push({
                        title: title.slice(0, 300),
                        text: bodyText.slice(0, 1200),
                        url: href.startsWith('http') ? href : ('https://www.aastocks.com' + href),
                        published: dataNt,
                        likes: recommends,
                        bullishVotes,
                        bearishVotes,
                        ticker: request.userData.ticker,
                        matched_query: request.userData.query,
                        portal: 'aastocks',
                    });
                });
            } else {
                $('a[href*="quote_news_detail"]').each((_, el) => {
                    const $a = $(el);
                    const title = $a.text().replace(/\\s+/g, ' ').trim();
                    if (!title || title.length < 4) return;
                    const href = $a.attr('href') || '';
                    const rowText = ($a.closest('tr, div, li').text() || '').replace(/\\s+/g, ' ').trim();
                    const dateMatch = rowText.match(/\\d{2}\\/\\d{2}\\/\\d{4}\\s+\\d{2}:\\d{2}/);
                    results.push({
                        title: title.slice(0, 300),
                        text: rowText.slice(0, 1200),
                        url: href.startsWith('http') ? href : ('https://www.etnet.com.hk/www/tc/stocks/realtime/' + href),
                        published: dateMatch ? dateMatch[0] : '',
                        likes: '0',
                        ticker: request.userData.ticker,
                        matched_query: request.userData.query,
                        portal: 'etnet',
                    });
                });
            }
            return results.slice(0, 30);
        }
        """

        run_input = {
            "startUrls": start_urls,
            "pageFunction": page_function,
            "maxRequestsPerCrawl": len(start_urls) + 5,
            "proxyConfiguration": self._proxy_config(),
        }
        items = self._run_actor(actor_id, run_input, "HKEX", "aastocks", "AAStocks & ETNet Cheerio scraper")

        posts: List[SocialPost] = []
        seen_ids: set[str] = set()
        for row in items:
            title = str(row.get("title") or "").strip()
            text = str(row.get("text") or title).strip()
            ticker = str(row.get("ticker") or "")
            if not title or not ticker:
                continue
            ts = parse_timestamp_to_utc(row.get("published"), HKT)
            if not ts or ts < cutoff_utc:
                continue

            bull_v = _safe_int(row.get("bullishVotes"))
            bear_v = _safe_int(row.get("bearishVotes"))
            if bull_v + bear_v == 0:
                continue  # Portal news without observed community votes is not a social source.
            if bull_v > bear_v * 1.3 and bull_v >= 3:
                text = f"{text} 利好 睇好"
            elif bear_v > bull_v * 1.3 and bear_v >= 3:
                text = f"{text} 利淡 睇淡"

            url = str(row.get("url") or "")
            pid = _make_post_id("aastocks", ticker, url, title, ts.isoformat())
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            likes = _safe_int(row.get("likes")) + bull_v + bear_v
            posts.append(
                SocialPost(
                    post_id=pid,
                    ticker=ticker,
                    exchange="HKEX",
                    source="aastocks",
                    actor_id=actor_id,
                    url=url,
                    title=title,
                    text=text,
                    created_at_utc=ts,
                    author=str(row.get("portal") or "aastocks"),
                    author_followers=0,
                    content_kind="community_votes",
                    bullish_votes=bull_v,
                    bearish_votes=bear_v,
                    unavailable_metrics=["author_followers", "views", "reposts", "comments"],
                    likes=likes,
                    reposts=0,
                    views=0,
                    comments=0,
                    matched_query=str(row.get("matched_query") or ticker),
                    language="zh-hk",
                )
            )
        return posts

    # ------------------------------------------------------------------
    # KRX Source 1: Naver Finance Stock Discussion Boards (종목토론실)
    # ------------------------------------------------------------------
    def scrape_naver_finance(self, assets: List[AssetSpec], cutoff_utc: datetime) -> List[SocialPost]:
        """Scrape Naver Finance 종목토론실 via Naver's front-api JSON endpoint."""
        actor_id = self.actor_map["naver_finance"]

        if "naver-stock-discussion-scraper" in actor_id:
            run_input = {
                "stocks": [asset.code for asset in assets],
                "maxPosts": self.settings.max_posts_per_source_asset,
            }
            try:
                items = self._run_actor(actor_id, run_input, "KRX", "naver_finance", "Store Naver Stock Discussion")
                return self._normalize_naver_items(items, assets, actor_id, cutoff_utc)
            except Exception as exc:
                logger.warning("Store Naver actor failed (%s); falling back to apify/cheerio-scraper.", exc)
                actor_id = self.settings.apify_naver_actor_id

        start_urls = [
            {
                "url": f"https://m.stock.naver.com/front-api/discussion/list?discussionType=domesticStock&itemCode={asset.code}&pageSize=40",
                "userData": {"ticker": asset.ticker, "code": asset.code, "query": asset.code, "page": 1, "cutoff": cutoff_utc.isoformat()},
            }
            for asset in assets
        ]

        page_function = """
        async function pageFunction({ json, body, request, enqueueRequest }) {
            let payload = json;
            if (!payload && body) {
                try { payload = JSON.parse(typeof body === 'string' ? body : body.toString('utf8')); } catch (_) {}
            }
            const posts = (payload && payload.result && Array.isArray(payload.result.posts)) ? payload.result.posts : [];
            const offset = payload?.result?.lastOffset;
            const oldest = posts.length ? new Date(posts[posts.length - 1].writtenAt + '+09:00') : null;
            if (offset && posts.length && request.userData.page < 10 && oldest > new Date(request.userData.cutoff)) {
                const next = new URL(request.url);
                next.searchParams.set('offset', offset);
                await enqueueRequest({url: next.href, userData: {...request.userData, page: request.userData.page + 1}});
            }
            return posts.map(p => ({
                id: p.id,
                ticker: request.userData.ticker,
                stockCode: p.itemCode || request.userData.code,
                title: p.title || '',
                text: p.contentSwReplacedButImg || p.title || '',
                date: p.writtenAt || '',
                author: (p.writer && p.writer.nickname) || 'naver_user',
                isHolderVerified: Boolean(p.writer && p.writer.isHolderVerified),
                likes: p.recommendCount || 0,
                dislikes: p.notRecommendCount || 0,
                views: p.viewCount || 0,
                url: 'https://m.stock.naver.com/domestic/stock/' + request.userData.code + '/discussion/' + p.id,
                matched_query: request.userData.query,
            }));
        }
        """

        run_input = {
            "startUrls": start_urls,
            "additionalMimeTypes": ["application/json"],
            "pageFunction": page_function,
            "maxRequestsPerCrawl": len(start_urls) * 10,
            "proxyConfiguration": self._proxy_config(),
        }
        items = self._run_actor(actor_id, run_input, "KRX", "naver_finance", "Naver discussion cursor pagination; capped at 10 pages per asset")
        return self._normalize_naver_items(items, assets, actor_id, cutoff_utc)

    def _normalize_naver_items(
        self,
        items: List[Dict[str, Any]],
        assets: List[AssetSpec],
        actor_id: str,
        cutoff_utc: datetime,
    ) -> List[SocialPost]:
        posts: List[SocialPost] = []
        code_to_asset = {a.code: a for a in assets}
        ticker_to_asset = {a.ticker: a for a in assets}
        seen_ids: set[str] = set()

        for row in items:
            asset = ticker_to_asset.get(str(row.get("ticker", ""))) or code_to_asset.get(str(row.get("stockCode", "")))
            if not asset:
                continue
            title = str(row.get("title") or "").strip()
            text = str(row.get("text") or row.get("content") or title).strip()
            if not text:
                continue

            ts = parse_timestamp_to_utc(row.get("date") or row.get("createdAt"), KST)
            if not ts or ts < cutoff_utc:
                continue

            url = str(row.get("url") or "")
            pid = _make_post_id("naver_finance", asset.ticker, url, title, ts.isoformat())
            if pid in seen_ids:
                continue
            seen_ids.add(pid)

            verified_boost = 150 if row.get("isHolderVerified") else 20
            posts.append(
                SocialPost(
                    post_id=pid,
                    ticker=asset.ticker,
                    exchange="KRX",
                    source="naver_finance",
                    actor_id=actor_id,
                    url=url,
                    title=title,
                    text=text,
                    created_at_utc=ts,
                    author=str(row.get("author") or "naver_user"),
                    author_followers=_safe_int(row.get("author_followers")),
                    unavailable_metrics=["author_followers", "reposts", "comments"],
                    likes=_safe_int(row.get("likes") or row.get("sympathy")),
                    reposts=0,
                    views=_safe_int(row.get("views")),
                    comments=_safe_int(row.get("comments")),
                    matched_query=str(row.get("matched_query") or asset.code),
                    language="ko",
                )
            )
        return posts

    # ------------------------------------------------------------------
    # KRX Source 2: Daum Finance Forums
    # ------------------------------------------------------------------
    def scrape_daum_finance(self, assets: List[AssetSpec], cutoff_utc: datetime) -> List[SocialPost]:
        """Disabled until a discussion-specific extraction contract is verified.

        Stock-page table rows are fundamentals, not community posts. Naver and
        public Telegram channels supply KRX sources; quality gates enforce coverage.
        """
        self.run_records.append(ApifyRunRecord(
            exchange="KRX", source="daum_finance", actor_id=self.actor_map["daum_finance"],
            run_id="not-run", dataset_id="", status="DISABLED_UNVERIFIED",
            notes="Generic financial tables rejected; use Naver and Telegram."))
        return []

    # ------------------------------------------------------------------
    # Source 3 per Exchange: Public Telegram Channels (t.me/s/<ch>?q=<query>)
    # ------------------------------------------------------------------
    def scrape_telegram_channels(
        self,
        exchange: str,
        channels: List[str],
        assets: List[AssetSpec],
        cutoff_utc: datetime,
    ) -> List[SocialPost]:
        """Scrape public Telegram web preview pages (t.me/s/<channel>?q=<query>) via Apify."""
        clean_channels = [
            c.strip().lstrip("@").replace("https://t.me/s/", "").replace("https://t.me/", "")
            for c in channels
            if c.strip()
        ]
        if not clean_channels:
            return []

        actor_id = self.actor_map["telegram"]
        start_urls = []
        for ch in clean_channels:
            for asset in assets:
                query = asset.local_name if exchange == "KRX" else asset.local_name[:2]
                start_urls.append(
                    {
                        "url": f"https://t.me/s/{ch}?q={quote(query)}",
                        "userData": {"channel": ch, "ticker": asset.ticker, "query": query},
                    }
                )

        page_function = """
        async function pageFunction({ $, request }) {
            const subText = $('.tgme_channel_info_counter .counter_value').first().text().trim();
            const posts = [];
            $('.tgme_widget_message').each((_, el) => {
                const $el = $(el);
                const text = $el.find('.tgme_widget_message_text').text().replace(/\\s+/g, ' ').trim();
                const timeIso = $el.find('.tgme_widget_message_date time').attr('datetime') || '';
                const url = $el.find('.tgme_widget_message_date').attr('href') || '';
                const views = $el.find('.tgme_widget_message_views').text().trim() || '0';
                const author = $el.find('.tgme_widget_message_owner_name').text().trim() || request.userData.channel;
                if (!text) return;
                posts.push({
                    text: text.slice(0, 1500),
                    timeIso,
                    url,
                    views,
                    author,
                    subscribers: subText,
                    channel: request.userData.channel,
                    ticker: request.userData.ticker,
                    query: request.userData.query,
                });
            });
            return posts;
        }
        """

        run_input = {
            "startUrls": start_urls,
            "pageFunction": page_function,
            "maxRequestsPerCrawl": len(start_urls) + 5,
            "proxyConfiguration": self._proxy_config(),
        }
        items = self._run_actor(actor_id, run_input, exchange, "telegram", f"Telegram channels: {clean_channels}")

        posts: List[SocialPost] = []
        seen_ids: set[str] = set()
        asset_by_ticker = {a.ticker: a for a in assets}
        for row in items:
            text = str(row.get("text") or "").strip()
            ts = parse_timestamp_to_utc(row.get("timeIso"), timezone.utc)
            if not text or not ts or ts < cutoff_utc:
                continue
            ticker = str(row.get("ticker") or "")
            asset = asset_by_ticker.get(ticker)
            if not asset:
                continue
            if not relevant_text(text, asset):
                continue
            url = str(row.get("url") or "")
            pid = _make_post_id("telegram", asset.ticker, url, text[:80], ts.isoformat())
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            posts.append(
                SocialPost(
                    post_id=pid,
                    ticker=asset.ticker,
                    exchange=exchange,
                    source="telegram",
                    actor_id=actor_id,
                    url=url,
                    title=text[:100],
                    text=text,
                    created_at_utc=ts,
                    author=str(row.get("author") or row.get("channel")),
                    author_followers=_safe_int(row.get("subscribers")),
                    likes=0,
                    reposts=0,
                    views=_safe_int(row.get("views")),
                    comments=0,
                    matched_query=str(row.get("query") or _match_asset_query(text, asset)),
                    language="zh-hk" if exchange == "HKEX" else "ko",
                )
            )
        return posts

    # ------------------------------------------------------------------
    # Orchestrate all exchanges & sources
    # ------------------------------------------------------------------
    def scrape_all(
        self,
        assets: Iterable[AssetSpec] | None = None,
        lookback_days: Optional[int] = None,
    ) -> Tuple[List[SocialPost], List[ApifyRunRecord]]:
        """Run Apify scraping across all configured exchanges (>= 2 distinct sources per exchange)."""
        target_assets = list(assets) if assets is not None else list(ASSETS)
        days = lookback_days or self.settings.lookback_social_days
        cutoff_utc = datetime.now(timezone.utc) - timedelta(days=days)

        hkex_assets = [a for a in target_assets if a.exchange == "HKEX"]
        krx_assets = [a for a in target_assets if a.exchange == "KRX"]
        all_posts: List[SocialPost] = []

        def collect(fn, *args):
            try:
                return fn(*args)
            except Exception as exc:
                logger.error("Source %s failed: %s", fn.__name__, type(exc).__name__)
                self.run_records.append(ApifyRunRecord(exchange="HKEX" if args[0] == hkex_assets else "KRX",
                    source=fn.__name__, actor_id="see_actor_map", run_id="error", dataset_id="",
                    status="FAILED", notes=type(exc).__name__))
                return []

        if hkex_assets:
            if self.settings.enable_lihkg:
                all_posts.extend(collect(self.scrape_lihkg, hkex_assets, cutoff_utc))
            all_posts.extend(collect(self.scrape_aastocks, hkex_assets, cutoff_utc))
            if self.settings.hkex_telegram_channels.strip():
                all_posts.extend(
                    self.scrape_telegram_channels(
                        "HKEX",
                        self.settings.hkex_telegram_channels.split(","),
                        hkex_assets,
                        cutoff_utc,
                    )
                )

        if krx_assets:
            all_posts.extend(collect(self.scrape_naver_finance, krx_assets, cutoff_utc))
            all_posts.extend(collect(self.scrape_daum_finance, krx_assets, cutoff_utc))
            if self.settings.krx_telegram_channels.strip():
                all_posts.extend(
                    self.scrape_telegram_channels(
                        "KRX",
                        list(dict.fromkeys((self.settings.krx_telegram_channels + "," + self.settings.krx_supplemental_channels).split(","))),
                        krx_assets,
                        cutoff_utc,
                    )
                )

        deduped: Dict[str, SocialPost] = {post.post_id: post for post in all_posts}
        logger.info("Total deduplicated Apify social posts within last %d days: %d", days, len(deduped))
        return list(deduped.values()), self.run_records
