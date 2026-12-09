# Methodology and technical reference

For setup and CLI commands, see [README](../README.md). This document describes the data pipeline, feature alignment, and evaluation methodology.

## Assets

| Exchange | Assets |
|---|---|
| HKEX | Tencent `0700.HK`, Alibaba `9988.HK`, Meituan `3690.HK`, Xiaomi `1810.HK`, HSBC `0005.HK` |
| KRX | Samsung `005930.KS`, SK Hynix `000660.KS`, NAVER `035420.KS`, Kakao `035720.KS`, Hyundai `005380.KS` |

Ticker codes, cashtags, local names and English aliases are in `src/config/assets.py`.

## Architecture

```text
Apify social sources + Exa dated news + Yahoo completed OHLCV
    -> source/time/relevance/deduplication quality checks
    -> multilingual sentiment and observed engagement
    -> exchange-calendar UTC alignment and technical features
    -> timestamp-purged expanding-window evaluation
    -> close-time next-session forecasts and support/resistance
    -> HTML / PNG / JSON / CSV reports + archived forecast outcomes
```

## Social sources and provenance

| Source | Actor | Policy |
|---|---|---|
| LIHKG | `apify/playwright-scraper` | Optional `ENABLE_LIHKG=true`; disabled by default after live timeouts |
| AAStocks | `apify/cheerio-scraper` | Only items with observed community bullish/bearish votes qualify; not described as authored discussions |
| Naver Finance discussion | `apify/cheerio-scraper` | Real discussion IDs; cursor pagination, capped at ten pages per asset |
| Public Telegram channels | `apify/cheerio-scraper` | Observed timestamps and ticker/name matches |
| Daum | disabled | Previous generic stock-table extraction was invalid |

The live quality gate requires two usable social source types and dated news for **each ticker**. Public-source availability varies; failing coverage is reported rather than filled with synthetic data. Collection is a bounded sample from the requested ten-day window, not every post. Channels are configurable in `.env`.

Unknown engagement fields are marked in `unavailable_metrics`; numeric zero placeholders add no credibility weight. Portal votes have `content_kind=community_votes`.

Each new run has a unique directory. Actor evidence records input, run ID, dataset ID, status and rows. Calls have a timeout and USD 2 maximum-charge parameter; provider plans and quotas vary. Errors never count as valid sources.

References: [Apify Cheerio Scraper](https://apify.com/apify/cheerio-scraper), [Exa Search API](https://exa.ai/docs/reference/search).

## Prediction and evaluation contract

- Exchange calendars supply session closes, including shortened sessions. Unfinished bars are excluded.
- Publications map to the first session close at or after publication. Rolling features look backward.
- The model predicts next-session log return, then reconstructs price.
- Training labels must be available before the first evaluation timestamp in each fold.
- Unchanged-price, previous-return, technical-only and sentiment-plus-technical models use identical evaluation rows.
- RMSE/MAE use simple-return percentage errors. Rank IC is pooled Spearman correlation, not daily cross-sectional IC. Sharpe uses equal-weight daily sign positions and illustrative 10 bp round-trip cost; execution at the observed close is idealized.
- Folds export sentiment training rows/dates and label timestamps. Fewer than 20 sentiment-bearing training dates triggers an insufficient-history warning; that threshold does not establish statistical significance.
- With fewer than 20 sentiment-bearing training dates, issued forecasts use a technical-only fallback. The full sentiment model remains visible in evaluation for comparison; the actual forecast model is exported per ticker.
- Forecast inputs stop at each asset's completed close, matching validation. Later sentiment is displayed separately, not retroactively injected into a close-time model. Position heuristics use close-time features. An intraday forecast requires separate training.
- ATR bands are scenario ranges, not confidence intervals. Support/resistance combines confirmed swings, floor pivots and approximate daily-close volume profile.
- Current scraped engagement and revised text are not historical point-in-time snapshots. Retrospective sentiment evaluation can be biased; issued forecasts and later outcomes are the stronger check.

`data/forecast_history/` stores issued forecasts without overwriting them. Each live run reconciles earlier predictions against new bars into `forward_outcomes.json`. Predictions issued after their target close are retrospective and not scored prospectively. Run again after the next session for actual outcomes; no future result is fabricated.

## Outputs

Each `runs/<run-id>/` contains raw observations, market CSVs, processed panel, quality audit, metadata and reports. Successful reports are copied to `reports/` (live) or `demo_reports/` (demo).

- `sentiment_report.html`: self-contained ranked tables, charts and validation warnings
- `summary_report.md`: textual results and limitations
- `predictions.csv` / `predictions.json`: forecasts, sources and cutoff timestamps
- `oos_predictions.csv`: evaluation predictions and training-cutoff evidence
- `data_quality.json`: source counts, observed days, missing fields and rejected rows
- `forward_outcomes.json`: pending and observed prospective outcomes
- `figures/`: PNG charts

Legacy files outside `runs/` are not evidence of the corrected implementation. Use a newly generated report and run ID.

## Tests and reproducibility

`python -m pytest -q` is offline. Tests cover extraction regressions, timestamps, duplicates, source coverage, RSI, exchange alignment, cross-exchange label availability, daily return aggregation, forecast timing and report generation. GitHub Actions runs tests and uploads a synthetic report.

`requirements-lock.txt` pins tested direct dependencies, not the complete transitive environment. Optional transformer: `pip install -e '.[transformer]'`. The default is the lexicon backend; fallback is logged. No multilingual financial accuracy benchmark is claimed without labeled evaluation.

