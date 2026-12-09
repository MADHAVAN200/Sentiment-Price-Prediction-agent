from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest

from src.config.assets import get_assets_by_exchange
from src.config.settings import Settings
from src.features.technicals import add_technical_indicators
from src.ingestion.apify_scraper import ApifySocialScraper
from src.ingestion.exa_news import _parse_exa_date
from src.ingestion.offline_market import synthetic_market_data
from src.ingestion.quality import audit_sources, relevant_text
from src.ingestion.schemas import SocialPost, NewsArticle
from src.features.feature_builder import ALL_FEATURES
from src.modeling import predictor
from src.reporting.forecast_ledger import record_and_evaluate


def test_rsi_rising_falling_and_flat():
    for values, expected in [(np.arange(100., 130.), 100), (np.arange(130., 100., -1), 0), (np.full(30, 100.), 50)]:
        frame = pd.DataFrame({'close': values, 'high': values+1, 'low': values-1, 'volume': 100, 'log_return_1d': 0})
        assert add_technical_indicators(frame).rsi_14.iloc[-1] == expected


def test_irrelevant_lihkg_search_result_is_not_a_post():
    asset = get_assets_by_exchange('HKEX')[1]
    scraper = ApifySocialScraper(Settings(_env_file=None, apify_api_token='fake'))
    now = datetime.now(timezone.utc)
    rows = [{'ticker': asset.ticker, 'title': 'Football championship', 'text': 'Football results', 'create_time': now.isoformat(), 'url': 'https://lihkg.com/thread/1'}]
    assert scraper._normalize_lihkg_items(rows, [asset], 'test', now-timedelta(days=10)) == []


def test_numeric_ticker_requires_boundaries():
    asset = get_assets_by_exchange('HKEX')[0]
    assert not relevant_text('The price is 17001', asset)
    assert relevant_text('00700 earnings', asset)


def test_missing_news_date_is_not_replaced_with_now():
    assert _parse_exa_date(None) is None
    assert _parse_exa_date('not a date') is None
    from src.ingestion.apify_scraper import parse_timestamp_to_utc
    assert parse_timestamp_to_utc('2026.99.99 25:66') is None
    assert parse_timestamp_to_utc(1e100) is None


def test_quality_rejects_future_fundamentals_and_duplicates():
    asset = get_assets_by_exchange('KRX')[0]
    now = datetime.now(timezone.utc)
    base = dict(ticker=asset.ticker, exchange=asset.exchange, actor_id='test', text='stock discussion', created_at_utc=now, source='naver_finance')
    posts = [SocialPost(post_id='a', url='https://example.org/a', **base)]
    posts += [posts[0].model_copy(update={'post_id':'b'}), posts[0].model_copy(update={'post_id':'c', 'url':'https://example.org/c', 'created_at_utc':now+timedelta(days=1)}), posts[0].model_copy(update={'post_id':'d', 'url':'https://example.org/d', 'content_kind':'fundamentals'})]
    valid, _, report = audit_sources(posts, [], [asset], now=now)
    assert len(valid) == 1
    assert not report['passed']
    assert report['rejected'] == {'duplicate_url':1, 'outside_time_window':1, 'not_social_discussion':1}


def test_walk_forward_purges_unavailable_cross_exchange_labels(monkeypatch):
    class ZeroModel:
        def __init__(self, **kwargs): pass
        def fit(self, X, y): pass
        def predict(self, X): return np.zeros(len(X))
    monkeypatch.setattr(predictor, '_MultiModelEnsemble', ZeroModel)
    assets = get_assets_by_exchange('ALL')
    panel = pd.concat(synthetic_market_data(assets, 60).values(), ignore_index=True)
    for col in ALL_FEATURES:
        if col not in panel:
            panel[col] = 0
    # Simulate a holiday-delayed label.
    panel.loc[0, 'target_available_utc'] = panel.close_utc.max()
    _, oos = predictor._walk_forward_cv(panel.dropna(subset=['target_log_return_n1']), ALL_FEATURES, 'test')
    assert (oos.train_max_label_utc < oos.train_cutoff_utc).all()
    assert oos.train_sentiment_rows.eq(0).all()


def test_sharpe_groups_cross_section_by_date():
    y = np.log1p(np.array([.02, -.01, -.03, .01]))
    pred = np.full(4, .01)
    m = predictor._evaluate_oos_array('test', y, pred, ['a', 'a', 'b', 'b'])
    daily = np.array([.005, -.01]) - .001
    assert m.n_evaluation_dates == 2
    assert m.strategy_sharpe_ann == round(daily.mean()/daily.std()*np.sqrt(252), 2)


def test_forward_ledger_never_scores_late_forecasts(tmp_path):
    # An old forecast issued now must be marked retrospective when outcome already exists.
    from dataclasses import make_dataclass
    Forecast = make_dataclass('Forecast', ['ticker', 'forecast_as_of_utc', 'predicted_close_n1'])
    f = Forecast('TEST', '2020-01-01T08:00:00Z', 101.)
    market = {'TEST': pd.DataFrame({'close_utc':pd.to_datetime(['2020-01-02T08:00:00Z']), 'close':[102.]})}
    outcome = record_and_evaluate(tmp_path, [f], market, 'test', 'live')
    assert outcome[0]['status'] == 'retrospective_not_scored'
    assert outcome[0]['error_pct'] is None
    with pytest.raises(FileExistsError):
        record_and_evaluate(tmp_path, [f], market, 'test', 'live')


def test_disabled_daum_does_not_scrape_financial_tables():
    scraper = ApifySocialScraper(Settings(_env_file=None, apify_api_token='fake'))
    assert scraper.scrape_daum_finance(get_assets_by_exchange('KRX'), datetime.now(timezone.utc)) == []
    assert scraper.run_records[-1].status == 'DISABLED_UNVERIFIED'


def test_shortened_exchange_session():
    from src.ingestion.market_data import _session_close_utc
    assert _session_close_utc(pd.Timestamp('2026-12-24'), 'HKEX') == pd.Timestamp('2026-12-24T04:00:00Z')
    assert _session_close_utc(pd.Timestamp('2026-12-08'), 'KRX') == pd.Timestamp('2026-12-08T06:30:00Z')


def test_community_sentiment_uses_observed_votes_not_headline():
    from src.sentiment.analyzer import MultilingualSentimentAnalyzer
    p = SocialPost(post_id='vote', ticker='0700.HK', exchange='HKEX', source='aastocks', actor_id='test',
                   text='crash terrible loss', created_at_utc=datetime.now(timezone.utc),
                   content_kind='community_votes', bullish_votes=9, bearish_votes=1)
    assert MultilingualSentimentAnalyzer().score_social_posts([p])['vote'].score == .8
