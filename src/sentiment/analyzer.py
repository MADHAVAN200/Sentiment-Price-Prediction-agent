"""Multilingual (EN + Traditional Chinese/Cantonese + Korean) financial sentiment scorer.

Combines calibrated financial domain lexicons across English, HK Cantonese/Traditional Chinese
(LIHKG/AAStocks), and Korean retail/institutional terminology (Naver/Daum) with optional
HuggingFace transformer support, plus engagement & author follower weighting.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from src.ingestion.schemas import NewsArticle, SocialPost

logger = logging.getLogger(__name__)

# Weighted phrase lexicons (positive > 0, negative < 0)
_EN_LEXICON: Dict[str, float] = {
    "bullish": 0.80,
    "breakout": 0.75,
    "upgrade": 0.75,
    "upgraded": 0.75,
    "beat": 0.70,
    "beats": 0.70,
    "outperform": 0.70,
    "surge": 0.75,
    "surges": 0.75,
    "rally": 0.70,
    "accumulation": 0.65,
    "strong": 0.50,
    "strength": 0.55,
    "buy": 0.60,
    "buying": 0.55,
    "long": 0.45,
    "expansion": 0.55,
    "momentum": 0.45,
    "upside": 0.65,
    "rebound": 0.55,
    "guidance raised": 0.85,
    "buyback": 0.65,
    "record high": 0.80,
    "bearish": -0.80,
    "downgrade": -0.75,
    "downgraded": -0.75,
    "miss": -0.70,
    "misses": -0.70,
    "underperform": -0.70,
    "selloff": -0.75,
    "sell-off": -0.75,
    "crash": -0.90,
    "plunge": -0.85,
    "slump": -0.75,
    "weak": -0.55,
    "headwinds": -0.60,
    "cautious": -0.45,
    "risk": -0.35,
    "cut": -0.50,
    "target cut": -0.80,
    "short": -0.45,
    "loss": -0.65,
    "layoffs": -0.60,
    "regulatory pressure": -0.70,
    "margin pressure": -0.65,
}

_ZH_HK_LEXICON: Dict[str, float] = {
    "利好": 0.80,
    "睇好": 0.75,
    "爆升": 0.90,
    "大升": 0.80,
    "破頂": 0.85,
    "突破": 0.70,
    "追入": 0.65,
    "加倉": 0.70,
    "買入": 0.65,
    "見底": 0.60,
    "反彈": 0.55,
    "強勁": 0.65,
    "勝預期": 0.85,
    "上調目標價": 0.85,
    "目標價上調": 0.85,
    "看高一線": 0.70,
    "回購": 0.65,
    "資金流入": 0.70,
    "牛市": 0.75,
    "掃貨": 0.70,
    "利淡": -0.80,
    "睇淡": -0.75,
    "插水": -0.90,
    "散水": -0.80,
    "走貨": -0.70,
    "大跌": -0.85,
    "暴跌": -0.90,
    "穿底": -0.85,
    "穿位": -0.75,
    "止蝕": -0.70,
    "蟹貨": -0.70,
    "沽空": -0.75,
    "沽壓": -0.70,
    "虧損": -0.75,
    "裁員": -0.65,
    "下調目標價": -0.85,
    "乏力": -0.60,
    "再試低位": -0.70,
    "割韭菜": -0.80,
    "垃圾": -0.75,
}

_KO_LEXICON: Dict[str, float] = {
    "상한가": 0.95,
    "떡상": 0.90,
    "폭등": 0.90,
    "급등": 0.80,
    "호재": 0.80,
    "강력매수": 0.85,
    "매수": 0.65,
    "순매수": 0.70,
    "돌파": 0.70,
    "신고가": 0.85,
    "실적개선": 0.80,
    "실적 개선": 0.80,
    "어닝서프라이즈": 0.85,
    "목표가 상향": 0.85,
    "반등": 0.60,
    "우상향": 0.75,
    "저점": 0.45,
    "유입": 0.55,
    "기대": 0.40,
    "존버": 0.30,
    "하한가": -0.95,
    "떡락": -0.90,
    "폭락": -0.90,
    "급락": -0.85,
    "악재": -0.80,
    "매도": -0.65,
    "차익 매도": -0.60,
    "손절": -0.75,
    "공매도": -0.70,
    "적자": -0.75,
    "하락": -0.65,
    "물타기": -0.45,
    "설거지": -0.85,
    "고점 부담": -0.65,
    "우려": -0.50,
    "주의": -0.35,
    "출회": -0.45,
}

_EN_NEGATIONS = {"not", "no", "never", "dont", "don't", "isnt", "isn't", "lack", "without"}
_CJK_NEGATIONS = ("唔", "無", "未", "不", "非", "沒", "안", "못", "없")
_INTENSIFIERS = ("very", "massive", "huge", "strong", "勁", "大", "極", "爆", "폭", "강력", "대박")


@dataclass
class ScoredItem:
    """Sentiment result attached to an individual post or news article."""

    item_id: str
    score: float  # [-1.0, +1.0]
    weight: float  # engagement / relevance weight > 0
    label: str  # "bullish" | "bearish" | "neutral"


def score_multilingual_text(text: str) -> float:
    """Score financial sentiment in [-1.0, +1.0] across EN, Traditional Chinese, and Korean."""
    if not text or not text.strip():
        return 0.0

    cleaned = text.strip()
    lower = cleaned.lower()
    tokens = re.findall(r"[a-zA-Z\-']+", lower)

    total_score = 0.0
    hits = 0

    # 1. English token + bigram matching with simple negation window
    for i, tok in enumerate(tokens):
        bigram = f"{tokens[i-1]} {tok}" if i > 0 else ""
        val = _EN_LEXICON.get(bigram)
        matched_len = 2 if val is not None else 1
        if val is None:
            val = _EN_LEXICON.get(tok)
        if val is not None:
            window = tokens[max(0, i - matched_len - 2) : max(0, i - matched_len + 1)]
            if any(w in _EN_NEGATIONS for w in window):
                val = -0.65 * val
            if any(w in _INTENSIFIERS for w in window):
                val *= 1.2
            total_score += val
            hits += 1

    # 2. Traditional Chinese / Cantonese & Korean phrase matching
    for lexicon in (_ZH_HK_LEXICON, _KO_LEXICON):
        for phrase, base_val in lexicon.items():
            start_idx = 0
            while True:
                idx = cleaned.find(phrase, start_idx)
                if idx == -1:
                    break
                prefix = cleaned[max(0, idx - 3) : idx]
                val = base_val
                if any(neg in prefix for neg in _CJK_NEGATIONS):
                    val = -0.65 * val
                if any(inten in prefix for inten in _INTENSIFIERS):
                    val *= 1.15
                total_score += val
                hits += 1
                start_idx = idx + len(phrase)

    if hits == 0:
        return 0.0

    # Smooth saturation into [-1, +1] preserving magnitude of multiple signals
    normalized = total_score / math.sqrt(hits + 0.5)
    return float(max(-1.0, min(1.0, math.tanh(normalized))))


def compute_social_weight(post: SocialPost) -> float:
    """Compute engagement + author follower credibility weight."""
    engagement = post.likes + 2.0 * post.reposts + 1.5 * post.comments + 0.05 * post.views
    eng_factor = 1.0 + math.log1p(max(0.0, engagement))
    follower_factor = 1.0 + 0.20 * math.log1p(max(0.0, post.author_followers) / 100.0)
    return float(eng_factor * follower_factor)


def compute_news_weight(article: NewsArticle) -> float:
    """Compute relevance weight for Exa news items."""
    return float(1.0 + max(0.0, article.exa_score))


def label_from_score(score: float, threshold: float = 0.08) -> str:
    if score >= threshold:
        return "bullish"
    if score <= -threshold:
        return "bearish"
    return "neutral"


class MultilingualSentimentAnalyzer:
    """Batch sentiment analyzer supporting lexicon (default) and optional HF transformer backend."""

    def __init__(self, backend: str = "lexicon") -> None:
        self.backend = backend.lower()
        self._hf_pipeline = None
        if self.backend in ("transformer", "hybrid"):
            self._init_transformer()

    def _init_transformer(self) -> None:
        try:
            from transformers import pipeline

            logger.info("Loading multilingual transformer sentiment model...")
            self._hf_pipeline = pipeline(
                "sentiment-analysis",
                model="cardiffnlp/twitter-xlm-roberta-base-sentiment",
                truncation=True,
                max_length=256,
            )
        except Exception as exc:
            logger.warning("Transformer backend unavailable (%s); falling back to multilingual lexicon.", exc)
            self._hf_pipeline = None

    def score_text(self, text: str) -> float:
        lex_score = score_multilingual_text(text)
        if self._hf_pipeline is None or self.backend == "lexicon":
            return lex_score

        try:
            out = self._hf_pipeline(text[:512])[0]
            lbl = str(out.get("label", "")).lower()
            conf = float(out.get("score", 0.5))
            if "pos" in lbl or lbl.endswith("2"):
                tf_score = conf
            elif "neg" in lbl or lbl.endswith("0"):
                tf_score = -conf
            else:
                tf_score = 0.0
            if self.backend == "transformer":
                return float(tf_score)
            return float(0.55 * lex_score + 0.45 * tf_score)
        except Exception:
            return lex_score

    def score_social_posts(self, posts: List[SocialPost]) -> Dict[str, ScoredItem]:
        """Return mapping post_id -> ScoredItem."""
        results: Dict[str, ScoredItem] = {}
        for post in posts:
            if post.content_kind == "community_votes":
                total = post.bullish_votes + post.bearish_votes
                s = (post.bullish_votes - post.bearish_votes) / total if total else 0.0
            else:
                s = self.score_text(post.combined_text)
            w = compute_social_weight(post)
            results[post.post_id] = ScoredItem(
                item_id=post.post_id,
                score=s,
                weight=w,
                label=label_from_score(s),
            )
        return results

    def score_news_articles(self, articles: List[NewsArticle]) -> Dict[str, ScoredItem]:
        """Return mapping article_id -> ScoredItem."""
        results: Dict[str, ScoredItem] = {}
        for art in articles:
            s = self.score_text(art.combined_text)
            w = compute_news_weight(art)
            results[art.article_id] = ScoredItem(
                item_id=art.article_id,
                score=s,
                weight=w,
                label=label_from_score(s),
            )
        return results
