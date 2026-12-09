"""Accumulate accepted observations from archived successful live collections."""
import json
from src.ingestion.schemas import SocialPost, NewsArticle


def merge_history(root, current_posts, current_news, earliest_utc):
    posts, news = {}, {}
    for run in sorted((root / "runs").glob("*")):
        meta_path = run / "run.json"
        if not meta_path.exists():
            continue
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if metadata.get("mode") != "live" or not metadata.get("quality_passed"):
            continue
        for name, model, target, id_field, date_field in (
            ("accepted_social.json", SocialPost, posts, "post_id", "created_at_utc"),
            ("accepted_news.json", NewsArticle, news, "article_id", "published_at_utc"),
        ):
            path = run / "data" / "raw" / name
            if not path.exists():
                continue
            for row in json.loads(path.read_text(encoding="utf-8")):
                obj = model.model_validate(row)
                if getattr(obj, date_field) >= earliest_utc:
                    target.setdefault((obj.ticker, obj.source, obj.url), obj)
    for post in current_posts:
        posts.setdefault((post.ticker, post.source, post.url), post)
    for article in current_news:
        news.setdefault((article.ticker, article.source, article.url), article)
    return list(posts.values()), list(news.values())
