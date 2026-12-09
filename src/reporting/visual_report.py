"""Generates ranked per-exchange visual HTML reports, Matplotlib PNG charts, CSV, JSON, and Markdown."""

from __future__ import annotations

import base64
import html
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config.settings import Settings
from src.ingestion.schemas import ApifyRunRecord
from src.modeling.predictor import AssetForecast, PredictionSuiteResult


def sort_exchange_forecasts(forecasts: List[AssetForecast], exchange: str) -> List[AssetForecast]:
    """Sort tickers per exchange by composite sentiment score, social mentions, and direction."""
    dir_rank = {"UP": 2, "NEUTRAL": 1, "DOWN": 0}
    subset = [f for f in forecasts if f.exchange == exchange]
    return sorted(
        subset,
        key=lambda f: (
            f.composite_sentiment_score,
            f.social_mentions_10d,
            dir_rank.get(f.direction, 1),
        ),
        reverse=True,
    )


def _encode_png_base64(path: Path) -> str:
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode("ascii")


def _plot_exchange_rankings(forecasts: List[AssetForecast], out_path: Path) -> None:
    """Create side-by-side sorted sentiment & mention volume chart per exchange."""
    plt.style.use("seaborn-v0_8-darkgrid")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=160)

    for ax, exch in zip(axes, ("HKEX", "KRX")):
        ranked = sort_exchange_forecasts(forecasts, exch)
        ranked_plot = list(reversed(ranked))  # highest rank at top
        labels = [f"{f.ticker}\n({f.asset_name.split()[0]})" for f in ranked_plot]
        scores = [f.composite_sentiment_score for f in ranked_plot]
        mentions = [f.social_mentions_10d for f in ranked_plot]
        colors = ["#16a34a" if f.direction == "UP" else ("#dc2626" if f.direction == "DOWN" else "#64748b") for f in ranked_plot]

        bars = ax.barh(labels, scores, color=colors, alpha=0.88, edgecolor="#1e293b", linewidth=0.7)
        ax.axvline(0.0, color="#334155", linewidth=1.1, linestyle="--")
        ax.set_xlim(-1.05, 1.05)
        ax.set_xlabel("Composite Sentiment Score [-1, +1]", fontsize=10, fontweight="bold")
        ax.set_title(f"{exch} — Sorted by Sentiment, Mentions & Direction", fontsize=12, fontweight="bold")

        for bar, f_item, m_cnt in zip(bars, ranked_plot, mentions):
            x_pos = bar.get_width()
            ha = "left" if x_pos >= 0 else "right"
            offset = 0.03 if x_pos >= 0 else -0.03
            ax.text(
                x_pos + offset,
                bar.get_y() + bar.get_height() / 2,
                f"{f_item.direction} ({f_item.predicted_return_n1_pct:+.2f}%) | {m_cnt} posts",
                va="center",
                ha=ha,
                fontsize=8.5,
                fontweight="bold",
                color="#0f172a",
            )

    fig.suptitle("Multi-Exchange Social & Exa News Sentiment Ranking (Last 10 Days)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_support_resistance_map(forecasts: List[AssetForecast], out_path: Path) -> None:
    """Normalized bullet chart showing S2, S1, Current Price, Predicted n+1, R1, R2 per ticker."""
    plt.style.use("seaborn-v0_8-darkgrid")
    fig, ax = plt.subplots(figsize=(14, 7), dpi=160)

    ordered = sort_exchange_forecasts(forecasts, "HKEX") + sort_exchange_forecasts(forecasts, "KRX")
    ordered_rev = list(reversed(ordered))
    y_pos = np.arange(len(ordered_rev))

    for idx, f_item in enumerate(ordered_rev):
        c = f_item.current_price
        s2_pct = ((f_item.support_2 - c) / c) * 100.0
        s1_pct = ((f_item.support_1 - c) / c) * 100.0
        r1_pct = ((f_item.resistance_1 - c) / c) * 100.0
        r2_pct = ((f_item.resistance_2 - c) / c) * 100.0
        pred_pct = f_item.predicted_return_n1_pct

        ax.plot([s2_pct, r2_pct], [idx, idx], color="#cbd5e1", linewidth=4, zorder=1)
        ax.plot([s1_pct, r1_pct], [idx, idx], color="#94a3b8", linewidth=7, alpha=0.6, zorder=2)
        ax.scatter(s2_pct, idx, color="#0284c7", marker="|", s=140, linewidths=2.5, zorder=3, label="S2" if idx == 0 else "")
        ax.scatter(s1_pct, idx, color="#2563eb", marker="v", s=70, zorder=3, label="S1 (Nearest Support)" if idx == 0 else "")
        ax.scatter(r1_pct, idx, color="#ea580c", marker="^", s=70, zorder=3, label="R1 (Nearest Resistance)" if idx == 0 else "")
        ax.scatter(r2_pct, idx, color="#b91c1c", marker="|", s=140, linewidths=2.5, zorder=3, label="R2" if idx == 0 else "")
        ax.scatter(0.0, idx, color="#0f172a", marker="o", s=65, zorder=4, label="Current Close (n)" if idx == 0 else "")
        pred_color = "#16a34a" if pred_pct >= 0 else "#dc2626"
        ax.scatter(pred_pct, idx, color=pred_color, marker="D", s=85, edgecolor="#ffffff", linewidth=0.9, zorder=5, label="Predicted (n+1)" if idx == 0 else "")

    ax.axvline(0.0, color="#0f172a", linestyle=":", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"[{f.exchange}] {f.ticker} ({f.asset_name.split()[0]})" for f in ordered_rev], fontsize=9.5, fontweight="bold")
    ax.set_xlabel("% Distance from Current Close Price", fontsize=10.5, fontweight="bold")
    ax.set_title("Support/Resistance Zones vs Predicted n+1 Price Target (% Relative to Current Price)", fontsize=13, fontweight="bold", pad=38)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=6, frameon=True, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_oos_validation(suite: PredictionSuiteResult, out_path: Path) -> None:
    """Plot walk-forward OOS holdout verification and model ablation comparison."""
    plt.style.use("seaborn-v0_8-darkgrid")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), dpi=160)

    # Left: Holdout actual vs predicted returns per ticker
    ax1 = axes[0]
    tickers = [f.ticker for f in suite.forecasts]
    # Compute from oos_predictions_df directly for exactness
    oos_df = suite.oos_predictions_df
    latest_rows = oos_df.sort_values("trade_date").groupby("ticker").tail(1).set_index("ticker")
    act_vals = [float(latest_rows.loc[t, "actual_return_pct"]) if t in latest_rows.index else 0.0 for t in tickers]
    pred_vals = [float(latest_rows.loc[t, "pred_return_pct"]) if t in latest_rows.index else 0.0 for t in tickers]

    x = np.arange(len(tickers))
    width = 0.36
    ax1.bar(x - width / 2, act_vals, width, label="Actual Return (%)", color="#334155", alpha=0.88)
    ax1.bar(x + width / 2, pred_vals, width, label="OOS Predicted Return (%)", color="#0ea5e9", alpha=0.88)
    ax1.axhline(0.0, color="#64748b", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([t.replace(".HK", "\n.HK").replace(".KS", "\n.KS") for t in tickers], fontsize=8.5)
    ax1.set_ylabel("Daily Return (%)", fontweight="bold")
    ax1.set_title("Latest Holdout Bar Check: Actual vs OOS Predicted Return", fontsize=11.5, fontweight="bold")
    ax1.legend()

    # Right: Model ablation (Directional Accuracy & RMSE)
    ax2 = axes[1]
    names = [m.model_name.replace(" Ensemble", "\nEnsemble").replace(" Baseline", "\nBaseline") for m in suite.oos_metrics]
    dir_accs = [m.directional_accuracy_pct for m in suite.oos_metrics]
    rmses = [m.rmse_pct for m in suite.oos_metrics]
    x2 = np.arange(len(names))
    bars2 = ax2.bar(x2, dir_accs, width=0.5, color=["#64748b", "#94a3b8", "#3b82f6", "#16a34a"], alpha=0.9)
    ax2.axhline(50.0, color="#ef4444", linestyle="--", linewidth=1.0, label="50% Coin Flip")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(names, fontsize=7)
    ax2.set_ylim(0, max(75, max(dir_accs) + 12))
    ax2.set_ylabel("OOS Directional Accuracy (%)", fontweight="bold")
    ax2.set_title("Walk-Forward Out-of-Sample Validation Ablation", fontsize=11.5, fontweight="bold")
    for b, acc, rmse in zip(bars2, dir_accs, rmses):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{acc:.1f}%\n(RMSE {rmse:.2f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.legend(loc="upper left")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_feature_importances(importances: Dict[str, float], out_path: Path) -> None:
    plt.style.use("seaborn-v0_8-darkgrid")
    top_items = list(importances.items())[:12]
    top_rev = list(reversed(top_items))
    names = [k for k, _ in top_rev]
    vals = [v * 100.0 for _, v in top_rev]

    fig, ax = plt.subplots(figsize=(10, 5), dpi=160)
    colors = ["#8b5cf6" if ("sentiment" in n or "social" in n or "news" in n or "mention" in n or "source" in n) else "#0284c7" for n in names]
    ax.barh(names, vals, color=colors, alpha=0.9)
    ax.set_xlabel("Relative Ensemble Importance (%)", fontweight="bold")
    ax.set_title("Top Predictive Features (Purple = Sentiment/News, Blue = Technical/Market)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _build_exchange_html_table(forecasts: List[AssetForecast], exchange: str) -> str:
    ranked = sort_exchange_forecasts(forecasts, exchange)
    rows_html = []
    for rank, f in enumerate(ranked, start=1):
        dir_badge = (
            '<span class="badge badge-up">UP ▲</span>'
            if f.direction == "UP"
            else ('<span class="badge badge-down">DOWN ▼</span>' if f.direction == "DOWN" else '<span class="badge badge-flat">NEUTRAL •</span>')
        )
        pos_cls = "pos-long" if "LONG" in f.position else ("pos-short" if "SHORT" in f.position else "pos-flat")
        sent_cls = "text-pos" if f.composite_sentiment_score > 0.05 else ("text-neg" if f.composite_sentiment_score < -0.05 else "")
        ret_cls = "text-pos" if f.predicted_return_n1_pct > 0 else ("text-neg" if f.predicted_return_n1_pct < 0 else "")

        rows_html.append(
            f"""
            <tr>
                <td><strong>#{rank}</strong></td>
                <td><strong>{html.escape(f.ticker)}</strong><br><small>{html.escape(f.local_name)}</small></td>
                <td>{html.escape(f.asset_name)}</td>
                <td>{f.current_price:,.2f} <small>{f.currency}</small></td>
                <td><strong>{f.social_mentions_10d}</strong><br><small>{f.source_1_name}: {f.source_1_mentions} | {f.source_2_name}: {f.source_2_mentions} | {f.source_3_name}: {f.source_3_mentions}</small></td>
                <td>{f.news_count_10d}</td>
                <td class="{sent_cls}"><strong>{f.composite_sentiment_score:+.3f}</strong><br><small>{f.sentiment_label} (Soc {f.social_sentiment_score:+.2f} / News {f.news_sentiment_score:+.2f})</small></td>
                <td>{dir_badge}</td>
                <td><span class="{pos_cls}">{html.escape(f.position)}</span><br><small>{f.position_size_pct:.1f}% alloc</small></td>
                <td>S1: <strong>{f.support_1:,.2f}</strong> ({f.dist_to_support_pct:+.1f}%)<br><small>S2: {f.support_2:,.2f} | POC: {f.volume_poc:,.2f}</small></td>
                <td>R1: <strong>{f.resistance_1:,.2f}</strong> (+{f.dist_to_resistance_pct:.1f}%)<br><small>R2: {f.resistance_2:,.2f} | R/R: {f.risk_reward_ratio:.2f}</small></td>
                <td class="{ret_cls}"><strong>{f.predicted_close_n1:,.2f}</strong> ({f.predicted_return_n1_pct:+.2f}%)<br><small>ATR scenario: {f.confidence_low_n1:,.2f}–{f.confidence_high_n1:,.2f}<br>{html.escape(f.forecast_model)}<br>As of: {html.escape(f.forecast_as_of_utc)}<br>Target: {html.escape(f.target_close_utc)}</small></td>
            </tr>
            """
        )

    return f"""
    <section class="card">
        <h2>{exchange} — Ranked by Sentiment Score, Social Mentions & Direction</h2>
        <div class="table-wrap">
            <table>
                <thead>
                    <tr>
                        <th>Rank</th>
                        <th>Ticker</th>
                        <th>Asset Name</th>
                        <th>Current Price</th>
                        <th>Social Mentions (10d)</th>
                        <th>Exa News</th>
                        <th>Sentiment Score</th>
                        <th>Direction</th>
                        <th>Position</th>
                        <th>Support Levels</th>
                        <th>Resistance Levels</th>
                        <th>Predicted n+1 Price</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(rows_html)}
                </tbody>
            </table>
        </div>
    </section>
    """


def generate_all_reports(
    suite: PredictionSuiteResult,
    run_records: List[ApifyRunRecord],
    settings: Settings,
    is_demo_mode: bool,
    run_mode: str | None = None,
) -> Dict[str, Path]:
    """Generate PNG charts, interactive HTML report, Markdown summary, CSV, and JSON."""
    fig_dir = settings.figures_dir
    run_mode = run_mode or ("demo" if is_demo_mode else "live")
    chart_rank = fig_dir / "exchange_sentiment_ranking.png"
    chart_sr = fig_dir / "support_resistance_map.png"
    chart_oos = fig_dir / "oos_validation_check.png"
    chart_imp = fig_dir / "feature_importance.png"

    _plot_exchange_rankings(suite.forecasts, chart_rank)
    _plot_support_resistance_map(suite.forecasts, chart_sr)
    _plot_oos_validation(suite, chart_oos)
    _plot_feature_importances(suite.feature_importances, chart_imp)

    # Export CSV & JSON
    df_out = pd.DataFrame([asdict(f) for f in suite.forecasts])
    csv_path = settings.reports_dir / "predictions.csv"
    df_out.to_csv(csv_path, index=False, encoding="utf-8-sig")

    json_path = settings.reports_dir / "predictions.json"
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": run_mode,
        "apify_actors": [r.model_dump(mode="json") for r in run_records],
        "oos_metrics": [asdict(m) for m in suite.oos_metrics],
        "forecasts": [asdict(f) for f in suite.forecasts],
        "top_feature_importances": dict(list(suite.feature_importances.items())[:15]),
        "validation_notes": suite.validation_notes,
        "fold_audit": suite.fold_audit,
        "exchange_metrics": suite.exchange_metrics,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build HTML Visual Report
    full_oos = suite.oos_metrics[-1]
    total_mentions = sum(f.social_mentions_10d for f in suite.forecasts)
    total_news = sum(f.news_count_10d for f in suite.forecasts)
    holdout_hits = sum(1 for f in suite.forecasts if f.holdout_direction_correct)

    mode_banner = (
        '<div class="banner-demo"><strong>SYNTHETIC DEMO:</strong> All prices, posts and news are deterministic fixtures. No network or credentials required. Metrics are software checks, not real-world performance.</div>'
        if is_demo_mode
        else '<div class="banner-live"><strong>LIVE PIPELINE MODE:</strong> Real Apify social scrapes + Exa.com news + Yahoo Finance OHLCV market bars.</div>'
    )

    important_notes = [n for n in suite.validation_notes if n.startswith(("INSUFFICIENT", "STALE", "SYNTHETIC", "ARCHIVED")) or "does not beat" in n]
    fold_rows = ''.join(f'<tr><td>{r["fold"]}</td><td>{r["train_sentiment_rows"]}</td><td>{r["train_sentiment_dates"]}</td><td>{html.escape(str(r["train_cutoff_utc"]))}</td><td>{html.escape(str(r["train_max_label_utc"]))}</td></tr>' for r in suite.fold_audit)
    validation_html = '<section class="card"><h2>Research status</h2><ul>' + ''.join('<li>' + html.escape(n) + '</li>' for n in important_notes) + '</ul><details><summary>Methodology, limitations and fold audit</summary><ul>' + ''.join('<li>' + html.escape(n) + '</li>' for n in suite.validation_notes if n not in important_notes) + '</ul><div class="table-wrap"><table><thead><tr><th>Fold</th><th>Sentiment training rows</th><th>Sentiment training dates</th><th>Evaluation cutoff (UTC)</th><th>Latest training label (UTC)</th></tr></thead><tbody>' + fold_rows + '</tbody></table></div></details></section>'
    quality_path = settings.reports_dir / "data_quality.json"
    quality_html = ""
    if quality_path.exists():
        quality = json.loads(quality_path.read_text(encoding="utf-8"))
        quality_rows = ''.join('<tr><td>' + html.escape(ticker) + '</td><td>' + html.escape(', '.join(f'{s}: {count}' for s, count in values['sources'].items())) + '</td><td>' + str(values['news_count']) + '</td><td>' + str(values['observed_days']) + '</td></tr>' for ticker, values in quality['coverage'].items())
        quality_html = '<section class="card"><h2>Accepted source coverage</h2><p>Two usable source types per ticker required. AAStocks observations are community votes; Naver and Telegram observations are posts. Counts are a bounded sample.</p><div class="table-wrap"><table><thead><tr><th>Ticker</th><th>Accepted observations by source</th><th>Dated news</th><th>Observed social days</th></tr></thead><tbody>' + quality_rows + '</tbody></table></div></section>'
    if run_mode == "replay":
        mode_banner = '<div class="banner-demo"><strong>ARCHIVED REPLAY:</strong> Recomputed from captured live observations. Not a fresh live forecast.</div>'
    suite.oos_predictions_df.to_csv(settings.reports_dir / "oos_predictions.csv", index=False)

    oos_rows = "".join(
        f"<tr><td><strong>{html.escape(m.model_name)}</strong></td><td>{m.n_oos_samples}</td><td>{m.rmse_pct:.3f}%</td><td>{m.mae_pct:.3f}%</td><td><strong>{m.directional_accuracy_pct:.1f}%</strong></td><td>{m.rank_ic:+.3f}</td><td>{m.strategy_sharpe_ann:+.2f}</td></tr>"
        for m in suite.oos_metrics
    )

    holdout_rows = "".join(
        f"<tr><td><strong>{html.escape(f.ticker)}</strong></td><td>{f.holdout_date}</td><td>{f.holdout_actual_close:,.2f}</td><td>{f.holdout_predicted_close:,.2f}</td><td>{f.holdout_error_pct:+.2f}%</td><td>{'✅ Correct' if f.holdout_direction_correct else '❌ Miss'}</td></tr>"
        for f in suite.forecasts
    )

    actor_rows = "".join(
        f"<tr><td>{html.escape(r.exchange)}</td><td>{html.escape(r.source)}</td><td><code>{html.escape(r.actor_id)}</code></td><td><code>{html.escape(r.run_id)}</code></td><td>{html.escape(r.status)}</td><td>{r.items_fetched}</td></tr>"
        for r in run_records
    )

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>HengSeng & KRX Sentiment Price Prediction Report</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 24px; }}
  .container {{ max-width: 1440px; width: 100%; min-width: 0; margin: 0 auto; }}
  h1 {{ font-size: 28px; margin-bottom: 6px; }}
  h2 {{ font-size: 19px; margin-top: 0; color: #1e293b; border-bottom: 2px solid #e2e8f0; padding-bottom: 8px; }}
  .subtitle {{ color: #475569; margin-bottom: 18px; }}
  .banner-demo {{ background: #fef3c7; border-left: 5px solid #d97706; padding: 12px 16px; border-radius: 6px; margin-bottom: 20px; }}
  .banner-live {{ background: #dcfce7; border-left: 5px solid #16a34a; padding: 12px 16px; border-radius: 6px; margin-bottom: 20px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 200px), 1fr)); gap: 14px; margin-bottom: 22px; }}
  .kpi {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
  .kpi-label {{ font-size: 12px; text-transform: uppercase; color: #64748b; font-weight: 700; }}
  .kpi-value {{ font-size: 24px; font-weight: 800; margin-top: 6px; color: #0f172a; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 20px; margin-bottom: 22px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 10px 8px; border-bottom: 1px solid #e2e8f0; text-align: left; vertical-align: middle; }}
  th {{ background: #f1f5f9; font-weight: 700; color: #334155; }}
  tr:hover {{ background: #f8fafc; }}
  .badge {{ padding: 3px 8px; border-radius: 999px; font-weight: 700; font-size: 11px; display: inline-block; }}
  .badge-up {{ background: #dcfce7; color: #166534; }}
  .badge-down {{ background: #fee2e2; color: #991b1b; }}
  .badge-flat {{ background: #e2e8f0; color: #334155; }}
  .pos-long {{ color: #15803d; font-weight: 700; }}
  .pos-short {{ color: #b91c1c; font-weight: 700; }}
  .pos-flat {{ color: #475569; font-weight: 600; }}
  .text-pos {{ color: #15803d; }}
  .text-neg {{ color: #b91c1c; }}
  .chart-img {{ width: 100%; height: auto; border-radius: 8px; border: 1px solid #e2e8f0; margin-top: 8px; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 520px), 1fr)); gap: 18px; }}
  pre {{ overflow-x: auto; white-space: pre-wrap; }}
  .card {{ min-width: 0; }}
  @media (max-width: 600px) {{ body {{ padding: 12px; }} .card {{ padding: 12px; }} h1 {{ font-size: 24px; }} }}
</style>
</head>
<body>
<div class="container">
  <h1>HengSeng & KRX Social Sentiment Price Prediction Report</h1>
  <div class="subtitle">Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} | 2+ Distinct Apify Sources per Exchange + Exa.com News + Walk-Forward Out-of-Sample Ensemble</div>
  {mode_banner}
  {validation_html}

  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-label">Assets Covered</div><div class="kpi-value">{len(suite.forecasts)}</div></div>
    <div class="kpi"><div class="kpi-label">Social Observations</div><div class="kpi-value">{total_mentions:,}</div></div>
    <div class="kpi"><div class="kpi-label">Exa.com News Articles</div><div class="kpi-value">{total_news:,}</div></div>
    <div class="kpi"><div class="kpi-label">OOS Directional Accuracy</div><div class="kpi-value">{full_oos.directional_accuracy_pct:.1f}%</div></div>
    <div class="kpi"><div class="kpi-label">OOS RMSE (Daily Return)</div><div class="kpi-value">{full_oos.rmse_pct:.2f}%</div></div>
    <div class="kpi"><div class="kpi-label">Latest Holdout Dir Hits</div><div class="kpi-value">{holdout_hits} / {len(suite.forecasts)}</div></div>
  </div>

  {_build_exchange_html_table(suite.forecasts, "HKEX")}
  {_build_exchange_html_table(suite.forecasts, "KRX")}
  {quality_html}

  <section class="card">
    <h2>Visual Sentiment & Mentions Ranking per Exchange</h2>
    <img class="chart-img" src="data:image/png;base64,{_encode_png_base64(chart_rank)}" alt="Exchange Sentiment Ranking">
  </section>

  <section class="card">
    <h2>Support / Resistance Zones vs Predicted n+1 Targets</h2>
    <img class="chart-img" src="data:image/png;base64,{_encode_png_base64(chart_sr)}" alt="Support and Resistance Map">
  </section>

  <section class="card">
    <h2>Out-of-Sample Walk-Forward Validation & Feature Importances</h2>
    <img class="chart-img" src="data:image/png;base64,{_encode_png_base64(chart_oos)}" alt="OOS Validation Check">
    <img class="chart-img" src="data:image/png;base64,{_encode_png_base64(chart_imp)}" alt="Feature Importances">
  </section>

  <div class="grid-2">
    <section class="card">
      <h2>Walk-Forward Out-of-Sample Ablation</h2>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Model</th><th>OOS N</th><th>RMSE</th><th>MAE</th><th>Dir Acc</th><th>Rank IC</th><th>Sharpe</th></tr></thead>
          <tbody>{oos_rows}</tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <h2>Latest Holdout Bar Verification (Actual vs OOS Predicted)</h2>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Ticker</th><th>Date</th><th>Actual Close</th><th>Predicted Close</th><th>Error</th><th>Direction</th></tr></thead>
          <tbody>{holdout_rows}</tbody>
        </table>
      </div>
    </section>
  </div>

  <section class="card">
    <h2>Reproducibility Audit — Apify Actor IDs & Exa.com News</h2>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Exchange</th><th>Source</th><th>Apify Actor ID</th><th>Run ID</th><th>Status</th><th>Items</th></tr></thead>
        <tbody>{actor_rows}</tbody>
      </table>
    </div>
  </section>
</div>
</body>
</html>
"""
    html_path = settings.reports_dir / "sentiment_report.html"
    html_path.write_text(html_content, encoding="utf-8")

    # Markdown Summary Report
    md_lines = [
        "# HengSeng & KRX Sentiment Price Prediction Report",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- **Pipeline Mode:** {run_mode.upper()} {'(all data synthetic)' if is_demo_mode else '(see validation notes)'}",
        f"- **OOS Directional Accuracy:** {full_oos.directional_accuracy_pct:.2f}% | **OOS RMSE:** {full_oos.rmse_pct:.3f}% | **Rank IC:** {full_oos.rank_ic:+.3f}",
        "",
        "## Apify Actor IDs Used",
        "| Exchange | Source | Actor ID | Run ID | Status | Items |",
        "|---|---|---|---|---|---|",
    ]
    for r in run_records:
        md_lines.append(f"| {r.exchange} | {r.source} | `{r.actor_id}` | `{r.run_id}` | {r.status} | {r.items_fetched} |")

    for exch in ("HKEX", "KRX"):
        md_lines.extend([
            "",
            f"## {exch} Ranked Signals (Sorted by Sentiment, Mentions & Direction)",
            "| Rank | Ticker | Name | Current | Mentions (10d) | News | Sentiment | Dir | Position | S1 / R1 | Predicted n+1 |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ])
        for idx, f in enumerate(sort_exchange_forecasts(suite.forecasts, exch), start=1):
            md_lines.append(
                f"| {idx} | {f.ticker} | {f.asset_name} | {f.current_price:,.2f} {f.currency} | {f.social_mentions_10d} | "
                f"{f.news_count_10d} | {f.composite_sentiment_score:+.3f} ({f.sentiment_label}) | {f.direction} | "
                f"{f.position} | {f.support_1:,.2f} / {f.resistance_1:,.2f} | {f.predicted_close_n1:,.2f} ({f.predicted_return_n1_pct:+.2f}%) |"
            )

    md_lines.extend(["", "## Validation limits", *[f"- {note}" for note in suite.validation_notes]])
    md_path = settings.reports_dir / "summary_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return {
        "html": html_path,
        "markdown": md_path,
        "csv": csv_path,
        "json": json_path,
        "chart_ranking": chart_rank,
        "chart_sr": chart_sr,
        "chart_oos": chart_oos,
        "chart_importance": chart_imp,
    }
