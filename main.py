"""CLI entrypoint for the HengSeng & KRX Sentiment Price Prediction Pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from src.pipeline import run_pipeline
from src.reporting.visual_report import sort_exchange_forecasts


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="HengSeng (HKEX) & KRX Sentiment n+1 Price Prediction Pipeline"
    )
    parser.add_argument(
        "--mode",
        choices=["live", "demo", "replay"],
        default="live",
        help="'demo': offline synthetic data; 'live': paid providers + Yahoo; 'replay': local captured collection (requires --replay-dir). Default: live.",
    )
    parser.add_argument(
        "--exchange",
        choices=["ALL", "HKEX", "KRX"],
        default="ALL",
        help="Target exchange(s) to run.",
    )
    parser.add_argument("--social-days", type=int, default=10, help="Lookback days for social & news ingestion.")
    parser.add_argument("--price-days", type=int, default=90, help="Lookback days for OHLCV price history.")
    parser.add_argument(
        "--sentiment-backend",
        choices=["lexicon", "transformer", "hybrid"],
        default=None,
        help="Sentiment scoring backend override.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    parser.add_argument("--replay-dir", type=Path, help="Captured run directory for offline replay.")
    parser.add_argument("--resume-dir", type=Path, help="Reuse a captured live collection, refresh prices and repair missing Telegram coverage.")
    args = parser.parse_args()

    _configure_logging(args.verbose)
    console = Console()

    try:
        result = run_pipeline(
            mode=args.mode,
            exchange=args.exchange,
            lookback_social_days=args.social_days,
            lookback_price_days=args.price_days,
            sentiment_backend=args.sentiment_backend,
            replay_dir=args.replay_dir,
            resume_dir=args.resume_dir,
        )
    except Exception as exc:
        console.print(f"[bold red]Pipeline failed:[/bold red] {exc}")
        return 1

    suite = result["suite"]
    for exch in ("HKEX", "KRX"):
        exch_items = sort_exchange_forecasts(suite.forecasts, exch)
        if not exch_items:
            continue
        table = Table(title=f"{exch} Predictions (Sorted by Sentiment & Mentions)")
        table.add_column("Rank", justify="right")
        table.add_column("Ticker")
        table.add_column("Name")
        table.add_column("Current", justify="right")
        table.add_column("Mentions", justify="right")
        table.add_column("Sentiment", justify="right")
        table.add_column("Dir")
        table.add_column("Position")
        table.add_column("S1 / R1", justify="right")
        table.add_column("Pred n+1", justify="right")

        for idx, f in enumerate(exch_items, start=1):
            table.add_row(
                f"#{idx}",
                f.ticker,
                f.asset_name,
                f"{f.current_price:,.2f} {f.currency}",
                str(f.social_mentions_10d),
                f"{f.composite_sentiment_score:+.3f} ({f.sentiment_label})",
                f.direction,
                f.position,
                f"{f.support_1:,.2f} / {f.resistance_1:,.2f}",
                f"{f.predicted_close_n1:,.2f} ({f.predicted_return_n1_pct:+.2f}%)",
            )
        console.print(table)

    console.print("\n[bold green]Generated Reports:[/bold green]")
    for key, path in result["report_paths"].items():
        console.print(f"  - {key}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
