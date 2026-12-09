"""Append-only issued forecasts and subsequent observable outcomes."""
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import pandas as pd


def record_and_evaluate(root: Path, forecasts, market_data, run_id: str, mode: str):
    folder = root / "data" / "forecast_history"
    folder.mkdir(parents=True, exist_ok=True)
    issued = datetime.now(timezone.utc).isoformat()
    records = []
    for f in forecasts:
        records.append({**asdict(f), "issued_at_utc": issued, "run_id": run_id, "mode": mode})
    path = folder / f"{run_id}.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=2)
    outcomes = []
    for source in folder.glob("*.json"):
        for row in json.loads(source.read_text(encoding="utf-8")):
            if row["mode"] != "live" or row["ticker"] not in market_data:
                continue
            bars = market_data[row["ticker"]]
            next_bars = bars[pd.to_datetime(bars.close_utc, utc=True) > pd.Timestamp(row["forecast_as_of_utc"])]
            if row.get("target_close_utc"):
                next_bars = bars[pd.to_datetime(bars.close_utc, utc=True) == pd.Timestamp(row["target_close_utc"])]
            if next_bars.empty:
                missing = row.get("target_close_utc") and pd.Timestamp(row["target_close_utc"]) < pd.Timestamp(bars.close_utc.max())
                outcomes.append({"run_id": row["run_id"], "ticker": row["ticker"], "status": "target_bar_missing" if missing else "pending"})
                continue
            target = next_bars.iloc[0]
            # Never claim prospective accuracy when a forecast was issued after its outcome.
            status = "prospective" if pd.Timestamp(row["issued_at_utc"]) < pd.Timestamp(target.close_utc) else "retrospective_not_scored"
            outcomes.append({"run_id": row["run_id"], "ticker": row["ticker"], "status": status,
                "target_close_utc": str(target.close_utc), "actual_close": float(target.close),
                "predicted_close": row["predicted_close_n1"],
                "error_pct": (row["predicted_close_n1"] / float(target.close) - 1) * 100 if status == "prospective" else None})
    return outcomes
