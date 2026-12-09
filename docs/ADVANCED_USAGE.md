# Advanced usage

Complete the [README setup](../README.md) first. Commands below use the Windows virtual-environment interpreter. On macOS/Linux replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

## Select one exchange

```powershell
.\.venv\Scripts\python.exe main.py --mode demo --exchange HKEX --sentiment-backend lexicon
.\.venv\Scripts\python.exe main.py --mode demo --exchange KRX --sentiment-backend lexicon
```

Each run replaces the latest demo report; its separate `runs/` archive is preserved. Use `--exchange ALL` for the ten-asset assessment.

## Replay a locally captured collection

After a live run, copy its run directory from the terminal output. For example, replace `YOUR_RUN_ID` below with that directory name:

```powershell
.\.venv\Scripts\python.exe main.py --mode replay --replay-dir .\runs\YOUR_RUN_ID --sentiment-backend lexicon
```

Open `replay_reports/sentiment_report.html`. This makes no collection API calls and labels the result archived replay. It requires `run.json`, raw market CSVs, social/news JSON and the Apify manifest from a local captured run under `runs/`.

**Known limitation:** live training merges earlier accepted observations, while replay loads the selected collection. Features and predictions can therefore differ. Replay is not an exact reproducibility guarantee.

## Resume a captured live collection

```powershell
.\.venv\Scripts\python.exe main.py --mode live --resume-dir .\runs\YOUR_RUN_ID --social-days 10 --price-days 180 --sentiment-backend lexicon
```

This refreshes Yahoo prices, reuses captured social/news records and attempts Telegram collection for missing source coverage. It can use API credits. Expired news or other missing sources can still fail validation; run a fresh live collection when the capture is too old. It creates a new run without modifying the old archive.

## Optional transformer backend

The evaluator path uses the lexicon backend. To experiment with the optional model:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[transformer]"
.\.venv\Scripts\python.exe main.py --mode demo --sentiment-backend hybrid
```

The first transformer run downloads model weights and needs internet, disk space and additional memory. If loading fails, the analyzer logs a warning and falls back to the lexicon. Check the logs; choosing a transformer flag alone does not prove it ran.

## Command reference

```powershell
.\.venv\Scripts\python.exe main.py --help
```

Use `--verbose` for more logging. Always specify `--mode demo` for the offline path: the CLI's default mode is **live**. `--social-days` must be positive and `--price-days` must be at least 45; the recommended live price window is 180 days.
