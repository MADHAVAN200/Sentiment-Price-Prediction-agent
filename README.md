# HKEX & KRX Sentiment Price Prediction Pipeline

A Python-based multi-exchange sentiment pipeline that collects social sentiment (via **Apify**) and recent financial news (via **Exa.com**) for **five Hong Kong (HKEX) and five Korean (KRX) equities**, aligns all timestamps in **UTC** with daily OHLCV bars (`yfinance`), computes multi-method **support/resistance levels**, validates predictions via **walk-forward out-of-sample cross-validation**, and generates next-session (`n+1`) forecasts and a ranked visual report per exchange.

---

## 1. Tracked Assets, Sources & Apify Actor IDs

### Tracked Equities (5 per Exchange)
- **HKEX (`16:00 HKT` / `08:00 UTC` close):** `0700.HK` (Tencent Holdings / 騰訊控股), `9988.HK` (Alibaba Group / 阿里巴巴), `3690.HK` (Meituan / 美團), `1810.HK` (Xiaomi Corp / 小米集團), `0005.HK` (HSBC Holdings / 匯豐控股)
- **KRX (`15:30 KST` / `06:30 UTC` close):** `005930.KS` (Samsung Electronics / 삼성전자), `000660.KS` (SK Hynix / SK하이닉스), `035420.KS` (NAVER Corp / 네이버), `035720.KS` (Kakao Corp / 카카오), `005380.KS` (Hyundai Motor / 현대차)

### Data Sources & Apify Actor IDs (For Reproducibility)
| Exchange | Social Sources (min. 2 per exchange) | Apify Actor ID | News Source |
|---|---|---|---|
| **HKEX** | **AAStocks** (`aastocks` community votes) + **Telegram** (`StockIntelligenceNews`, `rthk_new_c`) *(optional LIHKG via `ENABLE_LIHKG=true`)* | `apify/cheerio-scraper` *(and `apify/playwright-scraper` if LIHKG enabled)* | **Exa.com** (`exa-py`) |
| **KRX** | **Naver Finance 종목토론실** (`naver_finance`) + **Telegram** (`companyreport`, `HanaResearch`, `KiwoomResearch`, `KyoboRSC`, `GamestockEasy`) | `apify/cheerio-scraper` | **Exa.com** (`exa-py`) |

Every Apify invocation records its `actor_id`, `run_id`, `dataset_id`, and `items_fetched` in `data/raw/apify_run_manifest.json`.

---

## 2. Quick Setup & Offline Verification (No API Keys Required)

Requires **Python 3.11**. Open a terminal in the repository root (the folder containing `main.py`).

### Option A — Fresh Virtual Environment (Recommended)

#### Windows PowerShell
```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe main.py --mode demo --exchange ALL --price-days 90 --sentiment-backend lexicon
Invoke-Item .\demo_reports\sentiment_report.html
```

#### macOS / Linux
```bash
python3.11 --version
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pytest -q
.venv/bin/python main.py --mode demo --exchange ALL --price-days 90 --sentiment-backend lexicon
```

### Option B — Direct Run (Dependencies Already Installed)
```powershell
python -m pytest -q
python main.py --mode demo --exchange ALL --price-days 90 --sentiment-backend lexicon
Invoke-Item .\demo_reports\sentiment_report.html
```

**Expected output:** `pytest` passes all `20` tests, and demo mode outputs `demo_reports/sentiment_report.html` with ranked exchange tables, support/resistance charts, and out-of-sample model comparisons.

---

## 3. Running Live Scraping & Reproducing with Provided Tokens

To keep API credentials safe from automated GitHub secret scanning / automatic token revocation, `.env` is excluded via `.gitignore` and the `APIFY_API_TOKEN` and `EXA_API_KEY` are supplied directly in the submission email.

### Method 1 — Configure `.env` (Recommended)
1. Copy `.env.example` to `.env` and paste the two tokens from the submission email:
   ```dotenv
   APIFY_API_TOKEN=<paste_apify_token_here>
   EXA_API_KEY=<paste_exa_key_here>
   ```
2. Run the live pipeline and verify outputs:
   ```powershell
   # Windows PowerShell (or use .\.venv\Scripts\python.exe if using .venv)
   python main.py --mode live --exchange ALL --social-days 10 --price-days 180 --sentiment-backend lexicon

   # Confirm data quality gate passed ("passed": true)
   Get-Content .\reports\data_quality.json | Select-String '"passed"'

   # Open the generated visual report in your browser
   Invoke-Item .\reports\sentiment_report.html
   ```
   ```bash
   # macOS / Linux
   .venv/bin/python main.py --mode live --exchange ALL --social-days 10 --price-days 180 --sentiment-backend lexicon
   ```

### Method 2 — Pass Tokens Inline in Terminal (No `.env` File Needed)
```powershell
# Windows PowerShell
$env:APIFY_API_TOKEN="<paste_apify_token_here>"
$env:EXA_API_KEY="<paste_exa_key_here>"
python main.py --mode live --exchange ALL --social-days 10 --price-days 180 --sentiment-backend lexicon
Invoke-Item .\reports\sentiment_report.html
```
```bash
# macOS / Linux
APIFY_API_TOKEN="<paste_apify_token_here>" EXA_API_KEY="<paste_exa_key_here>" \
  .venv/bin/python main.py --mode live --exchange ALL --social-days 10 --price-days 180 --sentiment-backend lexicon
```

*(Note: If running with your own brand-new Apify account, `apify/cheerio-scraper` requires a one-time **Approve permissions** click at the Console URL printed by Apify on first run.)*

---

## 4. Generated Outputs

| File / Folder | Description |
|---|---|
| `reports/sentiment_report.html` | Self-contained visual report with ranked HKEX & KRX tables, charts, OOS ablation, and Apify manifest |
| `reports/summary_report.md` | Markdown summary of ranked signals and model metrics |
| `reports/predictions.csv` / `predictions.json` | Current price, sentiment scores, S/R levels, position, `n+1` forecast, and cutoff timestamps |
| `reports/data_quality.json` | Source coverage audit (`"passed": true` confirms >= 2 social sources + dated news per ticker) |
| `reports/oos_predictions.csv` | Historical out-of-sample walk-forward predictions |
| `reports/forward_outcomes.json` | Forward outcome tracking across subsequent sessions |
| `data/raw/apify_run_manifest.json` | Apify Actor IDs, Run IDs, and Dataset IDs used |
| `demo_reports/` | Output directory when running `--mode demo` |

---

## 5. Methodology Summary

- **Strict UTC Alignment:** HKEX (`08:00 UTC`) and KRX (`06:30 UTC`) session closes ensure posts/news published after close `t` only inform bar `t+1`.
- **Multilingual Sentiment:** Financial lexicon + negation/intensifier engine covering English, Traditional Chinese/Cantonese, and Korean, weighted by observed engagement (`--sentiment-backend hybrid` enables optional XLM-RoBERTa scoring).
- **Support & Resistance:** Combines fractal swing highs/lows, classic floor pivots, and 60-day volume profile (`POC`, `VAL`, `VAH`).
- **Out-of-Sample Modeling:** Expanding-window walk-forward validation across `Ridge`, `RandomForest`, `XGBoost`, and `LightGBM` predicting next-day log returns; automatically falls back to technical-only forecasting when sentiment-bearing training history is below threshold (`< 20` dates).

For further technical details, see [Methodology](docs/METHODOLOGY.md) and [Advanced Usage](docs/ADVANCED_USAGE.md).
