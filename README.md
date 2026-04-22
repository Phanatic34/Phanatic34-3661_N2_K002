# 3661 N2 K002 TF PCA SVM rbf (rolling) — Reproducible Package

This folder packages the **exact** rolling backtest setup shown in the screenshot:

- **Stock**: 3661 世芯 / Alchip  
- **Date range**: 2023-03-01 to 2025-03-01  
- **Dataset**: `articles_3661_N2_K002`  
- **Horizon**: N = 2 (2 trading days forward return)  
- **Threshold**: K = 0.02  
- **Features**: TF (count-based) + **PCA via TruncatedSVD**  
- **Model**: SVM rbf  
- **Rolling backtest**: train previous 3 calendar months → test next month (refit all transforms per fold)

Known reference result (from the original project outputs):

- **Accuracy ≈ 0.6245**
- **F1(up) ≈ 0.6861**
- **Trade days ≈ 229**
- **Binary labeled articles ≈ 3806**
- **Confusion matrix (if available)**: `[[94, 37], [49, 49]]`

## Data sources (MySQL)

- `bda2026.stock_text` (articles)
- `bda2026.stock_prices` (prices)

DB credentials are provided via a local `.env` file (not included). See `.env.example`.

## What’s included

- **Code**: `src/` (extraction, preprocessing, rolling backtest, estimator factory, utilities)
- **SQL**: `queries/extract_articles_3661_raw.sql` (also copied under `sql/`)
- **Scripts**: `scripts/` contains “selected setup only” entrypoints:
  - `scripts/label_selected.py` (N=2, K=0.02)
  - `scripts/run_rolling_selected.py` (TF + PCA + SVM rbf rolling)
  - `scripts/plot_monthly_from_csv.py` (plot from monthly CSV without DB)
- **Config**: `configs/stopwords.txt`
- **Reference outputs**: `output_reference/` (monthly CSV + verification report + original result CSVs)
- **Seeded intermediates**: `data/processed/` + `data/labeled/` include the `articles_3661_N2_K002_*` CSVs so the pipeline shape is clear.

## Pipeline steps (end-to-end)

1. Extract 3661 articles (MySQL)  
2. Preprocess articles (jieba tokenization, stopwords)  
3. Label forward returns using N=2, K=0.02 (MySQL prices)  
4. Build TF features (per rolling fold)  
5. Chi-square feature selection (per rolling fold)  
6. Apply PCA/TruncatedSVD (per rolling fold)  
7. Train SVM rbf (per rolling fold)  
8. Run rolling backtest and compute metrics  
9. Generate monthly accuracy graph (from monthly CSV)

## How “trade days” / “trade ratio” work

In rolling backtest evaluation, the pipeline produces a daily signal (up/down/no-signal) by aggregating article-level predictions per date and applying a margin rule.  
Only dates with a non-empty, confident signal are **evaluated**:

- **trade_days**: number of evaluated signal days
- **trade_ratio**: trade_days / total trading days in the test windows

## How to run

### 1) Setup environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env with MYSQL_HOST / MYSQL_PORT / MYSQL_USER / MYSQL_PASSWORD / MYSQL_DB
```

### 2) Run the pipeline

```bash
./run_pipeline.sh
```

## Expected outputs

If DB credentials are correct, you should see:

- `output/backtest/selected/backtest_report.json`
- `output/plots/monthly_accuracy_3661_N2_K002_TF_PCA_SVMrbf.png`

The monthly plot title is required to be:

> **Monthly Backtest Accuracy (3661 N2 K002 TF PCA SVM rbf rolling)**

## Reference outputs

See `output_reference/`:

- `output_reference/monthly_accuracy/monthly_accuracy_3661_N2_K002_TF_PCA_SVMrbf.csv`
- `output_reference/reports/verify_3661_N2_K002_TF_PCA_SVMrbf_report.md`
- `output_reference/backtest/all_results.csv` (contains the exact row and confusion matrix)

## Notes / manual steps

- DB access is required for extraction and price labeling. Plotting from an existing monthly CSV does **not** require DB.
- This package intentionally excludes **all K003 / non-PCA** artifacts.

