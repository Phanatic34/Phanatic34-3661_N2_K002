#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTHONPATH="$(pwd)"

echo "=== 3661 N2 K002 TF PCA SVM rbf rolling ==="
echo "Working dir: $(pwd)"

if [[ ! -f .env ]]; then
  echo "NOTE: .env not found. Copy .env.example -> .env and fill MYSQL_* variables for DB steps."
fi

mkdir -p data/raw data/processed data/labeled output/backtest/selected output/plots

echo ""
echo "[1/6] Extract raw articles (requires DB credentials)"
python -m src.extract_raw_articles \
  --company-id 3661 \
  --start-date 2023-03-01 \
  --end-date 2025-03-01 \
  --sql queries/extract_articles_3661_raw.sql \
  --out data/raw/articles_3661_raw.csv

echo ""
echo "[2/6] Preprocess articles"
python -m src.preprocess_articles \
  --company-id 3661 \
  --infile data/raw/articles_3661_raw.csv \
  --outfile data/processed/articles_3661_N2_K002_processed.csv \
  --stopwords configs/stopwords.txt

echo ""
echo "[3/6] Label returns (N=2, K=0.02) (requires DB credentials for prices)"
python scripts/label_selected.py --company-id 3661 --n 2 --k 0.02

echo ""
echo "[4/6] Rolling backtest (TF + PCA/TruncatedSVD + SVM rbf)"
python scripts/run_rolling_selected.py

echo ""
echo "[5/6] Copy monthly CSV (if you already derived it) or derive it externally"
echo "This package expects a monthly CSV at: output/plots/monthly_accuracy_3661_N2_K002_TF_PCA_SVMrbf.csv"
echo "If you have the monthly CSV in output_reference/monthly_accuracy/, you can copy it into output/plots/."
if [[ -f output_reference/monthly_accuracy/monthly_accuracy_3661_N2_K002_TF_PCA_SVMrbf.csv ]]; then
  cp -f output_reference/monthly_accuracy/monthly_accuracy_3661_N2_K002_TF_PCA_SVMrbf.csv output/plots/monthly_accuracy_3661_N2_K002_TF_PCA_SVMrbf.csv
  echo "Copied monthly CSV into output/plots/."
fi

echo ""
echo "[6/6] Plot monthly accuracy from CSV"
python scripts/plot_monthly_from_csv.py \
  --csv output/plots/monthly_accuracy_3661_N2_K002_TF_PCA_SVMrbf.csv \
  --out output/plots/monthly_accuracy_3661_N2_K002_TF_PCA_SVMrbf.png \
  --title "Monthly Backtest Accuracy (3661 N2 K002 TF PCA SVM rbf rolling)"

echo ""
echo "Done."
echo "Key outputs:"
echo "- output/backtest/selected/backtest_report.json"
echo "- output/plots/monthly_accuracy_3661_N2_K002_TF_PCA_SVMrbf.png"

