"""Run rolling backtest for the selected setup only (K002 PCA version).

Selected setup:
- dataset_name: articles_3661_N2_K002
- N: 2
- K: 0.02 (already baked into dataset via labeling)
- feature_type: TF
- pca_used: True (TruncatedSVD)
- model: SVM rbf

Writes:
- output/backtest/selected/backtest_report.json
"""

from __future__ import annotations

import json
from pathlib import Path

from src.backtest_rolling import run_rolling_metrics


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "output" / "backtest" / "selected"
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_name = "articles_3661_N2_K002"
    metrics = run_rolling_metrics(
        3661,
        dataset_name,
        "TF",
        True,
        "SVM rbf",
        2,
        quiet=False,
    )
    if metrics is None:
        raise SystemExit("Rolling backtest returned None (check processed dataset exists).")

    payload = {
        "stock_id": 3661,
        "stock_name": "世芯 / Alchip",
        "dataset_name": dataset_name,
        "N": 2,
        "K": 0.02,
        "feature_type": "TF",
        "pca_used": True,
        "model_name": "SVM rbf",
        "overall_accuracy": metrics["overall_accuracy"],
        "trade_days": metrics["number_of_trade_days"],
        "trade_ratio": metrics["trade_ratio"],
        "confusion_matrix": metrics["confusion_matrix"],
    }
    (out_dir / "backtest_report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[run_rolling_selected] wrote {out_dir/'backtest_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

