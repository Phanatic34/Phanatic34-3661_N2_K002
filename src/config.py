"""Paths and hyperparameters for the new-method pipeline."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_LABELED = PROJECT_ROOT / "data" / "labeled"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
DATA_FEATURES = PROJECT_ROOT / "data" / "features"
OUTPUT_MODEL_BASE = PROJECT_ROOT / "output" / "model_results"
OUTPUT_BACKTEST_BASE = PROJECT_ROOT / "output" / "backtest"
OUTPUT_REPORTS_BASE = PROJECT_ROOT / "output" / "reports"
QUERIES = PROJECT_ROOT / "queries"

COMPANY_ID = 3661
COMPANY_NAME = "世芯-KY"

# Study window (post_time)
POST_TIME_START = "2023-03-01"
POST_TIME_END_EXCLUSIVE = "2025-03-01"

# Label grid (12 datasets)
N_VALUES = (1, 2, 3)
K_VALUES = (0.0, 0.01, 0.03, 0.05)

RANDOM_SEED = 42
TRAIN_TEST_SPLIT = 0.8

# Chi-square term selection (slide-style)
CHI2_TOP_PER_CLASS = 200

# PCA / TruncatedSVD (offline feature build)
PCA_VARIANCE_TARGET = 0.80
PCA_MAX_COMPONENTS = 200

# Rolling backtest (calendar months)
TRAIN_MONTHS = 3
MARGIN_DEFAULT = 0.25

# Model training
VOTING_ESTIMATOR_NAMES = ("SVM linear", "Logistic Regression", "Random Forest")


def k_tag(k: float) -> str:
    if k == 0:
        return "0"
    if k == 0.01:
        return "001"
    if k == 0.03:
        return "003"
    if k == 0.05:
        return "005"
    s = f"{k:.3f}".rstrip("0").rstrip(".")
    return s.replace(".", "")


def dataset_stem(company_id: int, n: int, k: float) -> str:
    return f"articles_{company_id}_N{n}_K{k_tag(k)}"


def output_model_dir(company_id: int) -> Path:
    # Keep historical 3661 paths stable; use per-company subfolders for new stocks.
    cid = int(company_id)
    if cid == 3661:
        return OUTPUT_MODEL_BASE
    return OUTPUT_MODEL_BASE / str(cid)


def output_backtest_dir(company_id: int) -> Path:
    cid = int(company_id)
    if cid == 3661:
        return OUTPUT_BACKTEST_BASE
    return OUTPUT_BACKTEST_BASE / str(cid)


def output_reports_dir(company_id: int) -> Path:
    cid = int(company_id)
    if cid == 3661:
        return OUTPUT_REPORTS_BASE
    return OUTPUT_REPORTS_BASE / str(cid)


def ensure_dirs() -> None:
    for p in (
        DATA_RAW,
        DATA_LABELED,
        DATA_PROCESSED,
        DATA_FEATURES,
        OUTPUT_MODEL_BASE,
        OUTPUT_BACKTEST_BASE,
        OUTPUT_REPORTS_BASE,
    ):
        p.mkdir(parents=True, exist_ok=True)
