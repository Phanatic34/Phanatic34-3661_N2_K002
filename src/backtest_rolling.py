"""Rolling month backtest using best model row from model_comparison (no global feature leakage)."""

from __future__ import annotations

import src.thread_limits  # noqa: F401

import argparse
import json
import sys
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CHI2_TOP_PER_CLASS,
    COMPANY_ID,
    COMPANY_NAME,
    DATA_PROCESSED,
    MARGIN_DEFAULT,
    RANDOM_SEED,
    TRAIN_MONTHS,
    ensure_dirs,
    output_backtest_dir,
    output_model_dir,
)
from src.db import get_engine
from src.estimators import _xgb_available, build_estimator
from src.utils import (
    chi2_select_term_indices,
    forward_trading_return,
    load_prices,
    make_count_vectorizer,
    truncated_svd_fit_transform_train,
)


def rolling_supported(model_name: str, pca_used: bool) -> bool:
    if model_name == "Naive Bayes" and pca_used:
        return False
    if model_name == "XGBoost":
        return _xgb_available() is not None
    return True


def pick_used_config(company_id: int) -> tuple[dict, dict | None]:
    """Return (used_config, selected_original_if_fallback_else_None)."""
    model_dir = output_model_dir(company_id)
    sel_path = model_dir / "selected_backtest_model.json"
    comp_path = model_dir / "model_comparison.csv"
    if not sel_path.is_file():
        raise FileNotFoundError(f"Missing {sel_path}. Run train_models first.")
    selected = json.loads(sel_path.read_text(encoding="utf-8"))

    name0 = str(selected["model_name"])
    pca0 = bool(selected["pca_used"])
    if rolling_supported(name0, pca0):
        return selected, None

    if not comp_path.is_file():
        raise FileNotFoundError(f"Missing {comp_path}.")

    print(
        f"[backtest_rolling] Selected model {name0!r} (pca={pca0}) is not usable in rolling "
        f"mode; scanning model_comparison.csv for next-best among K=0 rows only …",
        file=sys.stderr,
    )

    df = pd.read_csv(comp_path)
    df = df.loc[df["K"].astype(float).eq(0.0)]
    df = df.sort_values(
        by=["f1", "accuracy", "auc"],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)

    chosen: dict | None = None
    for _, row in df.iterrows():
        name = str(row["model_name"])
        pca = bool(row["pca_used"])
        if not rolling_supported(name, pca):
            continue
        chosen = row.to_dict()
        break

    if chosen is None:
        raise RuntimeError("No rolling-supported model found in model_comparison.csv")

    print(
        f"[backtest_rolling] Using next-best rolling setup: {chosen['model_name']} on "
        f"{chosen['dataset_name']} ({chosen['feature_type']}, pca={chosen['pca_used']})",
        file=sys.stderr,
    )
    return chosen, selected


def fold_train_predict(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    feature_type: str,
    pca_used: bool,
    model_name: str,
) -> np.ndarray:
    """Return y_pred_int8 aligned to test_df rows (1=up, 0=down)."""
    tr = train_df.loc[train_df["label"].isin(["up", "down"])].copy()
    te = test_df.copy()
    if tr.empty or tr["label"].nunique() < 2:
        raise ValueError("Training fold needs both up and down.")

    binary = feature_type == "DF"
    vec = make_count_vectorizer(binary=binary)
    tr_docs = tr["tokens"].fillna("").astype(str).tolist()
    te_docs = te["tokens"].fillna("").astype(str).tolist()
    vec.fit(tr_docs)
    X_tr = vec.transform(tr_docs).tocsr()
    X_te = vec.transform(te_docs).tocsr()
    y_tr = (tr["label"].astype(str).str.lower() == "up").astype(np.int8).to_numpy()

    idx = chi2_select_term_indices(X_tr, y_tr, top_per_class=CHI2_TOP_PER_CLASS)
    if idx.size == 0:
        raise ValueError("No chi-square terms selected on training fold.")
    X_tr_s = X_tr[:, idx]
    X_te_s = X_te[:, idx]

    if pca_used:
        X_tr_f, X_te_f, _, _ = truncated_svd_fit_transform_train(
            X_tr_s, X_te_s, random_state=RANDOM_SEED
        )
    else:
        X_tr_f = X_tr_s
        X_te_f = X_te_s

    clf = build_estimator(model_name, pca_used=pca_used, random_state=RANDOM_SEED)
    clf.fit(X_tr_f, y_tr)
    pred = clf.predict(X_te_f).astype(np.int8)
    return pred


def run_rolling_metrics(
    company_id: int,
    dataset_name: str,
    feature_type: str,
    pca_used: bool,
    model_name: str,
    n_horizon: int,
    *,
    quiet: bool = True,
) -> dict[str, Any] | None:
    """
    Run full rolling evaluation without writing default backtest CSVs.
    Returns overall_accuracy, number_of_trade_days, trade_ratio, confusion_matrix; or None if skipped.
    """
    if not rolling_supported(model_name, pca_used):
        return None
    try:
        build_estimator(model_name, pca_used=pca_used, random_state=RANDOM_SEED)
    except (ImportError, ValueError):
        return None

    proc_path = DATA_PROCESSED / f"{dataset_name}_processed.csv"
    if not proc_path.is_file():
        if not quiet:
            print(f"[run_rolling_metrics] Missing {proc_path}", file=sys.stderr)
        return None

    df = pd.read_csv(proc_path)
    df["article_date"] = pd.to_datetime(df["article_date"]).dt.normalize()
    df["ym"] = df["article_date"].dt.to_period("M")

    engine = get_engine()
    prices = load_prices(engine, company_id)

    months = sorted(df["ym"].dropna().unique())
    if len(months) <= TRAIN_MONTHS:
        if not quiet:
            print(f"[run_rolling_metrics] Not enough months for {dataset_name}", file=sys.stderr)
        return None

    y_true_all: list[int] = []
    y_pred_all: list[int] = []
    all_daily: list[pd.DataFrame] = []

    for i in range(TRAIN_MONTHS, len(months)):
        test_month = months[i]
        train_months = months[i - TRAIN_MONTHS : i]
        train_df = df.loc[df["ym"].isin(train_months)]
        test_df = df.loc[df["ym"] == test_month]
        if test_df.empty:
            continue
        try:
            pred = fold_train_predict(
                train_df,
                test_df,
                feature_type=feature_type,
                pca_used=pca_used,
                model_name=model_name,
            )
        except Exception as e:
            if not quiet:
                print(f"[run_rolling_metrics] Fold {test_month} skipped: {e}", file=sys.stderr)
            continue

        te = test_df.reset_index(drop=True)
        dfd = pd.DataFrame(
            {
                "article_date": te["article_date"],
                "pred": pred.astype(int),
            }
        )
        daily = _daily_signals(dfd, margin=MARGIN_DEFAULT)
        daily["test_month"] = str(test_month)
        all_daily.append(daily)

        for _, dr in daily.iterrows():
            sig = dr["signal"]
            if sig == "no_signal":
                continue
            d = pd.Timestamp(dr["article_date"]).normalize()
            fr = forward_trading_return(prices, d, n_horizon)
            if fr is None or fr == 0:
                continue
            act = 1 if fr > 0 else 0
            pr = 1 if sig == "up" else 0
            y_true_all.append(act)
            y_pred_all.append(pr)

    if not y_true_all:
        return {
            "overall_accuracy": float("nan"),
            "number_of_trade_days": 0,
            "trade_ratio": 0.0,
            "confusion_matrix": [[0, 0], [0, 0]],
        }

    from sklearn.metrics import confusion_matrix as sk_cm

    overall_acc = float(np.mean(np.array(y_true_all) == np.array(y_pred_all)))
    cm = sk_cm(y_true_all, y_pred_all, labels=[1, 0])
    cm_list = cm.tolist()

    daily_all = pd.concat(all_daily, ignore_index=True) if all_daily else pd.DataFrame()
    signal_days = daily_all.loc[daily_all["signal"] != "no_signal"]
    n_signal = len(signal_days)
    n_calendar = daily_all["article_date"].nunique() if not daily_all.empty else 0
    trade_ratio = float(n_signal / n_calendar) if n_calendar else 0.0

    return {
        "overall_accuracy": overall_acc,
        "number_of_trade_days": int(n_signal),
        "trade_ratio": trade_ratio,
        "confusion_matrix": cm_list,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--company-id", type=int, default=COMPANY_ID)
    args = parser.parse_args()
    ensure_dirs()
    out_dir = output_backtest_dir(int(args.company_id))
    out_dir.mkdir(parents=True, exist_ok=True)

    used_row, orig_row = pick_used_config(int(args.company_id))
    dataset_name = str(used_row["dataset_name"])
    feature_type = str(used_row["feature_type"])
    pca_used = bool(used_row["pca_used"])
    model_name = str(used_row["model_name"])
    n_horizon = int(used_row["N"])

    proc_path = DATA_PROCESSED / f"{dataset_name}_processed.csv"
    if not proc_path.is_file():
        print(f"[backtest_rolling] Missing processed file {proc_path}", file=sys.stderr)
        return 1

    print(
        f"[backtest_rolling] Using dataset={dataset_name} feature={feature_type} "
        f"pca={pca_used} model={model_name} horizon_N={n_horizon}"
    )

    df = pd.read_csv(proc_path)
    df["article_date"] = pd.to_datetime(df["article_date"]).dt.normalize()
    df["ym"] = df["article_date"].dt.to_period("M")

    engine = get_engine()
    prices = load_prices(engine, args.company_id)

    months = sorted(df["ym"].dropna().unique())
    if len(months) <= TRAIN_MONTHS:
        print(
            f"[backtest_rolling] Need >{TRAIN_MONTHS} months; got {len(months)}.",
            file=sys.stderr,
        )
        return 1

    article_rows: list[dict] = []
    fold_rows: list[dict] = []
    all_daily: list[pd.DataFrame] = []

    y_true_all: list[int] = []
    y_pred_all: list[int] = []

    for i in range(TRAIN_MONTHS, len(months)):
        test_month = months[i]
        train_months = months[i - TRAIN_MONTHS : i]
        train_df = df.loc[df["ym"].isin(train_months)]
        test_df = df.loc[df["ym"] == test_month]
        if test_df.empty:
            continue
        try:
            pred = fold_train_predict(
                train_df,
                test_df,
                feature_type=feature_type,
                pca_used=pca_used,
                model_name=model_name,
            )
        except Exception as e:
            print(f"[backtest_rolling] Fold {test_month} skipped: {e}", file=sys.stderr)
            continue

        te = test_df.reset_index(drop=True)
        for j, (_, r) in enumerate(te.iterrows()):
            plab = "up" if int(pred[j]) == 1 else "down"
            article_rows.append(
                {
                    "no": r["no"],
                    "article_date": str(r["article_date"].date()),
                    "predicted_label": plab,
                    "test_month": str(test_month),
                }
            )

        dfd = pd.DataFrame(
            {
                "article_date": te["article_date"],
                "pred": pred.astype(int),
            }
        )
        daily = _daily_signals(dfd, margin=MARGIN_DEFAULT)
        daily["test_month"] = str(test_month)
        all_daily.append(daily)

        fold_true: list[int] = []
        fold_pred: list[int] = []
        for _, dr in daily.iterrows():
            sig = dr["signal"]
            if sig == "no_signal":
                continue
            d = pd.Timestamp(dr["article_date"]).normalize()
            fr = forward_trading_return(prices, d, n_horizon)
            if fr is None or fr == 0:
                continue
            act = 1 if fr > 0 else 0
            pr = 1 if sig == "up" else 0
            fold_true.append(act)
            fold_pred.append(pr)
            y_true_all.append(act)
            y_pred_all.append(pr)

        if fold_true:
            acc_fold = float(np.mean(np.array(fold_true) == np.array(fold_pred)))
        else:
            acc_fold = float("nan")
        fold_rows.append(
            {
                "test_month": str(test_month),
                "n_train_articles": len(train_df),
                "n_test_articles": len(te),
                "fold_accuracy": acc_fold,
                "n_eval_days": len(fold_true),
            }
        )

    if not article_rows:
        print("[backtest_rolling] No predictions produced.", file=sys.stderr)
        return 1

    art_out = pd.DataFrame(article_rows)
    art_out.to_csv(out_dir / "article_predictions.csv", index=False, encoding="utf-8-sig")

    daily_all = pd.concat(all_daily, ignore_index=True) if all_daily else pd.DataFrame()
    daily_all.to_csv(out_dir / "daily_signals.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame(fold_rows).to_csv(out_dir / "fold_summary.csv", index=False, encoding="utf-8-sig")

    if y_true_all:
        overall_acc = float(np.mean(np.array(y_true_all) == np.array(y_pred_all)))
        from sklearn.metrics import confusion_matrix

        cm = confusion_matrix(y_true_all, y_pred_all, labels=[1, 0])
        cm_list = cm.tolist()
    else:
        overall_acc = float("nan")
        cm_list = [[0, 0], [0, 0]]

    signal_days = daily_all.loc[daily_all["signal"] != "no_signal"]
    n_signal = len(signal_days)
    n_calendar = daily_all["article_date"].nunique() if not daily_all.empty else 0
    trade_ratio = float(n_signal / n_calendar) if n_calendar else 0.0

    report = {
        "selected_model_source": "slide_like_k0_only_from_model_comparison",
        "dataset_name": dataset_name,
        "N": n_horizon,
        "K": float(used_row["K"]),
        "feature_type": feature_type,
        "pca_used": pca_used,
        "model_name": model_name,
        "train_months": TRAIN_MONTHS,
        "margin": MARGIN_DEFAULT,
        "horizon": n_horizon,
        "overall_accuracy": overall_acc,
        "number_of_trade_days": int(n_signal),
        "trade_ratio": trade_ratio,
        "confusion_matrix": cm_list,
        "company_id": args.company_id,
        "company_name": COMPANY_NAME,
    }
    (out_dir / "backtest_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    used_payload = {
        "selection_mode": str(used_row.get("selection_mode", "slide_like_k0_only")),
        "dataset_name": dataset_name,
        "N": n_horizon,
        "K": float(used_row["K"]),
        "feature_type": feature_type,
        "pca_used": pca_used,
        "model_name": model_name,
        "fallback_from_dataset_name": orig_row["dataset_name"] if orig_row else None,
        "fallback_from_model_name": orig_row["model_name"] if orig_row else None,
    }
    (out_dir / "used_backtest_model.json").write_text(
        json.dumps(used_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"[backtest_rolling] Wrote outputs under {out_dir}")
    return 0


def _daily_signals(dfd: pd.DataFrame, *, margin: float) -> pd.DataFrame:
    rows: list[dict] = []
    for day, g in dfd.groupby("article_date", sort=True):
        bull = int((g["pred"] == 1).sum())
        bear = int((g["pred"] == 0).sum())
        total = bull + bear
        if total == 0:
            rows.append(
                {
                    "article_date": day,
                    "bull_count": bull,
                    "bear_count": bear,
                    "total_count": total,
                    "margin_value": float("nan"),
                    "signal": "no_signal",
                }
            )
            continue
        margin_value = abs(bull - bear) / total
        if margin_value < margin:
            sig = "no_signal"
        elif bull > bear:
            sig = "up"
        elif bear > bull:
            sig = "down"
        else:
            sig = "no_signal"
        rows.append(
            {
                "article_date": day,
                "bull_count": bull,
                "bear_count": bear,
                "total_count": total,
                "margin_value": margin_value,
                "signal": sig,
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    raise SystemExit(main())
