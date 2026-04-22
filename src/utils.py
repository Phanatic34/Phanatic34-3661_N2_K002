"""Shared helpers: prices, returns, labeling, chi-square term selection, serialization."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import chi2
from sqlalchemy.engine import Engine

from src.config import PCA_MAX_COMPONENTS, PCA_VARIANCE_TARGET, RANDOM_SEED


PRICES_QUERY = """
SELECT trade_date, closing_price
FROM stock_prices
WHERE company_id = %(company_id)s
ORDER BY trade_date ASC
"""


def load_prices(engine: Engine, company_id: int) -> pd.DataFrame:
    df = pd.read_sql(PRICES_QUERY, engine, params={"company_id": company_id})
    if df.empty:
        raise ValueError(f"No rows in stock_prices for company_id={company_id!r}.")
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.normalize()
    df["closing_price"] = pd.to_numeric(df["closing_price"], errors="coerce")
    bad = df["closing_price"].isna() | (df["closing_price"] <= 0)
    if bad.any():
        df = df.loc[~bad].reset_index(drop=True)
    return df


def forward_trading_return(
    prices: pd.DataFrame,
    calendar_day: pd.Timestamp,
    n_trading: int,
) -> float | None:
    """(close[t+n] - close[t]) / close[t] with t = last trade_date <= calendar_day."""
    if n_trading < 1:
        raise ValueError("n_trading must be >= 1")
    p = prices.sort_values("trade_date").reset_index(drop=True)
    if p.empty:
        return None
    t_ns = p["trade_date"].values.astype("datetime64[ns]")
    close = p["closing_price"].astype(float).values
    d64 = np.datetime64(pd.Timestamp(calendar_day).normalize().to_datetime64())
    pos = int(np.searchsorted(t_ns, d64, side="right") - 1)
    if pos < 0 or pos + n_trading >= len(close):
        return None
    bp = float(close[pos])
    fp = float(close[pos + n_trading])
    if bp <= 0 or np.isnan(bp) or np.isnan(fp):
        return None
    return (fp - bp) / bp


def return_n_for_article_date(
    article_date: pd.Timestamp,
    prices: pd.DataFrame,
    n: int,
) -> tuple[pd.Timestamp, pd.Timestamp, float, float, float] | None:
    """
    Latest trading day <= article_date as base; n-th forward trading close.
    Returns (base_trade_date, future_trade_date, base_close, future_close, return_n) or None.
    """
    p = prices.sort_values("trade_date").reset_index(drop=True)
    if p.empty or n < 1:
        return None
    t_ns = p["trade_date"].values.astype("datetime64[ns]")
    close = p["closing_price"].astype(float).values
    d64 = np.datetime64(pd.Timestamp(article_date).normalize().to_datetime64())
    pos = int(np.searchsorted(t_ns, d64, side="right") - 1)
    if pos < 0 or pos + n >= len(close):
        return None
    bp = float(close[pos])
    fp = float(close[pos + n])
    if bp <= 0 or np.isnan(bp) or np.isnan(fp):
        return None
    ret = (fp - bp) / bp
    return (
        pd.Timestamp(p.at[pos, "trade_date"]).normalize(),
        pd.Timestamp(p.at[pos + n, "trade_date"]).normalize(),
        bp,
        fp,
        ret,
    )


def ternary_label(return_n: float, k: float) -> str:
    if k == 0:
        if return_n > 0:
            return "up"
        if return_n < 0:
            return "down"
        return "neutral"
    if return_n >= k:
        return "up"
    if return_n <= -k:
        return "down"
    return "neutral"


def make_count_vectorizer(*, binary: bool) -> CountVectorizer:
    return CountVectorizer(
        analyzer=lambda doc: str(doc).split(),
        preprocessor=None,
        lowercase=False,
        binary=binary,
    )


def chi2_select_term_indices(
    X: sparse.csr_matrix,
    y: np.ndarray,
    *,
    top_per_class: int,
) -> np.ndarray:
    """
    Pick up to `top_per_class` terms enriched in up (y=1) and same for down, ranked by chi2.
    Merge unique indices. Falls back to global top chi2 if a side is empty.
    """
    y = np.asarray(y).astype(np.int32)
    if X.shape[0] < 2 or len(np.unique(y)) < 2:
        return np.array([], dtype=int)

    scores, _ = chi2(X, y)
    scores = np.nan_to_num(np.asarray(scores, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    n_features = X.shape[1]
    up = y == 1
    down = y == 0
    if up.sum() == 0 or down.sum() == 0:
        return np.array([], dtype=int)

    X_up = X[up]
    X_down = X[down]
    mean_up = np.asarray(X_up.mean(axis=0)).ravel()
    mean_down = np.asarray(X_down.mean(axis=0)).ravel()
    direction = mean_up - mean_down

    idx_all = np.arange(n_features)
    up_idx = idx_all[direction > 0]
    down_idx = idx_all[direction < 0]

    def take_top(bucket: np.ndarray) -> np.ndarray:
        if bucket.size == 0:
            return bucket.astype(int)
        order = np.argsort(-scores[bucket])
        return bucket[order[:top_per_class]]

    up_pick = take_top(up_idx)
    down_pick = take_top(down_idx)

    if up_pick.size == 0 and down_pick.size == 0:
        order = np.argsort(-scores)
        return order[: min(2 * top_per_class, n_features)]

    merged = np.unique(np.concatenate([up_pick, down_pick]))
    return merged


def truncated_svd_fit_transform_train(
    X_train: sparse.csr_matrix,
    X_test: sparse.csr_matrix,
    *,
    random_state: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """
    Choose component count from training matrix only (~PCA_VARIANCE_TARGET explained),
    fit TruncatedSVD on train, transform train and test.
    """
    n_samples, n_features = X_train.shape
    hard_cap = min(
        PCA_MAX_COMPONENTS,
        max(1, min(n_samples, n_features) - 1),
    )
    if hard_cap < 1 or n_features < 1:
        svd = TruncatedSVD(n_components=1, random_state=random_state, n_iter=7)
        Xt = svd.fit_transform(X_train)
        Xe = svd.transform(X_test)
        return Xt, Xe, 1, float(svd.explained_variance_ratio_.sum())

    probe_k = min(40, hard_cap)
    probe = TruncatedSVD(n_components=probe_k, random_state=random_state, n_iter=7)
    probe.fit(X_train)
    c = np.cumsum(probe.explained_variance_ratio_)
    k = int(np.searchsorted(c, PCA_VARIANCE_TARGET)) + 1
    k = max(1, min(k, hard_cap))
    svd = TruncatedSVD(n_components=k, random_state=random_state, n_iter=10)
    Xt = svd.fit_transform(X_train)
    Xe = svd.transform(X_test)
    return Xt, Xe, k, float(svd.explained_variance_ratio_.sum())


def confusion_matrix_to_json(cm: Any) -> str:
    if hasattr(cm, "tolist"):
        return json.dumps(cm.tolist())
    return json.dumps(cm)


def parse_confusion_matrix_json(s: str) -> list[list[int]]:
    return json.loads(s)


def parse_stem_N_K(stem: str) -> tuple[int, float]:
    """Parse N and K from e.g. articles_3661_N2_K001."""
    m = re.match(r"^articles_\d+_N(\d+)_K(\d+)$", stem)
    if not m:
        return 0, 0.0
    n = int(m.group(1))
    kt = m.group(2)
    if kt == "0":
        return n, 0.0
    return n, int(kt) / 100.0
