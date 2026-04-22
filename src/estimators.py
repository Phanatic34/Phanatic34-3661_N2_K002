"""Sklearn estimator factory for training and rolling backtest (fresh fit each time)."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier


def _xgb_available() -> Any:
    try:
        from xgboost import XGBClassifier

        return XGBClassifier
    except ImportError:
        return None


def build_estimator(
    model_name: str,
    *,
    pca_used: bool,
    random_state: int,
) -> Any:
    if model_name == "Naive Bayes":
        if pca_used:
            raise ValueError("Naive Bayes cannot be used with PCA/SVD features.")
        return MultinomialNB()

    if model_name == "KNN":
        return KNeighborsClassifier(n_neighbors=5, weights="distance")

    if model_name == "SVM linear":
        return LinearSVC(
            C=1.0,
            class_weight="balanced",
            max_iter=8000,
            dual="auto",
            random_state=random_state,
        )

    if model_name == "SVM rbf":
        return SVC(
            kernel="rbf",
            C=1.0,
            class_weight="balanced",
            gamma="scale",
            random_state=random_state,
        )

    if model_name == "Decision Tree":
        return DecisionTreeClassifier(
            max_depth=16,
            class_weight="balanced",
            random_state=random_state,
        )

    if model_name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=24,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )

    if model_name == "Logistic Regression":
        return LogisticRegression(
            max_iter=4000,
            class_weight="balanced",
            solver="saga",
            random_state=random_state,
        )

    if model_name == "Voting Classifier":
        estimators = [
            (
                "svc",
                LinearSVC(
                    C=1.0,
                    class_weight="balanced",
                    max_iter=8000,
                    dual="auto",
                    random_state=random_state,
                ),
            ),
            (
                "lr",
                LogisticRegression(
                    max_iter=4000,
                    class_weight="balanced",
                    solver="saga",
                    random_state=random_state,
                ),
            ),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=16,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
        return VotingClassifier(estimators=estimators, voting="hard", n_jobs=None)

    if model_name == "XGBoost":
        XGB = _xgb_available()
        if XGB is None:
            raise ImportError("xgboost is not installed")
        return XGB(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=random_state,
            n_jobs=-1,
            verbosity=0,
            eval_metric="logloss",
        )

    raise ValueError(f"Unknown model_name: {model_name!r}")


def list_models_for_grid(*, pca_used: bool) -> list[str]:
    base = [
        "Naive Bayes",
        "KNN",
        "SVM linear",
        "SVM rbf",
        "Decision Tree",
        "Random Forest",
        "Logistic Regression",
        "Voting Classifier",
        "XGBoost",
    ]
    if pca_used:
        return [m for m in base if m != "Naive Bayes"]
    return base
