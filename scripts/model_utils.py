from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def patch_sklearn_for_tabpfn() -> None:
    """Compatibility shim for bundled TabPFN with newer scikit-learn versions."""
    import sklearn.utils.validation as validation

    if not hasattr(validation, "_is_pandas_df") and hasattr(validation, "is_pandas_df"):
        validation._is_pandas_df = validation.is_pandas_df


def sensitivity_specificity(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_pred = np.asarray(y_pred, dtype=int).ravel()
    tp = np.sum((y_pred == 1) & (y_true == 1))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    return float(sensitivity), float(specificity)


def positive_scores(model, x: pd.DataFrame | np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(x)
        return 1 / (1 + np.exp(-scores))
    raise TypeError(f"{type(model).__name__} has no predict_proba or decision_function")


def evaluate_model(
    name: str,
    model,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
) -> tuple[pd.Series, np.ndarray]:
    y_pred = model.predict(x_test)
    y_prob = positive_scores(model, x_test)
    sens, spec = sensitivity_specificity(y_test, y_pred)
    row = pd.Series(
        {
            "train_accuracy": model.score(x_train, y_train),
            "test_accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "sensitivity": sens,
            "specificity": spec,
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "youden_index": sens + spec - 1,
            "auc": roc_auc_score(y_test, y_prob),
        },
        name=name,
    )
    return row, y_prob


def train_candidate_models(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
    random_state: int,
    tabpfn_checkpoint: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.svm import LinearSVC
    from sklearn.tree import DecisionTreeClassifier

    models = {
        "Logistic regression": LogisticRegression(
            C=1,
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        ),
        "Gaussian naive Bayes": GaussianNB(),
        "Support vector machine": LinearSVC(
            C=1,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Decision tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=random_state,
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=random_state,
        ),
    }

    try:
        import xgboost as xgb

        models["XGBoost"] = xgb.XGBClassifier(
            learning_rate=0.1,
            max_depth=3,
            n_estimators=100,
            random_state=random_state,
            eval_metric="logloss",
        )
    except ImportError:
        pass

    try:
        import lightgbm as lgb

        models["LightGBM"] = lgb.LGBMClassifier(
            learning_rate=0.1,
            n_estimators=100,
            random_state=random_state,
        )
    except ImportError:
        pass

    if tabpfn_checkpoint is not None and Path(tabpfn_checkpoint).exists():
        patch_sklearn_for_tabpfn()
        from tabpfn import TabPFNClassifier

        models["TabPFN"] = TabPFNClassifier(
            model_path=str(tabpfn_checkpoint),
            device="cpu",
            n_estimators=28,
            inference_precision="auto",
        )

    rows = []
    probabilities = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        row, y_prob = evaluate_model(name, model, x_train, y_train, x_test, y_test)
        rows.append(row)
        probabilities[name] = y_prob

    return pd.DataFrame(rows), probabilities
