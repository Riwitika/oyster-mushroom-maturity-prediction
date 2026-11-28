"""
Model Definitions and Benchmarking for Environment-Only Oyster Mushroom Maturity Prediction.

Implements tabular classification models (Logistic Regression, Random Forest,
Extra Trees, HistGradientBoosting) with leakage-safe training and validation selection.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    classification_report,
)
from sklearn.inspection import permutation_importance


def get_candidate_models(seed: int = 42) -> Dict[str, BaseEstimator]:
    """
    Construct dictionary of candidate tabular classification models.
    All models use balanced class weighting to handle class distribution.
    """
    models = {
        "Majority Baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", random_state=seed, max_iter=1000)),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=100,
                max_depth=6,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=seed,
            )),
        ]),
        "Extra Trees": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", ExtraTreesClassifier(
                n_estimators=100,
                max_depth=6,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=seed,
            )),
        ]),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            class_weight="balanced",
            max_depth=5,
            min_samples_leaf=20,
            learning_rate=0.1,
            max_iter=100,
            random_state=seed,
        ),
    }
    return models


def evaluate_model(
    model: BaseEstimator,
    X: pd.DataFrame,
    y: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Calculate comprehensive evaluation metrics on a dataset."""
    y_pred = model.predict(X)
    
    # Probabilities
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        if probs.shape[1] == 2:
            y_prob = probs[:, 1]
        else:
            y_prob = np.zeros(len(y))
    else:
        y_prob = y_pred.astype(float)

    acc = float(accuracy_score(y, y_pred))
    bal_acc = float(balanced_accuracy_score(y, y_pred))
    prec_macro = float(precision_score(y, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y, y_pred, average="weighted", zero_division=0))

    prec_mature = float(precision_score(y, y_pred, pos_label=1, zero_division=0))
    rec_mature = float(recall_score(y, y_pred, pos_label=1, zero_division=0))
    f1_mature = float(f1_score(y, y_pred, pos_label=1, zero_division=0))

    prec_immature = float(precision_score(y, y_pred, pos_label=0, zero_division=0))
    rec_immature = float(recall_score(y, y_pred, pos_label=0, zero_division=0))
    f1_immature = float(f1_score(y, y_pred, pos_label=0, zero_division=0))

    # ROC / PR AUC
    try:
        roc_auc = float(roc_auc_score(y, y_prob))
        pr_auc = float(average_precision_score(y, y_prob))
    except ValueError:
        roc_auc = 0.5
        pr_auc = float(np.mean(y))

    brier = float(brier_score_loss(y, y_prob))
    cm = confusion_matrix(y, y_pred).tolist()
    report = classification_report(y, y_pred, target_names=["Immature", "Mature"], digits=4, zero_division=0)

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_precision": prec_macro,
        "macro_recall": rec_macro,
        "macro_f1": f1_macro,
        "weighted_f1": f1_weighted,
        "mature_metrics": {
            "precision": prec_mature,
            "recall": rec_mature,
            "f1_score": f1_mature,
        },
        "immature_metrics": {
            "precision": prec_immature,
            "recall": rec_immature,
            "f1_score": f1_immature,
        },
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "confusion_matrix": cm,
        "classification_report": report,
    }


def compute_permutation_importance(
    model: BaseEstimator,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    feature_names: List[str],
    seed: int = 42,
) -> Dict[str, float]:
    """Compute permutation importance on the validation set."""
    perm = permutation_importance(model, X_val, y_val, n_repeats=10, random_state=seed, scoring="roc_auc")
    importance_dict = {
        name: float(imp) for name, imp in zip(feature_names, perm.importances_mean)
    }
    return dict(sorted(importance_dict.items(), key=lambda item: item[1], reverse=True))
