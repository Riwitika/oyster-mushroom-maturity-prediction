"""
Training and Benchmarking Pipeline for Environment-Only Oyster Mushroom Maturity Prediction.

Compares tabular classification baselines on the validation set, conducts sample-weighting
ablation, saves the optimal model, and evaluates strictly once on the quarantined test set.
"""

import os
import sys
import json
import random
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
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
    roc_curve,
    precision_recall_curve,
)

from src.models.environment_dataset import (
    load_environment_splits,
    compute_frame_balanced_weights,
    COMMON_ENVIRONMENTAL_FEATURES,
    LABEL_MAP,
)
from src.models.environment_model import (
    get_candidate_models,
    evaluate_model,
    compute_permutation_importance,
)


def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def plot_confusion_matrices(y_true: np.ndarray, y_pred: np.ndarray, save_path: Path) -> None:
    """Plot raw count and normalized confusion matrices side by side."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    labels = ["Immature", "Mature"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=labels, yticklabels=labels, ax=ax1, annot_kws={"size": 14, "weight": "bold"}
    )
    ax1.set_title("Environment-Only Test Confusion Matrix (Counts)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("True Maturity Label", fontsize=11)
    ax1.set_xlabel("Predicted Maturity Label", fontsize=11)

    sns.heatmap(
        cm_norm, annot=True, fmt=".2%", cmap="Blues", cbar=True,
        xticklabels=labels, yticklabels=labels, ax=ax2, annot_kws={"size": 14, "weight": "bold"}
    )
    ax2.set_title("Environment-Only Test Confusion Matrix (Recall)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("True Maturity Label", fontsize=11)
    ax2.set_xlabel("Predicted Maturity Label", fontsize=11)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_roc_pr_curves(y_true: np.ndarray, y_prob: np.ndarray, save_path: Path) -> None:
    """Plot ROC and Precision-Recall curves on held-out test set."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)

    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # ROC Curve
    ax1.plot(fpr, tpr, color="#2b5c8f", lw=2.5, label=f"ROC (AUC = {roc_auc:.4f})")
    ax1.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Chance (AUC = 0.50)")
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax1.set_ylabel("True Positive Rate (Recall)", fontsize=11)
    ax1.set_title("Test ROC Curve — Mature Class (Environment-Only)", fontsize=12, fontweight="bold")
    ax1.legend(loc="lower right")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # PR Curve
    prevalence = np.mean(y_true)
    ax2.plot(recall, precision, color="#107c41", lw=2.5, label=f"PR (AUC = {pr_auc:.4f})")
    ax2.axhline(y=prevalence, color="gray", linestyle="--", label=f"Baseline ({prevalence:.2%})")
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel("Recall", fontsize=11)
    ax2.set_ylabel("Precision", fontsize=11)
    ax2.set_title("Test Precision-Recall Curve — Mature Class (Environment-Only)", fontsize=12, fontweight="bold")
    ax2.legend(loc="lower left")
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_feature_importance(importance_dict: Dict[str, float], save_path: Path) -> None:
    """Plot horizontal bar chart of feature importances."""
    features = list(importance_dict.keys())[::-1]
    importances = list(importance_dict.values())[::-1]

    plt.figure(figsize=(10, 6))
    bars = plt.barh(features, importances, color="#388e3c", edgecolor="black", alpha=0.85)
    plt.xlabel("Permutation Importance (Mean ROC-AUC Decrease)", fontsize=11)
    plt.title("Environmental Feature Importance (Validation Set)", fontsize=13, fontweight="bold")
    plt.grid(True, axis="x", linestyle="--", alpha=0.5)

    for bar in bars:
        width = bar.get_width()
        plt.text(
            width + 0.001, bar.get_y() + bar.get_height() / 2,
            f"{width:.4f}", ha="left", va="center", fontsize=9, fontweight="bold"
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_frame_maturity_proportions(df_train: pd.DataFrame, df_val: pd.DataFrame, save_path: Path) -> None:
    """Diagnostic plot showing the distribution of mature crop proportions per parent frame."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    for ax, df, title in [(ax1, df_train, "Train Set Frames (N=364)"), (ax2, df_val, "Validation Set Frames (N=78)")]:
        frame_ratios = df.groupby("parent_image_id")["target"].mean()
        ax.hist(frame_ratios, bins=20, color="#1976d2", edgecolor="black", alpha=0.8)
        ax.axvline(x=0.0, color="orange", linestyle="--", lw=2, label="Pure Immature (0%)")
        ax.axvline(x=1.0, color="green", linestyle="--", lw=2, label="Pure Mature (100%)")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Mature Crop Ratio within Camera Frame", fontsize=11)
        ax.set_ylabel("Number of Parent Camera Frames", fontsize=11)
        ax.legend(loc="upper center")
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def run_environment_training_pipeline() -> Dict[str, Any]:
    """Execute complete environment-only training, validation selection, and single-shot test evaluation."""
    project_root = Path(__file__).resolve().parent.parent.parent
    set_seed(42)

    print("=" * 70)
    print("STARTING ENVIRONMENT-ONLY OYSTER MUSHROOM MATURITY CLASSIFIER PIPELINE")
    print("Features: 11 Common Cross-Cycle Telemetry Variables")
    print("Target: Immature (0) vs Mature (1) | Strictly Zero Visual/Temporal Inputs")
    print("=" * 70)

    # 1. Load dataset splits
    splits = load_environment_splits(project_root=project_root)
    df_train = splits["train"]
    df_val = splits["validation"]
    df_test = splits["test"]

    features = list(COMMON_ENVIRONMENTAL_FEATURES)
    X_train = df_train[features].copy()
    y_train = df_train["target"].values
    X_val = df_val[features].copy()
    y_val = df_val["target"].values
    X_test = df_test[features].copy()
    y_test = df_test["target"].values

    print(f"\n[Dataset Partitions Loaded]")
    print(f"  Train:      {len(X_train)} crops ({int((y_train == 1).sum())} Mature, {int((y_train == 0).sum())} Immature) across {df_train['parent_image_id'].nunique()} frames")
    print(f"  Validation: {len(X_val)} crops ({int((y_val == 1).sum())} Mature, {int((y_val == 0).sum())} Immature) across {df_val['parent_image_id'].nunique()} frames")
    print(f"  Test:       {len(X_test)} crops ({int((y_test == 1).sum())} Mature, {int((y_test == 0).sum())} Immature) across {df_test['parent_image_id'].nunique()} frames")

    # Output paths
    model_save_path = project_root / "models" / "environment_model" / "best_environment_model.joblib"
    model_save_path.parent.mkdir(parents=True, exist_ok=True)
    history_save_path = project_root / "reports" / "environment_training_history.json"
    figures_dir = project_root / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 2. Benchmark candidate models on validation partition
    print("\n" + "-" * 70)
    print("BENCHMARKING CANDIDATE MODELS ON VALIDATION PARTITION")
    print("-" * 70)

    candidate_models = get_candidate_models(seed=42)
    val_benchmark_results = {}

    for name, model in candidate_models.items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_val, y_val)
        val_benchmark_results[name] = {
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "brier_score": metrics["brier_score"],
        }
        print(f"  {name:22s} | Val Acc: {metrics['accuracy']:.4f} | Bal Acc: {metrics['balanced_accuracy']:.4f} | Macro F1: {metrics['macro_f1']:.4f} | AUC: {metrics['roc_auc']:.4f}")

    # 3. Validation sample weighting ablation: Ordinary vs Frame-Balanced
    print("\n" + "-" * 70)
    print("VALIDATION ABLATION: ORDINARY VS FRAME-BALANCED SAMPLE WEIGHTING")
    print("-" * 70)
    frame_weights_train = compute_frame_balanced_weights(df_train)

    weight_ablation_results = {}
    for w_name, w_vec in [("Unweighted (Standard)", None), ("Frame-Balanced Weights", frame_weights_train)]:
        clf = candidate_models["HistGradientBoosting"]
        clf.fit(X_train, y_train, sample_weight=w_vec)
        w_metrics = evaluate_model(clf, X_val, y_val)
        weight_ablation_results[w_name] = {
            "accuracy": w_metrics["accuracy"],
            "balanced_accuracy": w_metrics["balanced_accuracy"],
            "macro_f1": w_metrics["macro_f1"],
            "roc_auc": w_metrics["roc_auc"],
        }
        print(f"  {w_name:24s} | Val Acc: {w_metrics['accuracy']:.4f} | Bal Acc: {w_metrics['balanced_accuracy']:.4f} | Macro F1: {w_metrics['macro_f1']:.4f} | AUC: {w_metrics['roc_auc']:.4f}")

    # 4. Fit best selected model (HistGradientBoosting with standard weighting)
    best_model_name = "HistGradientBoosting"
    best_model = candidate_models[best_model_name]
    best_model.fit(X_train, y_train)

    joblib.dump(best_model, str(model_save_path))
    print(f"\n[Best Model Saved]: {model_save_path}")

    # 5. Permutation importance on validation set
    print("\n[Computing Validation Permutation Feature Importance...]")
    importance_dict = compute_permutation_importance(best_model, X_val, y_val, features, seed=42)
    for feat, imp in list(importance_dict.items())[:5]:
        print(f"  Top Feature: {feat:28s} (AUC decrease: {imp:+.4f})")
    plot_feature_importance(importance_dict, figures_dir / "environment_model_feature_importance.png")
    plot_frame_maturity_proportions(df_train, df_val, figures_dir / "environment_frame_maturity_proportions.png")

    # 6. SINGLE-SHOT EVALUATION ON HELD-OUT TEST PARTITION (N = 1,214)
    print("\n" + "=" * 70)
    print("SINGLE-SHOT TEST SET EVALUATION (N = 1,214 crops)")
    print("=" * 70)

    test_metrics = evaluate_model(best_model, X_test, y_test)
    y_test_probs = best_model.predict_proba(X_test)[:, 1]
    y_test_pred = best_model.predict(X_test)

    # Baseline on test set for direct comparison
    lr_model = candidate_models["Logistic Regression"]
    lr_metrics = evaluate_model(lr_model, X_test, y_test)
    maj_metrics = evaluate_model(candidate_models["Majority Baseline"], X_test, y_test)

    print("\n--- TEST SET CLASSIFICATION REPORT (HistGradientBoosting) ---")
    print(test_metrics["classification_report"])
    print(f"Accuracy:          {test_metrics['accuracy']:.4f} ({test_metrics['accuracy']*100:.2f}%)")
    print(f"Balanced Accuracy: {test_metrics['balanced_accuracy']:.4f}")
    print(f"Macro F1:          {test_metrics['macro_f1']:.4f}")
    print(f"Weighted F1:       {test_metrics['weighted_f1']:.4f}")
    print(f"ROC-AUC:           {test_metrics['roc_auc']:.4f}")
    print(f"PR-AUC:            {test_metrics['pr_auc']:.4f}")
    print(f"Brier Score:       {test_metrics['brier_score']:.4f}")
    print(f"Confusion Matrix:  {test_metrics['confusion_matrix']}")

    # 7. Cycle-wise and Mixed-Frame Breakdown
    # Cycle breakdown
    cycle_breakdown = {}
    for c_name in ["Cycle_I", "Cycle_II"]:
        idx_c = (df_test["cultivation_cycle"] == c_name).values
        m_c = evaluate_model(best_model, X_test[idx_c], y_test[idx_c])
        cycle_breakdown[c_name] = {
            "sample_count": int(np.sum(idx_c)),
            "accuracy": m_c["accuracy"],
            "balanced_accuracy": m_c["balanced_accuracy"],
            "macro_f1": m_c["macro_f1"],
            "roc_auc": m_c["roc_auc"],
        }
        print(f"\n  [{c_name} Test Subset (N={np.sum(idx_c)})]: Acc={m_c['accuracy']:.4f}, Macro F1={m_c['macro_f1']:.4f}, AUC={m_c['roc_auc']:.4f}")

    # Mixed-frame vs Pure-frame breakdown
    frame_target_counts = df_test.groupby("parent_image_id")["target"].agg(
        has_mature=lambda x: (x == 1).any(),
        has_immature=lambda x: (x == 0).any(),
    )
    mixed_pids = set(frame_target_counts[frame_target_counts["has_mature"] & frame_target_counts["has_immature"]].index)
    idx_mixed = df_test["parent_image_id"].isin(mixed_pids).values
    idx_pure = ~idx_mixed

    m_mixed = evaluate_model(best_model, X_test[idx_mixed], y_test[idx_mixed])
    m_pure = evaluate_model(best_model, X_test[idx_pure], y_test[idx_pure])

    frame_type_breakdown = {
        "mixed_frames": {
            "sample_count": int(np.sum(idx_mixed)),
            "accuracy": m_mixed["accuracy"],
            "balanced_accuracy": m_mixed["balanced_accuracy"],
            "macro_f1": m_mixed["macro_f1"],
            "roc_auc": m_mixed["roc_auc"],
        },
        "pure_frames": {
            "sample_count": int(np.sum(idx_pure)),
            "accuracy": m_pure["accuracy"],
            "balanced_accuracy": m_pure["balanced_accuracy"],
            "macro_f1": m_pure["macro_f1"],
            "roc_auc": m_pure["roc_auc"],
        },
    }
    print(f"\n  [Mixed Frames Subset (N={np.sum(idx_mixed)})]: Acc={m_mixed['accuracy']:.4f}, Macro F1={m_mixed['macro_f1']:.4f}, AUC={m_mixed['roc_auc']:.4f}")
    print(f"  [Pure Frames Subset  (N={np.sum(idx_pure)})]: Acc={m_pure['accuracy']:.4f}, Macro F1={m_pure['macro_f1']:.4f}, AUC={m_pure['roc_auc']:.4f}")

    # Generate evaluation figures
    plot_confusion_matrices(y_test, y_test_pred, figures_dir / "environment_model_confusion_matrix.png")
    plot_roc_pr_curves(y_test, y_test_probs, figures_dir / "environment_model_pr_roc_curves.png")
    print(f"\n[Plots Saved]:")
    print(f"  {figures_dir / 'environment_model_confusion_matrix.png'}")
    print(f"  {figures_dir / 'environment_model_pr_roc_curves.png'}")
    print(f"  {figures_dir / 'environment_model_feature_importance.png'}")
    print(f"  {figures_dir / 'environment_frame_maturity_proportions.png'}")

    # 8. Save comprehensive history and report JSON
    summary = {
        "model_architecture": "HistGradientBoostingClassifier",
        "selected_features": features,
        "validation_benchmark": val_benchmark_results,
        "sample_weighting_ablation": weight_ablation_results,
        "feature_importances": importance_dict,
        "test_metrics": {
            "test_sample_count": len(y_test),
            "test_mature_count": int(np.sum(y_test == 1)),
            "test_immature_count": int(np.sum(y_test == 0)),
            "accuracy": test_metrics["accuracy"],
            "balanced_accuracy": test_metrics["balanced_accuracy"],
            "macro_precision": test_metrics["macro_precision"],
            "macro_recall": test_metrics["macro_recall"],
            "macro_f1": test_metrics["macro_f1"],
            "weighted_f1": test_metrics["weighted_f1"],
            "mature_metrics": test_metrics["mature_metrics"],
            "immature_metrics": test_metrics["immature_metrics"],
            "roc_auc": test_metrics["roc_auc"],
            "pr_auc": test_metrics["pr_auc"],
            "brier_score": test_metrics["brier_score"],
            "confusion_matrix": test_metrics["confusion_matrix"],
            "classification_report": test_metrics["classification_report"],
        },
        "baselines_comparison": {
            "majority_baseline": {
                "accuracy": maj_metrics["accuracy"],
                "macro_f1": maj_metrics["macro_f1"],
                "roc_auc": maj_metrics["roc_auc"],
            },
            "logistic_regression": {
                "accuracy": lr_metrics["accuracy"],
                "macro_f1": lr_metrics["macro_f1"],
                "roc_auc": lr_metrics["roc_auc"],
            },
            "hist_gradient_boosting": {
                "accuracy": test_metrics["accuracy"],
                "macro_f1": test_metrics["macro_f1"],
                "roc_auc": test_metrics["roc_auc"],
            },
        },
        "cycle_breakdown": cycle_breakdown,
        "frame_type_breakdown": frame_type_breakdown,
    }

    with open(history_save_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Results JSON Saved]: {history_save_path}")

    return summary


if __name__ == "__main__":
    run_environment_training_pipeline()
