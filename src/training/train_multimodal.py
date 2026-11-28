"""
Training and Benchmarking Pipeline for Multimodal Oyster Mushroom Maturity Classifier.

Implements two-stage transfer learning fusing MobileNetV3-Small visual features
with microclimate telemetry streams, followed by single-shot evaluation on the test set
and definitive three-model comparison (Image-Only vs Environment-Only vs Multimodal).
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
import tensorflow as tf
import keras

from src.models.multimodal_dataset import (
    load_multimodal_splits,
    fit_environmental_preprocessor,
    create_multimodal_dataset,
)
from src.models.multimodal_model import (
    build_multimodal_model,
    unfreeze_multimodal_backbone,
    compile_multimodal_model,
)
from src.models.image_dataset import compute_class_weights, LABEL_MAP


def set_seed(seed: int = 42) -> None:
    """Set random seeds for deterministic execution."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def plot_training_curves(hist1: Dict, hist2: Dict, save_path: Path) -> None:
    """Plot training and validation curves across Stage 1 and Stage 2."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    loss = hist1["loss"] + hist2["loss"]
    val_loss = hist1["val_loss"] + hist2["val_loss"]
    acc = hist1["accuracy"] + hist2["accuracy"]
    val_acc = hist1["val_accuracy"] + hist2["val_accuracy"]

    epochs = range(1, len(loss) + 1)
    stage1_end = len(hist1["loss"])

    # Loss plot
    ax1.plot(epochs, loss, "o-", label="Train Loss", color="#1f77b4", linewidth=2)
    ax1.plot(epochs, val_loss, "s--", label="Val Loss", color="#ff7f0e", linewidth=2)
    ax1.axvline(x=stage1_end + 0.5, color="gray", linestyle=":", label="Stage 2 Fine-Tuning")
    ax1.set_title("Multimodal Loss (Categorical Crossentropy)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Loss", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right")

    # Accuracy plot
    ax2.plot(epochs, acc, "o-", label="Train Accuracy", color="#2ca02c", linewidth=2)
    ax2.plot(epochs, val_acc, "s--", label="Val Accuracy", color="#d62728", linewidth=2)
    ax2.axvline(x=stage1_end + 0.5, color="gray", linestyle=":", label="Stage 2 Fine-Tuning")
    ax2.set_title("Multimodal Accuracy", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Accuracy", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_confusion_matrices(y_true: np.ndarray, y_pred: np.ndarray, save_path: Path) -> None:
    """Plot raw count and normalized confusion matrices side by side."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    labels = ["Immature", "Mature"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Purples", cbar=False,
        xticklabels=labels, yticklabels=labels, ax=ax1, annot_kws={"size": 14, "weight": "bold"}
    )
    ax1.set_title("Multimodal Test Confusion Matrix (Counts)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("True Maturity Label", fontsize=11)
    ax1.set_xlabel("Predicted Maturity Label", fontsize=11)

    sns.heatmap(
        cm_norm, annot=True, fmt=".2%", cmap="Purples", cbar=True,
        xticklabels=labels, yticklabels=labels, ax=ax2, annot_kws={"size": 14, "weight": "bold"}
    )
    ax2.set_title("Multimodal Test Confusion Matrix (Recall)", fontsize=12, fontweight="bold")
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
    ax1.plot(fpr, tpr, color="#6a1b9a", lw=2.5, label=f"Multimodal ROC (AUC = {roc_auc:.4f})")
    ax1.plot([0, 1], [0, 1], color="gray", linestyle="--")
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel("False Positive Rate", fontsize=11)
    ax1.set_ylabel("True Positive Rate", fontsize=11)
    ax1.set_title("Test ROC Curve — Mature Class (Multimodal)", fontsize=12, fontweight="bold")
    ax1.legend(loc="lower right")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # PR Curve
    prevalence = np.mean(y_true)
    ax2.plot(recall, precision, color="#ad1457", lw=2.5, label=f"Multimodal PR (AUC = {pr_auc:.4f})")
    ax2.axhline(y=prevalence, color="gray", linestyle="--", label=f"Baseline ({prevalence:.2%})")
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel("Recall", fontsize=11)
    ax2.set_ylabel("Precision", fontsize=11)
    ax2.set_title("Test Precision-Recall Curve — Mature Class (Multimodal)", fontsize=12, fontweight="bold")
    ax2.legend(loc="lower left")
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_three_model_comparison(
    metrics_env: Dict,
    metrics_img: Dict,
    metrics_mm: Dict,
    save_path: Path,
) -> None:
    """Plot side-by-side bar chart comparing the three primary benchmark models."""
    metric_names = ["Accuracy", "Balanced Acc", "Macro F1", "ROC-AUC"]
    env_vals = [
        metrics_env["accuracy"] * 100,
        metrics_env["balanced_accuracy"] * 100,
        metrics_env["macro_f1"] * 100,
        metrics_env["roc_auc"] * 100,
    ]
    img_vals = [
        metrics_img["accuracy"] * 100,
        metrics_img["balanced_accuracy"] * 100,
        metrics_img["macro_f1"] * 100,
        metrics_img["roc_auc"] * 100,
    ]
    mm_vals = [
        metrics_mm["accuracy"] * 100,
        metrics_mm["balanced_accuracy"] * 100,
        metrics_mm["macro_f1"] * 100,
        metrics_mm["roc_auc"] * 100,
    ]

    x = np.arange(len(metric_names))
    width = 0.25

    plt.figure(figsize=(11, 6))
    plt.bar(x - width, env_vals, width, label="Environment-Only", color="#388e3c", alpha=0.9, edgecolor="black")
    plt.bar(x, img_vals, width, label="Image-Only", color="#1976d2", alpha=0.9, edgecolor="black")
    plt.bar(x + width, mm_vals, width, label="Multimodal (Image+Env)", color="#7b1fa2", alpha=0.9, edgecolor="black")

    plt.ylabel("Score (%)", fontsize=11)
    plt.title("Comparative Performance Across Paradigms (Quarantined Test Set, N=1,214)", fontsize=13, fontweight="bold")
    plt.xticks(x, metric_names, fontsize=11, fontweight="bold")
    plt.ylim(0, 105)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, axis="y", linestyle="--", alpha=0.5)

    # Annotate bars
    for i in range(len(metric_names)):
        plt.text(x[i] - width, env_vals[i] + 1.2, f"{env_vals[i]:.1f}%", ha="center", fontsize=9, fontweight="bold")
        plt.text(x[i], img_vals[i] + 1.2, f"{img_vals[i]:.1f}%", ha="center", fontsize=9, fontweight="bold")
        plt.text(x[i] + width, mm_vals[i] + 1.2, f"{mm_vals[i]:.1f}%", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def train_multimodal_classifier() -> Dict[str, Any]:
    """Execute end-to-end multimodal training, validation selection, and single-shot test evaluation."""
    project_root = Path(__file__).resolve().parent.parent.parent
    set_seed(42)

    print("=" * 70)
    print("STARTING MULTIMODAL OYSTER MUSHROOM MATURITY CLASSIFIER TRAINING")
    print("Architecture: MobileNetV3-Small (Visual) + MLP (Environmental) Fusion")
    print("Inputs: (224, 224, 3) Image + 11 Telemetry Features -> [Immature, Mature]")
    print("=" * 70)

    # 1. Load splits
    splits = load_multimodal_splits(project_root=project_root)
    df_train = splits["train"]
    df_val = splits["validation"]
    df_test = splits["test"]

    print(f"\n[Partitions Loaded]")
    print(f"  Train:      {len(df_train)} crops ({df_train['target'].sum()} Mature, {len(df_train) - df_train['target'].sum()} Immature)")
    print(f"  Validation: {len(df_val)} crops ({df_val['target'].sum()} Mature, {len(df_val) - df_val['target'].sum()} Immature)")
    print(f"  Test:       {len(df_test)} crops ({df_test['target'].sum()} Mature, {len(df_test) - df_test['target'].sum()} Immature)")

    # 2. Fit environmental preprocessor on train data
    env_preprocessor = fit_environmental_preprocessor(df_train)
    preprocessor_save_path = project_root / "models" / "multimodal_model" / "env_preprocessor.joblib"
    preprocessor_save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(env_preprocessor, str(preprocessor_save_path))
    print(f"[Environmental Preprocessor Saved]: {preprocessor_save_path}")

    # 3. Build multi-input tf.data pipelines
    batch_size = 32
    train_ds = create_multimodal_dataset(df_train, env_preprocessor, batch_size=batch_size, is_training=True, shuffle=True, seed=42)
    val_ds = create_multimodal_dataset(df_val, env_preprocessor, batch_size=batch_size, is_training=False, shuffle=False)
    test_ds = create_multimodal_dataset(df_test, env_preprocessor, batch_size=batch_size, is_training=False, shuffle=False)

    class_weights = compute_class_weights(df_train)
    print(f"[Class Weights]: {class_weights}")

    # Output paths
    model_save_path = project_root / "models" / "multimodal_model" / "best_multimodal_model.keras"
    history_save_path = project_root / "reports" / "multimodal_training_history.json"
    figures_dir = project_root / "reports" / "figures" / "multimodal"
    figures_dir.mkdir(parents=True, exist_ok=True)

    pretrained_img_path = str(project_root / "models" / "image_model" / "best_image_model.keras")

    # 4. Stage 1: Fusion Adaptation (Backbone Frozen)
    print("\n" + "-" * 70)
    print("STAGE 1: Fusion Adaptation (Image Backbone Frozen)")
    print("-" * 70)

    model = build_multimodal_model(
        pretrained_image_model_path=pretrained_img_path,
        freeze_backbone=True,
    )
    model = compile_multimodal_model(model, learning_rate=0.001)

    callbacks_stage1 = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    hist1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=8,
        class_weight=class_weights,
        callbacks=callbacks_stage1,
        verbose=1,
    )

    # 5. Stage 2: Joint End-to-End Fine-Tuning
    print("\n" + "-" * 70)
    print("STAGE 2: Joint Fine-Tuning (Top 30 Backbone Layers Unfrozen)")
    print("-" * 70)

    model = unfreeze_multimodal_backbone(model, unfreeze_layers=30)
    model = compile_multimodal_model(model, learning_rate=0.0001)

    callbacks_stage2 = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(model_save_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    hist2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        class_weight=class_weights,
        callbacks=callbacks_stage2,
        verbose=1,
    )

    if not model_save_path.exists():
        model.save(str(model_save_path))
    print(f"\n[Best Checkpoint Saved]: {model_save_path}")

    # Plot training curves
    plot_training_curves(hist1.history, hist2.history, figures_dir / "multimodal_training_curves.png")

    # 6. SINGLE-SHOT TEST EVALUATION (N = 1,214)
    print("\n" + "=" * 70)
    print("SINGLE-SHOT TEST SET EVALUATION (N = 1,214 crops)")
    print("=" * 70)

    best_model = keras.models.load_model(str(model_save_path))

    # Evaluate predictions
    y_prob_list = []
    y_true_list = []

    for inputs_batch, labels_batch in test_ds:
        preds = best_model(inputs_batch, training=False).numpy()
        y_prob_list.append(preds)
        y_true_list.append(labels_batch.numpy())

    y_prob = np.concatenate(y_prob_list, axis=0)
    y_true_onehot = np.concatenate(y_true_list, axis=0)
    y_true = np.argmax(y_true_onehot, axis=1)
    y_pred = np.argmax(y_prob, axis=1)
    y_mature_probs = y_prob[:, 1]

    # Calculate test metrics
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro"))
    rec_macro = float(recall_score(y_true, y_pred, average="macro"))
    f1_macro = float(f1_score(y_true, y_pred, average="macro"))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted"))

    prec_mature = float(precision_score(y_true, y_pred, pos_label=1))
    rec_mature = float(recall_score(y_true, y_pred, pos_label=1))
    f1_mature = float(f1_score(y_true, y_pred, pos_label=1))

    prec_immature = float(precision_score(y_true, y_pred, pos_label=0))
    rec_immature = float(recall_score(y_true, y_pred, pos_label=0))
    f1_immature = float(f1_score(y_true, y_pred, pos_label=0))

    roc_auc = float(roc_auc_score(y_true, y_mature_probs))
    pr_auc = float(average_precision_score(y_true, y_mature_probs))
    brier = float(brier_score_loss(y_true, y_mature_probs))
    cm = confusion_matrix(y_true, y_pred).tolist()
    report_str = classification_report(y_true, y_pred, target_names=["Immature", "Mature"], digits=4)

    print("\n--- TEST SET CLASSIFICATION REPORT (MULTIMODAL) ---")
    print(report_str)
    print(f"Accuracy:          {acc:.4f} ({acc*100:.2f}%)")
    print(f"Balanced Accuracy: {bal_acc:.4f}")
    print(f"Macro F1:          {f1_macro:.4f}")
    print(f"Weighted F1:       {f1_weighted:.4f}")
    print(f"ROC-AUC:           {roc_auc:.4f}")
    print(f"PR-AUC:            {pr_auc:.4f}")
    print(f"Brier Score:       {brier:.4f}")
    print(f"Confusion Matrix:  {cm}")

    # Plot confusion matrix and ROC/PR curves
    plot_confusion_matrices(y_true, y_pred, figures_dir / "multimodal_confusion_matrix.png")
    plot_roc_pr_curves(y_true, y_mature_probs, figures_dir / "multimodal_pr_roc_curves.png")

    # 7. Diagnostic Breakdown
    # Cycle-wise
    cycle_breakdown = {}
    for c_name in ["Cycle_I", "Cycle_II"]:
        idx_c = (df_test["cultivation_cycle"] == c_name).values
        c_acc = float(accuracy_score(y_true[idx_c], y_pred[idx_c]))
        c_bal_acc = float(balanced_accuracy_score(y_true[idx_c], y_pred[idx_c]))
        c_f1 = float(f1_score(y_true[idx_c], y_pred[idx_c], average="macro"))
        c_auc = float(roc_auc_score(y_true[idx_c], y_mature_probs[idx_c]))
        cycle_breakdown[c_name] = {
            "sample_count": int(np.sum(idx_c)),
            "accuracy": c_acc,
            "balanced_accuracy": c_bal_acc,
            "macro_f1": c_f1,
            "roc_auc": c_auc,
        }
        print(f"\n  [{c_name} Test Subset (N={np.sum(idx_c)})]: Acc={c_acc:.4f}, Bal Acc={c_bal_acc:.4f}, Macro F1={c_f1:.4f}, AUC={c_auc:.4f}")

    # Mixed-frame vs Pure-frame
    frame_counts = df_test.groupby("parent_image_id")["target"].agg(
        has_mature=lambda x: (x == 1).any(),
        has_immature=lambda x: (x == 0).any(),
    )
    mixed_pids = set(frame_counts[frame_counts["has_mature"] & frame_counts["has_immature"]].index)
    idx_mixed = df_test["parent_image_id"].isin(mixed_pids).values
    idx_pure = ~idx_mixed

    mixed_acc = float(accuracy_score(y_true[idx_mixed], y_pred[idx_mixed]))
    mixed_bal_acc = float(balanced_accuracy_score(y_true[idx_mixed], y_pred[idx_mixed]))
    mixed_f1 = float(f1_score(y_true[idx_mixed], y_pred[idx_mixed], average="macro"))
    mixed_auc = float(roc_auc_score(y_true[idx_mixed], y_mature_probs[idx_mixed]))

    pure_acc = float(accuracy_score(y_true[idx_pure], y_pred[idx_pure]))
    pure_bal_acc = float(balanced_accuracy_score(y_true[idx_pure], y_pred[idx_pure]))
    pure_f1 = float(f1_score(y_true[idx_pure], y_pred[idx_pure], average="macro"))
    pure_auc = float(roc_auc_score(y_true[idx_pure], y_mature_probs[idx_pure]))

    frame_breakdown = {
        "mixed_frames": {
            "sample_count": int(np.sum(idx_mixed)),
            "accuracy": mixed_acc,
            "balanced_accuracy": mixed_bal_acc,
            "macro_f1": mixed_f1,
            "roc_auc": mixed_auc,
        },
        "pure_frames": {
            "sample_count": int(np.sum(idx_pure)),
            "accuracy": pure_acc,
            "balanced_accuracy": pure_bal_acc,
            "macro_f1": pure_f1,
            "roc_auc": pure_auc,
        },
    }
    print(f"\n  [Mixed Frames (N={np.sum(idx_mixed)})]: Acc={mixed_acc:.4f}, Macro F1={mixed_f1:.4f}, AUC={mixed_auc:.4f}")
    print(f"  [Pure Frames  (N={np.sum(idx_pure)})]: Acc={pure_acc:.4f}, Macro F1={pure_f1:.4f}, AUC={pure_auc:.4f}")

    # 8. Load Image-Only and Environment-Only benchmarks for side-by-side comparison
    img_history_path = project_root / "reports" / "image_training_history.json"
    env_history_path = project_root / "reports" / "environment_training_history.json"

    with open(img_history_path, "r") as f:
        img_metrics = json.load(f)["test_metrics"]
    with open(env_history_path, "r") as f:
        env_metrics = json.load(f)["test_metrics"]

    # Generate 3-model comparison plot
    mm_test_metrics = {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": f1_macro,
        "roc_auc": roc_auc,
    }
    plot_three_model_comparison(
        env_metrics,
        img_metrics,
        mm_test_metrics,
        figures_dir / "three_model_comparison_bar.png",
    )

    # 9. Save full summary JSON
    summary = {
        "model_architecture": "Multimodal_MobileNetV3_Small_Environmental_MLP",
        "parameters": {
            "total_params": int(best_model.count_params()),
            "trainable_params": int(np.sum([np.prod(v.shape) for v in best_model.trainable_weights])),
            "input_shapes": {
                "image_input": [224, 224, 3],
                "environment_input": [11],
            },
            "batch_size": batch_size,
            "seed": 42,
        },
        "stage1_history": {k: [float(v) for v in vals] for k, vals in hist1.history.items()},
        "stage2_history": {k: [float(v) for v in vals] for k, vals in hist2.history.items()},
        "test_metrics": {
            "test_sample_count": len(y_true),
            "test_mature_count": int(np.sum(y_true == 1)),
            "test_immature_count": int(np.sum(y_true == 0)),
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "macro_precision": prec_macro,
            "macro_recall": rec_macro,
            "macro_f1": f1_macro,
            "weighted_f1": f1_weighted,
            "immature_metrics": {
                "precision": prec_immature,
                "recall": rec_immature,
                "f1_score": f1_immature,
            },
            "mature_metrics": {
                "precision": prec_mature,
                "recall": rec_mature,
                "f1_score": f1_mature,
            },
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "brier_score": brier,
            "confusion_matrix": cm,
            "classification_report": report_str,
        },
        "three_model_comparison": {
            "environment_only": {
                "accuracy": env_metrics["accuracy"],
                "balanced_accuracy": env_metrics["balanced_accuracy"],
                "macro_f1": env_metrics["macro_f1"],
                "weighted_f1": env_metrics["weighted_f1"],
                "roc_auc": env_metrics["roc_auc"],
                "pr_auc": env_metrics["pr_auc"],
                "brier_score": env_metrics["brier_score"],
            },
            "image_only": {
                "accuracy": img_metrics["accuracy"],
                "balanced_accuracy": img_metrics["balanced_accuracy"],
                "macro_f1": img_metrics["macro_f1"],
                "weighted_f1": img_metrics["weighted_f1"],
                "roc_auc": img_metrics["roc_auc"],
                "pr_auc": img_metrics["pr_auc"],
                "brier_score": img_metrics["brier_score"],
            },
            "multimodal": {
                "accuracy": acc,
                "balanced_accuracy": bal_acc,
                "macro_f1": f1_macro,
                "weighted_f1": f1_weighted,
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "brier_score": brier,
            },
        },
        "cycle_breakdown": cycle_breakdown,
        "frame_breakdown": frame_breakdown,
    }

    with open(history_save_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[Multimodal Training History Saved]: {history_save_path}")

    return summary


if __name__ == "__main__":
    train_multimodal_classifier()
