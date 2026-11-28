"""
Training Pipeline for Image-Only Oyster Mushroom Maturity Prediction.

Implements two-phase transfer learning using MobileNetV3-Small:
Phase 1: Feature extractor frozen, classification head pre-trained.
Phase 2: Top backbone layers unfrozen for fine-tuning.
Strictly evaluates test set once after optimal validation model selection.
"""

import os
import sys
import json
import random
from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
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
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    roc_curve,
    precision_recall_curve,
)
import tensorflow as tf
import keras

from src.models.image_dataset import (
    load_split_dataframe,
    create_image_dataset,
    compute_class_weights,
    LABEL_MAP,
)
from src.models.image_model import (
    build_mobilenetv3_model,
    unfreeze_top_layers,
    compile_model,
)


def set_reproducibility_seed(seed: int = 42) -> None:
    """Set seeds for deterministic behavior across Python, NumPy, and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_config(config_path: str = "configs/image_model.json") -> Dict[str, Any]:
    """Load JSON or YAML training configuration."""
    path = Path(config_path)
    if not path.exists():
        # Fallback to json if yaml was passed
        alt_path = path.with_suffix(".json")
        if alt_path.exists():
            path = alt_path

    if path.suffix == ".json":
        with open(path, "r") as f:
            return json.load(f)
    try:
        import yaml
        with open(path, "r") as f:
            return yaml.safe_load(f)
    except ImportError:
        with open(path.with_suffix(".json"), "r") as f:
            return json.load(f)


def plot_training_curves(history_phase1: Dict, history_phase2: Dict, save_path: Path) -> None:
    """Plot and save loss and accuracy curves across Phase 1 and Phase 2."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Combine histories
    loss = history_phase1["loss"] + history_phase2["loss"]
    val_loss = history_phase1["val_loss"] + history_phase2["val_loss"]
    acc = history_phase1["accuracy"] + history_phase2["accuracy"]
    val_acc = history_phase1["val_accuracy"] + history_phase2["val_accuracy"]
    
    epochs = range(1, len(loss) + 1)
    phase1_end = len(history_phase1["loss"])

    # Loss plot
    ax1.plot(epochs, loss, "o-", label="Train Loss", color="#1f77b4", linewidth=2)
    ax1.plot(epochs, val_loss, "s--", label="Val Loss", color="#ff7f0e", linewidth=2)
    ax1.axvline(x=phase1_end + 0.5, color="gray", linestyle=":", label="Phase 2 Fine-Tuning")
    ax1.set_title("Training and Validation Loss", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Categorical Crossentropy", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", framealpha=0.9)

    # Accuracy plot
    ax2.plot(epochs, acc, "o-", label="Train Accuracy", color="#2ca02c", linewidth=2)
    ax2.plot(epochs, val_acc, "s--", label="Val Accuracy", color="#d62728", linewidth=2)
    ax2.axvline(x=phase1_end + 0.5, color="gray", linestyle=":", label="Phase 2 Fine-Tuning")
    ax2.set_title("Training and Validation Accuracy", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Accuracy", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="lower right", framealpha=0.9)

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
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=labels, yticklabels=labels, ax=ax1, annot_kws={"size": 14, "weight": "bold"}
    )
    ax1.set_title("Test Confusion Matrix (Raw Counts)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("True Maturity Label", fontsize=11)
    ax1.set_xlabel("Predicted Maturity Label", fontsize=11)

    sns.heatmap(
        cm_norm, annot=True, fmt=".2%", cmap="Blues", cbar=True,
        xticklabels=labels, yticklabels=labels, ax=ax2, annot_kws={"size": 14, "weight": "bold"}
    )
    ax2.set_title("Test Confusion Matrix (Normalized Recall)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("True Maturity Label", fontsize=11)
    ax2.set_xlabel("Predicted Maturity Label", fontsize=11)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_roc_pr_curves(y_true: np.ndarray, y_scores: np.ndarray, save_path: Path) -> None:
    """Plot ROC and Precision-Recall curves."""
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = roc_auc_score(y_true, y_scores)

    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    pr_auc = average_precision_score(y_true, y_scores)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # ROC Curve
    ax1.plot(fpr, tpr, color="#1f77b4", lw=2.5, label=f"ROC (AUC = {roc_auc:.4f})")
    ax1.plot([0, 1], [0, 1], color="gray", linestyle="--")
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax1.set_ylabel("True Positive Rate (Recall)", fontsize=11)
    ax1.set_title("Test ROC Curve — Mature Class", fontsize=12, fontweight="bold")
    ax1.legend(loc="lower right")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # PR Curve
    prevalence = np.mean(y_true)
    ax2.plot(recall, precision, color="#2ca02c", lw=2.5, label=f"PR (AUC = {pr_auc:.4f})")
    ax2.axhline(y=prevalence, color="gray", linestyle="--", label=f"Baseline ({prevalence:.2%})")
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel("Recall", fontsize=11)
    ax2.set_ylabel("Precision", fontsize=11)
    ax2.set_title("Test Precision-Recall Curve — Mature Class", fontsize=12, fontweight="bold")
    ax2.legend(loc="lower left")
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def train_image_classifier() -> Dict[str, Any]:
    """Execute end-to-end image model training and evaluation."""
    project_root = Path(__file__).resolve().parent.parent.parent
    config = load_config(str(project_root / "configs" / "image_model.yaml"))

    seed = config["training"]["seed"]
    set_reproducibility_seed(seed)

    print("=" * 70)
    print("STARTING IMAGE-ONLY OYSTER MUSHROOM MATURITY CLASSIFIER TRAINING")
    print(f"Architecture: MobileNetV3-Small | Target: Immature (0) vs Mature (1)")
    print(f"Random Seed: {seed} | Resolution: {config['model']['img_height']}x{config['model']['img_width']}")
    print("=" * 70)

    # 1. Load dataframes
    df_train = load_split_dataframe("train", project_root=project_root)
    df_val = load_split_dataframe("val", project_root=project_root)
    df_test = load_split_dataframe("test", project_root=project_root)

    print(f"\n[Data Splits Loaded]")
    print(f"  Train:      {len(df_train)} crops ({df_train['label_idx'].sum()} Mature, {len(df_train) - df_train['label_idx'].sum()} Immature)")
    print(f"  Validation: {len(df_val)} crops ({df_val['label_idx'].sum()} Mature, {len(df_val) - df_val['label_idx'].sum()} Immature)")
    print(f"  Test:       {len(df_test)} crops ({df_test['label_idx'].sum()} Mature, {len(df_test) - df_test['label_idx'].sum()} Immature)")

    class_weights = compute_class_weights(df_train)
    print(f"\n[Class Weights for Loss Balancing]: {class_weights}")

    batch_size = config["training"]["batch_size"]
    h = config["model"]["img_height"]
    w = config["model"]["img_width"]

    # 2. Build tf.data pipelines
    train_ds = create_image_dataset(df_train, batch_size=batch_size, img_height=h, img_width=w, is_training=True, shuffle=True, seed=seed)
    val_ds = create_image_dataset(df_val, batch_size=batch_size, img_height=h, img_width=w, is_training=False, shuffle=False)
    test_ds = create_image_dataset(df_test, batch_size=batch_size, img_height=h, img_width=w, is_training=False, shuffle=False)

    # Output paths
    model_save_path = project_root / config["paths"]["model_save_path"]
    model_save_path.parent.mkdir(parents=True, exist_ok=True)
    history_save_path = project_root / config["paths"]["history_save_path"]
    figures_dir = project_root / config["paths"]["figures_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 3. Phase 1: Train classification head with frozen backbone
    print("\n" + "-" * 70)
    print("PHASE 1: Pre-training Classification Head (Backbone Frozen)")
    print("-" * 70)
    model = build_mobilenetv3_model(
        input_shape=(h, w, 3),
        num_classes=config["model"]["num_classes"],
        dropout_rate=config["model"]["dropout_rate"],
        freeze_backbone=True,
    )
    model = compile_model(model, learning_rate=config["training"]["phase1"]["learning_rate"])

    callbacks_phase1 = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config["training"]["phase1"]["early_stopping_patience"],
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    hist1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config["training"]["phase1"]["epochs"],
        class_weight=class_weights if config["training"]["use_class_weights"] else None,
        callbacks=callbacks_phase1,
        verbose=1,
    )

    # 4. Phase 2: Fine-tuning top backbone layers
    print("\n" + "-" * 70)
    print(f"PHASE 2: Fine-Tuning Top {config['model']['unfreeze_layers']} Backbone Layers")
    print("-" * 70)
    model = unfreeze_top_layers(model, unfreeze_layers=config["model"]["unfreeze_layers"])
    model = compile_model(model, learning_rate=config["training"]["phase2"]["learning_rate"])

    callbacks_phase2 = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(model_save_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config["training"]["phase2"]["early_stopping_patience"],
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    hist2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config["training"]["phase2"]["epochs"],
        class_weight=class_weights if config["training"]["use_class_weights"] else None,
        callbacks=callbacks_phase2,
        verbose=1,
    )

    # Ensure best model is saved
    if not model_save_path.exists():
        model.save(str(model_save_path))
    print(f"\n[Checkpoint Saved]: {model_save_path}")

    # Plot training curves
    plot_training_curves(
        hist1.history,
        hist2.history,
        figures_dir / "image_model_training_curves.png",
    )
    print(f"[Curves Saved]: {figures_dir / 'image_model_training_curves.png'}")

    # 5. SINGLE-SHOT TEST EVALUATION
    print("\n" + "=" * 70)
    print("SINGLE-SHOT TEST SET EVALUATION (N = 1,214 crops)")
    print("=" * 70)
    best_model = keras.models.load_model(str(model_save_path))

    # Collect predictions
    y_true_list = []
    y_prob_list = []

    for img_batch, lbl_batch in test_ds:
        preds = best_model(img_batch, training=False).numpy()
        y_prob_list.append(preds)
        y_true_list.append(lbl_batch.numpy())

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

    print("\n--- TEST SET CLASSIFICATION REPORT ---")
    print(report_str)
    print(f"Accuracy:          {acc:.4f} ({acc*100:.2f}%)")
    print(f"Balanced Accuracy: {bal_acc:.4f}")
    print(f"Macro F1:          {f1_macro:.4f}")
    print(f"Weighted F1:       {f1_weighted:.4f}")
    print(f"ROC-AUC:           {roc_auc:.4f}")
    print(f"PR-AUC:            {pr_auc:.4f}")
    print(f"Brier Score:       {brier:.4f}")
    print(f"Confusion Matrix:  {cm}")

    # Generate evaluation figures
    plot_confusion_matrices(y_true, y_pred, figures_dir / "image_model_confusion_matrix.png")
    plot_roc_pr_curves(y_true, y_mature_probs, figures_dir / "image_model_pr_roc_curves.png")
    print(f"[Confusion Matrix Saved]: {figures_dir / 'image_model_confusion_matrix.png'}")
    print(f"[ROC & PR Curves Saved]:  {figures_dir / 'image_model_pr_roc_curves.png'}")

    # Save summary dictionary
    summary = {
        "model_architecture": "MobileNetV3-Small",
        "parameters": {
            "total_params": int(best_model.count_params()),
            "trainable_params": int(np.sum([np.prod(v.shape) for v in best_model.trainable_weights])),
            "input_resolution": [h, w, 3],
            "batch_size": batch_size,
            "seed": seed,
        },
        "phase1_history": {k: [float(v) for v in vals] for k, vals in hist1.history.items()},
        "phase2_history": {k: [float(v) for v in vals] for k, vals in hist2.history.items()},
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
    }

    with open(history_save_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[History & Test Metrics Saved]: {history_save_path}")

    return summary


if __name__ == "__main__":
    train_image_classifier()
