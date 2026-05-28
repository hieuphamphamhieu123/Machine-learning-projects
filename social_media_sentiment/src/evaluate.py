"""
Evaluation module: metrics, confusion matrices, ROC curves, word clouds,
and model comparison charts for the Vietnamese sentiment analysis system.
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from wordcloud import WordCloud

logger = logging.getLogger(__name__)

_RESULTS_DIR = Path(__file__).parent.parent / "results"
_CM_DIR = _RESULTS_DIR / "confusion_matrices"
_CHARTS_DIR = _RESULTS_DIR / "charts"

LABEL_NAMES = ["Tích cực", "Tiêu cực", "Trung lập"]
LABEL_COLORS = {"Tích cực": "#4CAF50", "Tiêu cực": "#F44336", "Trung lập": "#FFC107"}
MODEL_DISPLAY = {
    "naive_bayes": "Naive Bayes",
    "svm": "SVM",
    "bilstm": "BiLSTM",
}


def _ensure_dirs() -> None:
    """Create result output directories if they do not exist."""
    _CM_DIR.mkdir(parents=True, exist_ok=True)
    _CHARTS_DIR.mkdir(parents=True, exist_ok=True)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict:
    """Compute all evaluation metrics for a model's predictions.

    Args:
        y_true: Ground-truth integer class labels.
        y_pred: Predicted integer class labels.
        y_proba: Predicted class probabilities (n_samples, n_classes); used for MCC only.

    Returns:
        Dictionary with accuracy, macro/weighted precision/recall/F1, per-class F1, and MCC.
    """
    acc = accuracy_score(y_true, y_pred)
    prec_mac, rec_mac, f1_mac, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_wt, rec_wt, f1_wt, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    mcc = matthews_corrcoef(y_true, y_pred)

    # Per-class F1
    _, _, f1_per_class, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0, labels=[0, 1, 2]
    )

    metrics = {
        "accuracy": acc,
        "precision_macro": prec_mac,
        "recall_macro": rec_mac,
        "f1_macro": f1_mac,
        "precision_weighted": prec_wt,
        "recall_weighted": rec_wt,
        "f1_weighted": f1_wt,
        "mcc": mcc,
        "f1_tich_cuc": float(f1_per_class[0]) if len(f1_per_class) > 0 else 0.0,
        "f1_tieu_cuc": float(f1_per_class[1]) if len(f1_per_class) > 1 else 0.0,
        "f1_trung_lap": float(f1_per_class[2]) if len(f1_per_class) > 2 else 0.0,
    }
    return metrics


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
) -> Path:
    """Generate and save a seaborn confusion matrix heatmap.

    Args:
        y_true: Ground-truth integer class labels.
        y_pred: Predicted integer class labels.
        model_name: Short model identifier used in the output filename.

    Returns:
        Path to the saved PNG file.
    """
    _ensure_dirs()
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    cm_pct = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9) * 100

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm_pct,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        ax=ax,
        linewidths=0.5,
        cbar_kws={"label": "Tỷ lệ (%)"},
    )
    ax.set_xlabel("Nhãn dự đoán", fontsize=12)
    ax.set_ylabel("Nhãn thực tế", fontsize=12)
    display_name = MODEL_DISPLAY.get(model_name, model_name)
    ax.set_title(f"Ma trận nhầm lẫn — {display_name}", fontsize=14)
    plt.tight_layout()

    out_path = _CM_DIR / f"{model_name}_cm.png"
    try:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        logger.info("Confusion matrix saved to %s", out_path)
    except OSError as e:
        logger.error("Failed to save confusion matrix: %s", e)
    plt.close(fig)
    return out_path


def plot_roc_curves(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    model_name: str,
) -> Path:
    """Plot one-vs-rest ROC curves for all three sentiment classes.

    Args:
        y_true: Ground-truth integer class labels.
        y_proba: Probability matrix of shape (n_samples, 3).
        model_name: Short model identifier for the filename.

    Returns:
        Path to the saved PNG file.
    """
    _ensure_dirs()
    y_bin = label_binarize(y_true, classes=[0, 1, 2])
    colors = ["#4CAF50", "#F44336", "#FFC107"]

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, (label, color) in enumerate(zip(LABEL_NAMES, colors)):
        if y_proba.shape[1] <= i:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        try:
            auc = roc_auc_score(y_bin[:, i], y_proba[:, i])
        except ValueError:
            auc = float("nan")
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{label} (AUC={auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Tỷ lệ dương tính giả (FPR)", fontsize=11)
    ax.set_ylabel("Tỷ lệ dương tính thật (TPR)", fontsize=11)
    display_name = MODEL_DISPLAY.get(model_name, model_name)
    ax.set_title(f"Đường cong ROC — {display_name}", fontsize=13)
    ax.legend(loc="lower right")
    plt.tight_layout()

    out_path = _CHARTS_DIR / f"{model_name}_roc.png"
    try:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        logger.info("ROC curve saved to %s", out_path)
    except OSError as e:
        logger.error("Failed to save ROC curve: %s", e)
    plt.close(fig)
    return out_path


def plot_model_comparison(comparison_df: pd.DataFrame) -> Path:
    """Generate a grouped bar chart comparing F1 scores across models.

    Args:
        comparison_df: DataFrame with columns Model, F1_macro, F1_weighted.

    Returns:
        Path to the saved PNG file.
    """
    _ensure_dirs()
    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.arange(len(comparison_df))
    width = 0.35

    bars1 = ax.bar(
        x - width / 2,
        comparison_df["F1_macro"],
        width,
        label="F1 Macro",
        color="#2196F3",
        alpha=0.85,
    )
    bars2 = ax.bar(
        x + width / 2,
        comparison_df["F1_weighted"],
        width,
        label="F1 Weighted",
        color="#FF9800",
        alpha=0.85,
    )

    # Value labels on bars
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.005,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(comparison_df["Model"], fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("F1 Score", fontsize=12)
    ax.set_title("So sánh hiệu suất mô hình", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    out_path = _CHARTS_DIR / "model_comparison.png"
    try:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        logger.info("Model comparison chart saved to %s", out_path)
    except OSError as e:
        logger.error("Failed to save comparison chart: %s", e)
    plt.close(fig)
    return out_path


def generate_wordclouds(df: pd.DataFrame, text_col: str = "cleaned_text") -> None:
    """Generate and save word clouds for each sentiment class.

    Args:
        df: DataFrame with text_col and "label" columns.
        text_col: Column name containing preprocessed text.
    """
    _ensure_dirs()
    label_map = {"Tích cực": "positive", "Tiêu cực": "negative", "Trung lập": "neutral"}
    colormap_map = {
        "Tích cực": "Greens",
        "Tiêu cực": "Reds",
        "Trung lập": "YlOrBr",
    }

    for label_vi, label_en in label_map.items():
        subset = df[df["label"] == label_vi][text_col].dropna()
        if subset.empty:
            logger.warning("No samples for label '%s'; skipping word cloud.", label_vi)
            continue

        combined = " ".join(subset.astype(str))
        try:
            wc = WordCloud(
                width=800,
                height=400,
                background_color="white",
                colormap=colormap_map[label_vi],
                max_words=150,
                prefer_horizontal=0.8,
                font_path=None,  # Use default; Vietnamese may need a font path
            ).generate(combined)
        except ValueError as e:
            logger.warning("Word cloud generation failed for '%s': %s", label_vi, e)
            continue

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(f"Từ xuất hiện nhiều — {label_vi}", fontsize=14)
        plt.tight_layout()

        out_path = _CHARTS_DIR / f"wordcloud_{label_en}.png"
        try:
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            logger.info("Word cloud saved to %s", out_path)
        except OSError as e:
            logger.error("Failed to save word cloud: %s", e)
        plt.close(fig)


def save_comparison_csv(records: List[Dict]) -> pd.DataFrame:
    """Save model comparison metrics to a CSV file.

    Args:
        records: List of dicts, each with keys:
                 Model, Accuracy, F1_macro, F1_weighted, MCC, Train_time(s).

    Returns:
        DataFrame written to results/comparison.csv.
    """
    _ensure_dirs()
    df = pd.DataFrame(records)
    out_path = _RESULTS_DIR / "comparison.csv"
    try:
        df.to_csv(out_path, index=False, encoding="utf-8-sig")
        logger.info("Comparison table saved to %s", out_path)
    except OSError as e:
        logger.error("Failed to save comparison CSV: %s", e)
    return df


def evaluate_model(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    train_time: float,
) -> Dict:
    """Run full evaluation for one model: metrics + confusion matrix + ROC.

    Args:
        model_name: Short model key (e.g., "naive_bayes", "svm", "bilstm").
        y_true: Ground-truth integer labels.
        y_pred: Predicted integer labels.
        y_proba: Predicted probability matrix (n_samples, 3).
        train_time: Wall-clock training time in seconds.

    Returns:
        Metrics dictionary augmented with model name and train time.
    """
    logger.info("Evaluating model: %s", model_name)
    metrics = compute_metrics(y_true, y_pred, y_proba)

    plot_confusion_matrix(y_true, y_pred, model_name)
    plot_roc_curves(y_true, y_proba, model_name)

    display = MODEL_DISPLAY.get(model_name, model_name)
    logger.info(
        "%s — Accuracy=%.4f, F1_macro=%.4f, F1_weighted=%.4f, MCC=%.4f",
        display,
        metrics["accuracy"],
        metrics["f1_macro"],
        metrics["f1_weighted"],
        metrics["mcc"],
    )

    record = {
        "Model": display,
        "Accuracy": round(metrics["accuracy"], 4),
        "F1_macro": round(metrics["f1_macro"], 4),
        "F1_weighted": round(metrics["f1_weighted"], 4),
        "MCC": round(metrics["mcc"], 4),
        "Train_time(s)": round(train_time, 1),
    }
    return record
