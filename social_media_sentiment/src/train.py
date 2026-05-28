"""
Unified training entry point for Vietnamese social media sentiment analysis.

Usage:
    python src/train.py --models all
    python src/train.py --models nb svm
    python src/train.py --models bilstm --epochs 15
    python src/train.py --evaluate-only
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocess import SocialMediaTextProcessor
from src.feature_extraction import FeatureExtractor, LABEL_TO_INT
from src.evaluate import (
    evaluate_model,
    generate_wordclouds,
    plot_model_comparison,
    save_comparison_csv,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train")

_PROJECT_ROOT = Path(__file__).parent.parent
_DATA_DIR = _PROJECT_ROOT / "data"
_PROCESSED_PATH = _DATA_DIR / "processed" / "processed_data.csv"
_RAW_PATH = _DATA_DIR / "social_media_raw.csv"
_RESULTS_DIR = _PROJECT_ROOT / "results"


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_raw_data() -> pd.DataFrame:
    """Load real Facebook sentiment data, downloading from HuggingFace if needed.

    Returns:
        DataFrame with at least columns: text, label.
    """
    if _RAW_PATH.exists():
        logger.info("Loading raw data from %s", _RAW_PATH)
        try:
            df = pd.read_csv(_RAW_PATH, encoding="utf-8-sig")
            logger.info("Loaded %d samples from %s", len(df), _RAW_PATH.name)
            return df
        except OSError as e:
            logger.warning("Failed to read %s (%s); re-downloading.", _RAW_PATH, e)

    logger.info("Downloading dataset from HuggingFace (minhtoan/vietnamese-comment-sentiment)…")
    try:
        from data.fetch_data import fetch_and_save  # type: ignore
        fetch_and_save()
        df = pd.read_csv(_RAW_PATH, encoding="utf-8-sig")
        logger.info("Downloaded and loaded %d samples.", len(df))
        return df
    except Exception as exc:
        logger.critical("Cannot load dataset: %s", exc)
        sys.exit(1)


def load_or_preprocess(force: bool = False) -> pd.DataFrame:
    """Load processed data if available, otherwise run preprocessing.

    Args:
        force: If True, re-run preprocessing even if processed file exists.

    Returns:
        Processed DataFrame.
    """
    if not force and _PROCESSED_PATH.exists():
        logger.info("Loading pre-processed data from %s", _PROCESSED_PATH)
        try:
            return pd.read_csv(_PROCESSED_PATH, encoding="utf-8-sig")
        except OSError as e:
            logger.warning("Failed to read processed file (%s); re-processing.", e)

    raw_df = load_raw_data()
    processor = SocialMediaTextProcessor()
    processed_df = processor.process_dataframe(raw_df)
    return processed_df


def split_data(df: pd.DataFrame):
    """Stratified 70/15/15 train/val/test split.

    Args:
        df: Processed DataFrame with cleaned_text and label columns.

    Returns:
        Tuple (X_train, X_val, X_test, y_train, y_val, y_test).
    """
    df = df.dropna(subset=["cleaned_text", "label"])
    df = df[df["cleaned_text"].str.strip().astype(bool)]

    X = df["cleaned_text"]
    y_str = df["label"]
    y = np.array([LABEL_TO_INT.get(lbl, 2) for lbl in y_str])

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )
    val_ratio = 0.15 / 0.85
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_ratio, stratify=y_train_val, random_state=42
    )

    logger.info(
        "Split — train=%d, val=%d, test=%d", len(X_train), len(X_val), len(X_test)
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# ---------------------------------------------------------------------------
# Model training functions
# ---------------------------------------------------------------------------

def train_naive_bayes(X_train, y_train, X_test, y_test, extractor: FeatureExtractor) -> dict:
    """Train and evaluate the Naive Bayes classifier.

    Args:
        X_train, y_train: Training features and labels.
        X_test, y_test: Test features and labels.
        extractor: Fitted FeatureExtractor.

    Returns:
        Evaluation record dict for comparison table.
    """
    from src.models.naive_bayes import NaiveBayesClassifier

    X_tr_tfidf = extractor.transform_tfidf(X_train)
    X_te_tfidf = extractor.transform_tfidf(X_test)

    clf = NaiveBayesClassifier()
    clf.fit(X_tr_tfidf, y_train)
    clf.save()

    y_pred = clf.predict(X_te_tfidf)
    y_proba = clf.predict_proba(X_te_tfidf)
    record = evaluate_model("naive_bayes", y_test, y_pred, y_proba, clf.train_time)
    return record


def train_svm(X_train, y_train, X_test, y_test, extractor: FeatureExtractor) -> dict:
    """Train and evaluate the SVM classifier.

    Args:
        X_train, y_train: Training features and labels.
        X_test, y_test: Test features and labels.
        extractor: Fitted FeatureExtractor.

    Returns:
        Evaluation record dict for comparison table.
    """
    from src.models.svm_model import SVMClassifier

    X_tr_tfidf = extractor.transform_tfidf(X_train)
    X_te_tfidf = extractor.transform_tfidf(X_test)

    clf = SVMClassifier()
    clf.fit(X_tr_tfidf, y_train)
    clf.save()

    y_pred = clf.predict(X_te_tfidf)
    y_proba = clf.predict_proba(X_te_tfidf)
    record = evaluate_model("svm", y_test, y_pred, y_proba, clf.train_time)
    return record


def train_bilstm(
    X_train, y_train, X_val, y_val, X_test, y_test,
    extractor: FeatureExtractor,
    epochs: int = 20,
) -> dict:
    """Train and evaluate the BiLSTM model.

    Args:
        X_train, y_train: Training texts and labels.
        X_val, y_val: Validation texts and labels.
        X_test, y_test: Test texts and labels.
        extractor: Fitted FeatureExtractor with Word2Vec model.
        epochs: Maximum training epochs.

    Returns:
        Evaluation record dict for comparison table.
    """
    from src.models.bilstm_model import BiLSTMTrainer

    all_texts = pd.concat([X_train, X_val, X_test])
    vocab, embed_matrix = extractor.build_vocab(all_texts)

    trainer = BiLSTMTrainer(
        vocab=vocab,
        embed_matrix=embed_matrix,
        num_classes=3,
        max_epochs=epochs,
    )
    trainer.fit(X_train.tolist(), y_train.tolist(), X_val.tolist(), y_val.tolist())
    trainer.save()

    y_pred = trainer.predict(X_test.tolist())
    y_proba = trainer.predict_proba(X_test.tolist())
    record = evaluate_model("bilstm", y_test, y_pred, y_proba, trainer.train_time)
    return record


# ---------------------------------------------------------------------------
# Evaluate-only mode
# ---------------------------------------------------------------------------

def evaluate_only() -> None:
    """Load saved models and re-evaluate on the test set."""
    from src.models.naive_bayes import NaiveBayesClassifier
    from src.models.svm_model import SVMClassifier
    from src.models.bilstm_model import BiLSTMTrainer

    df = load_or_preprocess()
    _, _, X_test, _, _, y_test = split_data(df)

    extractor = FeatureExtractor()
    extractor.load_tfidf()
    extractor.load_word2vec()

    records = []
    model_loaders = {
        "naive_bayes": (NaiveBayesClassifier.load, "tfidf"),
        "svm": (SVMClassifier.load, "tfidf"),
    }

    for name, (loader, feat_type) in model_loaders.items():
        try:
            clf = loader()
            X_te = extractor.transform_tfidf(X_test)
            y_pred = clf.predict(X_te)
            y_proba = clf.predict_proba(X_te)
            record = evaluate_model(name, y_test, y_pred, y_proba, clf.train_time)
            records.append(record)
        except FileNotFoundError:
            logger.warning("%s model not found, skipping.", name)

    try:
        trainer = BiLSTMTrainer.load()
        y_pred = trainer.predict(X_test.tolist())
        y_proba = trainer.predict_proba(X_test.tolist())
        record = evaluate_model("bilstm", y_test, y_pred, y_proba, trainer.train_time)
        records.append(record)
    except FileNotFoundError:
        logger.warning("BiLSTM model not found, skipping.")

    if records:
        comp_df = save_comparison_csv(records)
        plot_model_comparison(comp_df)
        _print_comparison(comp_df)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _print_comparison(df: pd.DataFrame) -> None:
    """Print comparison table to stdout with tabulate."""
    import sys, io

    def _safe_print(s: str) -> None:
        try:
            print(s)
        except UnicodeEncodeError:
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
            print(s)

    try:
        from tabulate import tabulate
        _safe_print("\n" + tabulate(df, headers="keys", tablefmt="rounded_outline", showindex=False))
    except ImportError:
        _safe_print("\n" + df.to_string(index=False))


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Train Vietnamese social media sentiment models."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["all", "nb", "svm", "bilstm"],
        default=["all"],
        help="Models to train: all | nb | svm | bilstm",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Max epochs for BiLSTM training (default: 20)",
    )
    parser.add_argument(
        "--force-preprocess",
        action="store_true",
        help="Re-run preprocessing even if processed data already exists",
    )
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Skip training; just evaluate previously saved models",
    )
    return parser.parse_args()


def main() -> None:
    """Main training pipeline entry point."""
    args = parse_args()

    if args.evaluate_only:
        evaluate_only()
        return

    selected = args.models
    run_all = "all" in selected
    run_nb = run_all or "nb" in selected
    run_svm = run_all or "svm" in selected
    run_bilstm = run_all or "bilstm" in selected

    # --- Preprocessing ---
    df = load_or_preprocess(force=args.force_preprocess)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    # --- Feature extraction ---
    extractor = FeatureExtractor()
    all_train_texts = pd.concat([X_train, X_val])
    extractor.fit_tfidf(all_train_texts)
    extractor.fit_word2vec(pd.concat([X_train, X_val, X_test]))

    records = []

    if run_nb:
        logger.info("=== Training Naive Bayes ===")
        record = train_naive_bayes(X_train, y_train, X_test, y_test, extractor)
        records.append(record)

    if run_svm:
        logger.info("=== Training SVM ===")
        record = train_svm(X_train, y_train, X_test, y_test, extractor)
        records.append(record)

    if run_bilstm:
        logger.info("=== Training BiLSTM ===")
        record = train_bilstm(
            X_train, y_train, X_val, y_val, X_test, y_test, extractor, epochs=args.epochs
        )
        records.append(record)

    # --- Word clouds on full processed dataset ---
    logger.info("Generating word clouds…")
    generate_wordclouds(df)

    # --- Comparison ---
    if records:
        comp_df = save_comparison_csv(records)
        plot_model_comparison(comp_df)
        _print_comparison(comp_df)
        logger.info("Training complete. Results saved to %s", _RESULTS_DIR)
    else:
        logger.warning("No models were trained.")


if __name__ == "__main__":
    main()
