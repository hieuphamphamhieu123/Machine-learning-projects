"""
Complement Naive Bayes classifier for Vietnamese social media sentiment analysis.
ComplementNB handles class imbalance better than MultinomialNB for text tasks.
"""

import logging
import time
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from sklearn.naive_bayes import ComplementNB
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)

_RESULTS_DIR = Path(__file__).parent.parent.parent / "results"


class NaiveBayesClassifier:
    """Complement Naive Bayes classifier with automatic hyperparameter search.

    Uses TF-IDF features and performs grid search over smoothing parameter alpha.
    Implements save/load for trained model persistence.
    """

    def __init__(self):
        """Initialize classifier with default hyperparameters."""
        self.model: Optional[ComplementNB] = None
        self.best_alpha: float = 1.0
        self.train_time: float = 0.0
        self.cv_score: float = 0.0
        _RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    def fit(self, X_train, y_train) -> None:
        """Fit the classifier with grid search over alpha values.

        Performs 5-fold stratified cross-validation to select the best
        smoothing parameter. The best model is retained for inference.

        Args:
            X_train: Sparse TF-IDF matrix of training samples.
            y_train: Integer class labels for training samples.
        """
        logger.info("Grid-searching Naive Bayes (alpha in [0.1, 0.5, 1.0, 2.0])…")
        t0 = time.time()

        param_grid = {"alpha": [0.1, 0.5, 1.0, 2.0]}
        base = ComplementNB()
        gs = GridSearchCV(
            base,
            param_grid,
            cv=5,
            scoring="f1_macro",
            n_jobs=-1,
            verbose=0,
        )
        gs.fit(X_train, y_train)

        self.best_alpha = gs.best_params_["alpha"]
        self.cv_score = gs.best_score_
        self.model = gs.best_estimator_
        self.train_time = time.time() - t0

        logger.info(
            "Naive Bayes — best_alpha=%.2f, CV_f1_macro=%.4f, time=%.1fs",
            self.best_alpha,
            self.cv_score,
            self.train_time,
        )

    def predict(self, X) -> np.ndarray:
        """Predict class labels for samples.

        Args:
            X: Sparse TF-IDF feature matrix.

        Returns:
            Array of integer predicted class labels.

        Raises:
            RuntimeError: If the model has not been trained.
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        return self.model.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        """Return class probability estimates.

        Args:
            X: Sparse TF-IDF feature matrix.

        Returns:
            2-D array of shape (n_samples, n_classes) with probabilities.

        Raises:
            RuntimeError: If the model has not been trained.
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        return self.model.predict_proba(X)

    def save(self) -> None:
        """Persist the trained model to disk."""
        path = _RESULTS_DIR / "naive_bayes.pkl"
        try:
            joblib.dump(self, path)
            logger.info("Naive Bayes model saved to %s", path)
        except OSError as e:
            logger.error("Failed to save Naive Bayes model: %s", e)

    @classmethod
    def load(cls) -> "NaiveBayesClassifier":
        """Load a previously saved classifier from disk.

        Returns:
            Loaded NaiveBayesClassifier instance.

        Raises:
            FileNotFoundError: If the saved model file does not exist.
        """
        path = _RESULTS_DIR / "naive_bayes.pkl"
        try:
            instance = joblib.load(path)
            logger.info("Naive Bayes model loaded from %s", path)
            return instance
        except FileNotFoundError:
            logger.error("Naive Bayes model not found at %s", path)
            raise
