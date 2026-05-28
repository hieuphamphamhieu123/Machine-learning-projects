"""
Linear SVM classifier with calibrated probability output for Vietnamese sentiment.
Uses CalibratedClassifierCV to add probability estimates to LinearSVC.
"""

import logging
import time
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV
from sklearn.svm import LinearSVC

logger = logging.getLogger(__name__)

_RESULTS_DIR = Path(__file__).parent.parent.parent / "results"


class SVMClassifier:
    """LinearSVC wrapped with probability calibration for 3-class sentiment.

    LinearSVC is substantially faster than kernel SVC for high-dimensional
    TF-IDF feature spaces. CalibratedClassifierCV (isotonic regression)
    converts the margin scores into proper probability estimates.
    """

    def __init__(self):
        """Initialize the SVM classifier."""
        self.model: Optional[CalibratedClassifierCV] = None
        self.best_C: float = 1.0
        self.train_time: float = 0.0
        self.cv_score: float = 0.0
        _RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    def fit(self, X_train, y_train) -> None:
        """Fit with grid search over regularization strength C.

        Inner 5-fold CV selects the best C; the final model is then
        wrapped with CalibratedClassifierCV trained on the full training set.

        Args:
            X_train: Sparse TF-IDF training matrix.
            y_train: Integer class label array.
        """
        logger.info("Grid-searching SVM (C in [0.01, 0.1, 1.0, 10.0])…")
        t0 = time.time()

        # Step 1: Grid search on raw LinearSVC to find best C
        param_grid = {"C": [0.01, 0.1, 1.0, 10.0]}
        base = LinearSVC(max_iter=2000, class_weight="balanced", dual=True)
        gs = GridSearchCV(
            base,
            param_grid,
            cv=5,
            scoring="f1_macro",
            n_jobs=-1,
            verbose=0,
        )
        gs.fit(X_train, y_train)

        self.best_C = gs.best_params_["C"]
        self.cv_score = gs.best_score_
        logger.info(
            "SVM — best_C=%.2f, CV_f1_macro=%.4f",
            self.best_C,
            self.cv_score,
        )

        # Step 2: Wrap best LinearSVC with probability calibration
        best_svc = LinearSVC(
            C=self.best_C,
            max_iter=2000,
            class_weight="balanced",
            dual=True,
        )
        self.model = CalibratedClassifierCV(best_svc, cv=5, method="isotonic")
        self.model.fit(X_train, y_train)
        self.train_time = time.time() - t0

        logger.info("SVM calibrated model trained in %.1fs", self.train_time)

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
        """Return class probability estimates via isotonic calibration.

        Args:
            X: Sparse TF-IDF feature matrix.

        Returns:
            2-D array of shape (n_samples, n_classes).

        Raises:
            RuntimeError: If the model has not been trained.
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        return self.model.predict_proba(X)

    def save(self) -> None:
        """Persist the trained model to disk."""
        path = _RESULTS_DIR / "svm_model.pkl"
        try:
            joblib.dump(self, path)
            logger.info("SVM model saved to %s", path)
        except OSError as e:
            logger.error("Failed to save SVM model: %s", e)

    @classmethod
    def load(cls) -> "SVMClassifier":
        """Load a previously saved SVM classifier from disk.

        Returns:
            Loaded SVMClassifier instance.

        Raises:
            FileNotFoundError: If the saved model file does not exist.
        """
        path = _RESULTS_DIR / "svm_model.pkl"
        try:
            instance = joblib.load(path)
            logger.info("SVM model loaded from %s", path)
            return instance
        except FileNotFoundError:
            logger.error("SVM model not found at %s", path)
            raise
