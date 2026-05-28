"""
Feature extraction for Vietnamese sentiment analysis.
Provides TF-IDF vectors (for classical ML) and Word2Vec embeddings (for BiLSTM).
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

_RESULTS_DIR = Path(__file__).parent.parent / "results"

LABEL_TO_INT = {"Tích cực": 0, "Tiêu cực": 1, "Trung lập": 2}
INT_TO_LABEL = {v: k for k, v in LABEL_TO_INT.items()}


class FeatureExtractor:
    """Builds TF-IDF and Word2Vec representations from preprocessed text.

    TF-IDF is used as input to Naive Bayes and SVM classifiers.
    Word2Vec sentence embeddings are used as input to the BiLSTM model.
    """

    def __init__(self, max_features: int = 15000, w2v_dim: int = 150):
        """Initialize extractor with configurable vocabulary and embedding sizes.

        Args:
            max_features: Maximum TF-IDF vocabulary size.
            w2v_dim: Word2Vec embedding dimensionality.
        """
        self.max_features = max_features
        self.w2v_dim = w2v_dim

        self.tfidf: Optional[TfidfVectorizer] = None
        self.w2v_model: Optional[Word2Vec] = None
        self.label_encoder = LabelEncoder()
        self._word_to_tfidf: dict = {}

        _RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Label encoding
    # ------------------------------------------------------------------

    def encode_labels(self, labels: pd.Series) -> np.ndarray:
        """Map Vietnamese sentiment labels to integer class indices.

        Args:
            labels: Series of label strings.

        Returns:
            Integer NumPy array of encoded labels.
        """
        return np.array([LABEL_TO_INT.get(lbl, 2) for lbl in labels])

    def decode_labels(self, indices: np.ndarray) -> list:
        """Convert integer indices back to Vietnamese label strings.

        Args:
            indices: Array of integer class indices.

        Returns:
            List of Vietnamese label strings.
        """
        return [INT_TO_LABEL.get(int(i), "Trung lập") for i in indices]

    # ------------------------------------------------------------------
    # TF-IDF
    # ------------------------------------------------------------------

    def fit_tfidf(self, texts: pd.Series) -> None:
        """Fit TF-IDF vectorizer on the training corpus.

        Uses sublinear TF scaling and character + word n-grams up to trigrams.

        Args:
            texts: Training text series (preprocessed, space-joined tokens).
        """
        logger.info("Fitting TF-IDF (max_features=%d)…", self.max_features)
        self.tfidf = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 3),
            sublinear_tf=True,
            min_df=2,
            analyzer="word",
        )
        self.tfidf.fit(texts.fillna(""))

        # Build per-word TF-IDF IDF weight dict for W2V sentence weighting
        vocab = self.tfidf.vocabulary_
        idf = self.tfidf.idf_
        self._word_to_tfidf = {word: idf[idx] for word, idx in vocab.items()}

        tfidf_path = _RESULTS_DIR / "tfidf_vectorizer.pkl"
        try:
            joblib.dump(self.tfidf, tfidf_path)
            logger.info("TF-IDF vectorizer saved to %s", tfidf_path)
        except OSError as e:
            logger.error("Failed to save TF-IDF vectorizer: %s", e)

    def transform_tfidf(self, texts: pd.Series):
        """Transform texts to TF-IDF sparse matrix.

        Args:
            texts: Text series to transform.

        Returns:
            Sparse TF-IDF feature matrix.

        Raises:
            RuntimeError: If TF-IDF vectorizer has not been fitted yet.
        """
        if self.tfidf is None:
            raise RuntimeError("TF-IDF vectorizer not fitted. Call fit_tfidf() first.")
        return self.tfidf.transform(texts.fillna(""))

    def load_tfidf(self) -> None:
        """Load a previously saved TF-IDF vectorizer from disk."""
        tfidf_path = _RESULTS_DIR / "tfidf_vectorizer.pkl"
        try:
            self.tfidf = joblib.load(tfidf_path)
            vocab = self.tfidf.vocabulary_
            idf = self.tfidf.idf_
            self._word_to_tfidf = {word: idf[idx] for word, idx in vocab.items()}
            logger.info("TF-IDF vectorizer loaded from %s", tfidf_path)
        except FileNotFoundError:
            logger.error("TF-IDF vectorizer not found at %s", tfidf_path)
            raise

    # ------------------------------------------------------------------
    # Word2Vec
    # ------------------------------------------------------------------

    def _tokenize_series(self, texts: pd.Series) -> list:
        """Convert Series of space-joined text to list of token lists.

        Args:
            texts: Series of preprocessed text strings.

        Returns:
            List of token lists suitable for gensim training.
        """
        return [str(t).split() for t in texts.fillna("")]

    def fit_word2vec(self, texts: pd.Series) -> None:
        """Train Word2Vec on the full corpus.

        Uses skip-gram (sg=1) with a context window of 5 and
        150-dimensional embeddings.

        Args:
            texts: Full corpus text series.
        """
        logger.info("Training Word2Vec (dim=%d)…", self.w2v_dim)
        sentences = self._tokenize_series(texts)
        self.w2v_model = Word2Vec(
            sentences=sentences,
            vector_size=self.w2v_dim,
            window=5,
            min_count=1,
            workers=4,
            sg=1,
            epochs=10,
        )
        w2v_path = _RESULTS_DIR / "word2vec.model"
        try:
            self.w2v_model.save(str(w2v_path))
            logger.info("Word2Vec model saved to %s", w2v_path)
        except OSError as e:
            logger.error("Failed to save Word2Vec model: %s", e)

    def sentence_vector(self, text: str) -> np.ndarray:
        """Compute a TF-IDF-weighted average Word2Vec sentence vector.

        Words absent from the W2V vocabulary are skipped; IDF weights
        from the fitted TF-IDF vectorizer are used as importance weights.

        Args:
            text: Preprocessed, space-joined token string.

        Returns:
            1-D NumPy array of length w2v_dim; zero vector if no words match.
        """
        if self.w2v_model is None:
            raise RuntimeError("Word2Vec model not fitted. Call fit_word2vec() first.")

        tokens = str(text).split()
        vectors, weights = [], []
        for token in tokens:
            if token in self.w2v_model.wv:
                vec = self.w2v_model.wv[token]
                weight = self._word_to_tfidf.get(token, 1.0)
                vectors.append(vec)
                weights.append(weight)

        if not vectors:
            return np.zeros(self.w2v_dim, dtype=np.float32)

        weights = np.array(weights, dtype=np.float32)
        weights /= weights.sum() + 1e-9
        return np.average(vectors, axis=0, weights=weights).astype(np.float32)

    def transform_w2v(self, texts: pd.Series) -> np.ndarray:
        """Compute sentence vectors for a Series of texts.

        Args:
            texts: Text series to transform.

        Returns:
            2-D NumPy array of shape (n_samples, w2v_dim).
        """
        return np.vstack([self.sentence_vector(t) for t in texts])

    def load_word2vec(self) -> None:
        """Load a previously saved Word2Vec model from disk."""
        w2v_path = _RESULTS_DIR / "word2vec.model"
        try:
            self.w2v_model = Word2Vec.load(str(w2v_path))
            logger.info("Word2Vec model loaded from %s", w2v_path)
        except FileNotFoundError:
            logger.error("Word2Vec model not found at %s", w2v_path)
            raise

    # ------------------------------------------------------------------
    # Vocabulary helpers (for BiLSTM)
    # ------------------------------------------------------------------

    def build_vocab(self, texts: pd.Series) -> Tuple[dict, np.ndarray]:
        """Build token vocabulary and embedding matrix from Word2Vec.

        The embedding matrix rows correspond to token indices; index 0
        is reserved for padding, index 1 for unknown tokens.

        Args:
            texts: Full corpus text series.

        Returns:
            Tuple of (vocab dict mapping token → int, embedding matrix).
        """
        if self.w2v_model is None:
            raise RuntimeError("Word2Vec model not fitted. Call fit_word2vec() first.")

        vocab = {"<PAD>": 0, "<UNK>": 1}
        for tokens in self._tokenize_series(texts):
            for token in tokens:
                if token not in vocab:
                    vocab[token] = len(vocab)

        dim = self.w2v_dim
        embed_matrix = np.zeros((len(vocab), dim), dtype=np.float32)
        for token, idx in vocab.items():
            if token in self.w2v_model.wv:
                embed_matrix[idx] = self.w2v_model.wv[token]
            else:
                embed_matrix[idx] = np.random.normal(scale=0.1, size=dim)

        embed_matrix[0] = 0.0  # PAD stays zero
        logger.info("Vocabulary size: %d", len(vocab))
        return vocab, embed_matrix
