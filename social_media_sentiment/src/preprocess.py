"""
Social media text preprocessing pipeline for Vietnamese sentiment analysis.
Handles emoji, teen code, repeated characters, and informal writing styles.
"""

import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

_LEXICON_DIR = Path(__file__).parent.parent / "data" / "lexicons"
_PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"


def _load_json(path: Path) -> dict:
    """Load a JSON file with error handling."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        logger.error("Lexicon file not found: %s", path)
        return {}
    except json.JSONDecodeError as e:
        logger.error("Invalid JSON in %s: %s", path, e)
        return {}


def _load_stopwords(path: Path) -> set:
    """Load Vietnamese stopwords list."""
    try:
        with open(path, encoding="utf-8") as f:
            return {line.strip() for line in f if line.strip()}
    except FileNotFoundError:
        logger.warning("Stopwords file not found: %s", path)
        return set()


# Sentiment-bearing words that must NOT be removed as stopwords
_SENTIMENT_WORDS = {
    "tốt", "xấu", "đẹp", "tệ", "tuyệt", "vời", "chất", "ngon",
    "hài", "lòng", "thất", "vọng", "yêu", "ghét", "vui", "buồn",
    "tức", "giận", "thoải", "mái", "hài_lòng", "thất_vọng",
    "xuất_sắc", "kém", "dở", "bình_thường", "ổn", "nhanh", "chậm",
    "lỗi", "hỏng", "bể", "xịn", "đỉnh", "chuẩn", "không", "chưa",
    "rất", "siêu", "quá", "cực", "hoàn_hảo", "tệ_hại",
}


class SocialMediaTextProcessor:
    """Full preprocessing pipeline for Vietnamese social media text.

    Handles emoji replacement, Unicode normalization, noise removal,
    teen code conversion, tokenization, and stopword filtering.
    """

    def __init__(self):
        self._emoji_map = _load_json(_LEXICON_DIR / "emoji_sentiment.json")
        self._teen_map = _load_json(_LEXICON_DIR / "teen_dict.json")
        self._stopwords = _load_stopwords(_LEXICON_DIR / "vietnamese_stopwords.txt")
        # Remove sentiment words from stopword set to preserve signal
        self._stopwords -= _SENTIMENT_WORDS
        self._tokenize_fn = self._build_tokenizer()
        logger.info(
            "Processor ready — emoji_map=%d, teen_map=%d, stopwords=%d",
            len(self._emoji_map),
            len(self._teen_map),
            len(self._stopwords),
        )

    # ------------------------------------------------------------------
    # Tokenizer bootstrap (underthesea → pyvi → whitespace fallback)
    # ------------------------------------------------------------------

    def _build_tokenizer(self):
        """Return the best available Vietnamese tokenizer function."""
        try:
            from underthesea import word_tokenize  # type: ignore

            logger.info("Using underthesea tokenizer")
            return lambda t: " ".join(word_tokenize(t, format="text").split())
        except ImportError:
            logger.warning("underthesea not found, trying pyvi")
        try:
            from pyvi import ViTokenizer  # type: ignore

            logger.info("Using pyvi tokenizer")
            return ViTokenizer.tokenize
        except ImportError:
            logger.warning("pyvi not found, using whitespace tokenizer")
            return lambda t: t

    # ------------------------------------------------------------------
    # Individual pipeline steps
    # ------------------------------------------------------------------

    def extract_emoji_sentiment(self, text: str) -> str:
        """Replace emoji characters with Vietnamese sentiment words.

        Must be called before any Unicode normalization or noise removal
        so that multi-codepoint emoji sequences are matched correctly.

        Args:
            text: Raw input text potentially containing emoji.

        Returns:
            Text with emoji replaced by sentiment words.
        """
        # Sort by length descending so compound emoji (❤️) match before their parts
        for emoji_char, sentiment_word in sorted(
            self._emoji_map.items(), key=lambda kv: len(kv[0]), reverse=True
        ):
            text = text.replace(emoji_char, f" {sentiment_word} ")
        return text

    def normalize_unicode(self, text: str) -> str:
        """Apply NFC normalization and lowercase the text.

        Args:
            text: Input text.

        Returns:
            NFC-normalized, lowercased text.
        """
        text = unicodedata.normalize("NFC", text)
        return text.lower()

    def remove_noise(self, text: str) -> str:
        """Remove URLs, mentions, hashtag symbols, HTML tags, and excessive punctuation.

        Mentions (@user) and hashtags (#tag) have their symbol stripped
        but the word itself is retained as it may carry context.

        Args:
            text: Input text.

        Returns:
            Cleaned text.
        """
        # URLs
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)
        # HTML tags
        text = re.sub(r"<[^>]+>", " ", text)
        # @mention — drop @ keep word
        text = re.sub(r"@(\w+)", r"\1", text)
        # #hashtag — drop # keep word (replace _ with space)
        text = re.sub(r"#(\w+)", lambda m: m.group(1).replace("_", " "), text)
        # Collapse consecutive punctuation (keep first occurrence)
        text = re.sub(r"([.!?,])\1+", r"\1", text)
        # Remove non-Vietnamese, non-ASCII, non-punctuation characters
        text = re.sub(r"[^\w\sÀ-ɏḀ-ỿ.,!?]", " ", text)
        return text

    def normalize_repeated_chars(self, text: str) -> str:
        """Collapse 3+ repeated characters down to a single occurrence.

        Examples:
            "đẹppppp" → "đẹp"
            "nhayyyyy" → "nhay"
            "okkkk"   → "ok"

        Args:
            text: Input text.

        Returns:
            Text with repeated chars collapsed.
        """
        # Match any Unicode letter or ASCII char repeated ≥ 3 times
        return re.sub(r"(.)\1{2,}", r"\1", text)

    def convert_teen_code(self, text: str) -> str:
        """Replace teen code tokens with their formal Vietnamese equivalents.

        Performs word-by-word replacement (case-insensitive).  Longer
        multi-word entries in the dictionary are matched before shorter
        single-word entries to avoid partial substitution.

        Args:
            text: Input text (already lowercased).

        Returns:
            Text with teen code replaced.
        """
        # Sort by token length descending (handles multi-word keys first)
        sorted_items = sorted(self._teen_map.items(), key=lambda kv: len(kv[0]), reverse=True)
        for teen, formal in sorted_items:
            pattern = r"(?<!\w)" + re.escape(teen.lower()) + r"(?!\w)"
            text = re.sub(pattern, formal, text, flags=re.IGNORECASE)
        return text

    def normalize_whitespace(self, text: str) -> str:
        """Strip leading/trailing whitespace and collapse internal runs.

        Args:
            text: Input text.

        Returns:
            Whitespace-normalized text.
        """
        return re.sub(r"\s+", " ", text).strip()

    def tokenize(self, text: str) -> str:
        """Tokenize Vietnamese text using the best available tokenizer.

        Falls back gracefully: underthesea → pyvi → whitespace split.

        Args:
            text: Pre-cleaned input text.

        Returns:
            Space-joined token string.
        """
        try:
            return self._tokenize_fn(text)
        except Exception as exc:
            logger.warning("Tokenizer error (%s); falling back to whitespace split", exc)
            return text

    def remove_stopwords(self, text: str) -> str:
        """Remove Vietnamese stopwords while preserving sentiment words.

        Args:
            text: Tokenized, space-separated text.

        Returns:
            Text with stopwords removed.
        """
        tokens = text.split()
        filtered = [t for t in tokens if t not in self._stopwords or t in _SENTIMENT_WORDS]
        return " ".join(filtered)

    # ------------------------------------------------------------------
    # Full pipeline
    # ------------------------------------------------------------------

    def process(self, text: str) -> str:
        """Run the complete preprocessing pipeline on a single text.

        Pipeline order:
            1. extract_emoji_sentiment  (must precede Unicode normalization)
            2. normalize_unicode
            3. remove_noise
            4. normalize_repeated_chars
            5. convert_teen_code
            6. normalize_whitespace
            7. tokenize
            8. remove_stopwords

        Args:
            text: Raw social media text.

        Returns:
            Preprocessed, tokenized text ready for feature extraction.
        """
        if not isinstance(text, str) or not text.strip():
            return ""
        text = self.extract_emoji_sentiment(text)
        text = self.normalize_unicode(text)
        text = self.remove_noise(text)
        text = self.normalize_repeated_chars(text)
        text = self.convert_teen_code(text)
        text = self.normalize_whitespace(text)
        text = self.tokenize(text)
        text = self.remove_stopwords(text)
        return text

    # ------------------------------------------------------------------
    # DataFrame-level processing
    # ------------------------------------------------------------------

    def process_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the full pipeline to every row in a DataFrame.

        Adds derived columns and logs aggregate statistics.
        Saves the result to data/processed/processed_data.csv.

        Args:
            df: DataFrame with at least a "text" column.
                Optional columns: "platform", "label", "timestamp".

        Returns:
            DataFrame augmented with: cleaned_text, token_count,
            has_emoji, original_length.
        """
        if "text" not in df.columns:
            raise ValueError("DataFrame must have a 'text' column")

        logger.info("Processing %d rows…", len(df))
        df = df.copy()

        # Detect emoji presence before preprocessing
        emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"
            "\U0001F300-\U0001F5FF"
            "\U0001F680-\U0001F6FF"
            "\U0001F1E0-\U0001F1FF"
            "\U00002700-\U000027BF"
            "\U0001F900-\U0001F9FF"
            "☀-⛿"
            "✀-➿"
            "]+",
            flags=re.UNICODE,
        )
        df["has_emoji"] = df["text"].apply(lambda t: bool(emoji_pattern.search(str(t))))
        df["original_length"] = df["text"].apply(lambda t: len(str(t).split()))

        # Detect teen code usage (at least one token matches teen dict)
        teen_keys = set(self._teen_map.keys())
        df["has_teen_code"] = df["text"].apply(
            lambda t: any(tok.lower() in teen_keys for tok in str(t).split())
        )

        df["cleaned_text"] = df["text"].apply(self.process)
        df["token_count"] = df["cleaned_text"].apply(lambda t: len(str(t).split()))

        # --- Stats ---
        avg_orig = df["original_length"].mean()
        avg_clean = df["token_count"].mean()
        emoji_pct = df["has_emoji"].mean() * 100
        teen_pct = df["has_teen_code"].mean() * 100
        logger.info(
            "Stats — avg_original_len=%.1f, avg_cleaned_len=%.1f, "
            "emoji_usage=%.1f%%, teen_code_usage=%.1f%%",
            avg_orig,
            avg_clean,
            emoji_pct,
            teen_pct,
        )

        _PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        out_path = _PROCESSED_DIR / "processed_data.csv"
        try:
            df.to_csv(out_path, index=False, encoding="utf-8-sig")
            logger.info("Processed data saved to %s", out_path)
        except OSError as e:
            logger.error("Failed to save processed data: %s", e)

        return df
