"""
Bidirectional LSTM with self-attention for Vietnamese social media sentiment.
Original PyTorch architecture — not derived from any reference implementation.
"""

import logging
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

logger = logging.getLogger(__name__)

_RESULTS_DIR = Path(__file__).parent.parent.parent / "results"
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SentimentDataset(Dataset):
    """Token-index padded dataset for the BiLSTM model.

    Args:
        texts: List of space-joined token strings.
        labels: Integer class labels (may be None for inference).
        vocab: Token → integer index mapping.
        max_len: Maximum sequence length (longer sequences are truncated).
    """

    def __init__(self, texts: list, labels: Optional[list], vocab: dict, max_len: int = 128):
        self.vocab = vocab
        self.max_len = max_len
        self.pad_idx = vocab.get("<PAD>", 0)
        self.unk_idx = vocab.get("<UNK>", 1)
        self.sequences = [self._encode(t) for t in texts]
        self.labels = labels

    def _encode(self, text: str) -> list:
        """Convert a text string to a padded/truncated index list."""
        tokens = str(text).split()[: self.max_len]
        indices = [self.vocab.get(tok, self.unk_idx) for tok in tokens]
        # Pad to max_len
        indices += [self.pad_idx] * (self.max_len - len(indices))
        return indices

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        seq = torch.tensor(self.sequences[idx], dtype=torch.long)
        if self.labels is not None:
            label = torch.tensor(self.labels[idx], dtype=torch.long)
            return seq, label
        return seq, torch.tensor(-1, dtype=torch.long)


# ---------------------------------------------------------------------------
# Model architecture
# ---------------------------------------------------------------------------

class DotProductAttention(nn.Module):
    """Scaled dot-product self-attention over LSTM hidden states.

    Computes a weighted sum of all timestep representations, where the
    weights are derived from a learned query vector.  This allows the
    model to focus on the most sentiment-relevant tokens regardless of
    their position in the sequence.
    """

    def __init__(self, hidden_size: int):
        """Initialize the attention layer.

        Args:
            hidden_size: Dimensionality of the LSTM output (2 × LSTM hidden
                         because the LSTM is bidirectional).
        """
        super().__init__()
        self.query = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, lstm_out: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute attended context vector.

        Args:
            lstm_out: LSTM output tensor of shape (batch, seq_len, hidden_size).
            mask: Boolean mask of shape (batch, seq_len); True marks padding.

        Returns:
            Context vector of shape (batch, hidden_size).
        """
        # scores: (batch, seq_len, 1)
        scores = self.query(lstm_out)
        scores = scores.squeeze(-1)  # (batch, seq_len)

        if mask is not None:
            # Set padding positions to -inf so they become 0 after softmax
            scores = scores.masked_fill(mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)  # (batch, seq_len)
        # Weighted sum over time steps
        context = torch.bmm(weights.unsqueeze(1), lstm_out).squeeze(1)  # (batch, hidden)
        return context


class SocialMediaBiLSTM(nn.Module):
    """Bidirectional LSTM with self-attention for 3-class sentiment classification.

    Architecture:
        Embedding → BiLSTM (2 layers) → Dot-product Attention → LayerNorm
        → Dropout → Fully Connected → 3 output logits.

    The embedding layer is initialized with pre-trained Word2Vec weights.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 150,
        hidden_size: int = 256,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.4,
        pad_idx: int = 0,
    ):
        """Build the BiLSTM model.

        Args:
            vocab_size: Number of tokens in the vocabulary.
            embed_dim: Word embedding dimensionality.
            hidden_size: LSTM hidden state size per direction.
            num_layers: Number of stacked LSTM layers.
            num_classes: Number of output sentiment classes.
            dropout: Dropout probability applied before the FC layer.
            pad_idx: Vocabulary index reserved for padding.
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Attention operates on concatenated forward + backward states
        attn_dim = hidden_size * 2
        self.attention = DotProductAttention(attn_dim)
        self.layer_norm = nn.LayerNorm(attn_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(attn_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Token index tensor of shape (batch, seq_len).

        Returns:
            Logit tensor of shape (batch, num_classes).
        """
        pad_mask = (x == self.embedding.padding_idx)  # (batch, seq_len)

        emb = self.dropout(self.embedding(x))          # (batch, seq_len, embed_dim)
        lstm_out, _ = self.lstm(emb)                   # (batch, seq_len, hidden*2)

        context = self.attention(lstm_out, mask=pad_mask)  # (batch, hidden*2)
        context = self.layer_norm(context)
        context = self.dropout(context)
        logits = self.fc(context)                      # (batch, num_classes)
        return logits

    def load_pretrained_embeddings(self, embed_matrix: np.ndarray) -> None:
        """Initialize the embedding layer from a pre-trained Word2Vec matrix.

        Args:
            embed_matrix: NumPy array of shape (vocab_size, embed_dim).
        """
        weights = torch.tensor(embed_matrix, dtype=torch.float32)
        self.embedding.weight = nn.Parameter(weights)
        logger.info("Pre-trained Word2Vec embeddings loaded into BiLSTM.")


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class BiLSTMTrainer:
    """Manages training, validation, early stopping, and inference for BiLSTM.

    Args:
        vocab: Token → index dictionary.
        embed_matrix: Pre-trained embedding matrix (vocab_size × embed_dim).
        num_classes: Number of output sentiment classes.
        max_len: Maximum token sequence length.
        batch_size: Mini-batch size.
        lr: Initial Adam learning rate.
        weight_decay: AdamW weight decay coefficient.
        patience: Early stopping patience (in epochs).
        max_epochs: Hard upper limit on training epochs.
    """

    def __init__(
        self,
        vocab: dict,
        embed_matrix: np.ndarray,
        num_classes: int = 3,
        max_len: int = 128,
        batch_size: int = 64,
        lr: float = 2e-4,
        weight_decay: float = 1e-5,
        patience: int = 4,
        max_epochs: int = 20,
    ):
        self.vocab = vocab
        self.embed_matrix = embed_matrix
        self.num_classes = num_classes
        self.max_len = max_len
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        self.max_epochs = max_epochs
        self.train_time: float = 0.0
        self.model: Optional[SocialMediaBiLSTM] = None
        _RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    def _build_model(self) -> SocialMediaBiLSTM:
        """Instantiate and return a fresh BiLSTM model."""
        vocab_size, embed_dim = self.embed_matrix.shape
        model = SocialMediaBiLSTM(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_size=256,
            num_layers=2,
            num_classes=self.num_classes,
            dropout=0.4,
            pad_idx=self.vocab.get("<PAD>", 0),
        )
        model.load_pretrained_embeddings(self.embed_matrix)
        return model.to(_DEVICE)

    def _class_weights(self, labels: list) -> torch.Tensor:
        """Compute inverse-frequency class weights for CrossEntropyLoss.

        Args:
            labels: Full list of integer training labels.

        Returns:
            Weight tensor of shape (num_classes,) on _DEVICE.
        """
        labels_arr = np.array(labels)
        weights = np.zeros(self.num_classes, dtype=np.float32)
        for c in range(self.num_classes):
            count = (labels_arr == c).sum()
            weights[c] = 1.0 / (count + 1e-9)
        weights /= weights.sum()
        return torch.tensor(weights, dtype=torch.float32, device=_DEVICE)

    @staticmethod
    def _f1_macro(preds: np.ndarray, labels: np.ndarray, num_classes: int) -> float:
        """Compute macro-averaged F1 score without sklearn dependency."""
        f1s = []
        for c in range(num_classes):
            tp = ((preds == c) & (labels == c)).sum()
            fp = ((preds == c) & (labels != c)).sum()
            fn = ((preds != c) & (labels == c)).sum()
            prec = tp / (tp + fp + 1e-9)
            rec = tp / (tp + fn + 1e-9)
            f1 = 2 * prec * rec / (prec + rec + 1e-9)
            f1s.append(f1)
        return float(np.mean(f1s))

    def fit(self, X_train: list, y_train: list, X_val: list, y_val: list) -> None:
        """Train the BiLSTM with early stopping on validation macro-F1.

        Args:
            X_train: List of preprocessed training text strings.
            y_train: List of integer training labels.
            X_val: List of preprocessed validation text strings.
            y_val: List of integer validation labels.
        """
        logger.info("Building BiLSTM model on device: %s", _DEVICE)
        self.model = self._build_model()

        train_ds = SentimentDataset(X_train, y_train, self.vocab, self.max_len)
        val_ds = SentimentDataset(X_val, y_val, self.vocab, self.max_len)

        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False, num_workers=0)

        class_weights = self._class_weights(y_train)
        criterion = nn.CrossEntropyLoss(weight=class_weights)

        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=self.max_epochs, eta_min=1e-6)

        best_val_f1 = 0.0
        patience_counter = 0
        best_path = _RESULTS_DIR / "bilstm_best.pt"
        t0 = time.time()

        for epoch in range(1, self.max_epochs + 1):
            # --- Training ---
            self.model.train()
            total_loss = 0.0
            for seqs, lbls in train_loader:
                seqs, lbls = seqs.to(_DEVICE), lbls.to(_DEVICE)
                optimizer.zero_grad()
                logits = self.model(seqs)
                loss = criterion(logits, lbls)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item()
            scheduler.step()

            # --- Validation ---
            self.model.eval()
            all_preds, all_lbls = [], []
            with torch.no_grad():
                for seqs, lbls in val_loader:
                    seqs = seqs.to(_DEVICE)
                    logits = self.model(seqs)
                    preds = logits.argmax(dim=-1).cpu().numpy()
                    all_preds.extend(preds)
                    all_lbls.extend(lbls.numpy())

            val_f1 = self._f1_macro(np.array(all_preds), np.array(all_lbls), self.num_classes)
            avg_loss = total_loss / len(train_loader)

            logger.info(
                "Epoch %d/%d — loss=%.4f, val_f1_macro=%.4f, lr=%.2e",
                epoch, self.max_epochs, avg_loss, val_f1,
                scheduler.get_last_lr()[0],
            )

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                patience_counter = 0
                torch.save(self.model.state_dict(), best_path)
                logger.info("  ↑ New best — checkpoint saved.")
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    logger.info("Early stopping at epoch %d (patience=%d).", epoch, self.patience)
                    break

        # Restore best weights
        self.model.load_state_dict(torch.load(best_path, map_location=_DEVICE))
        self.train_time = time.time() - t0
        logger.info("BiLSTM training done in %.1fs, best_val_f1=%.4f", self.train_time, best_val_f1)

    def predict(self, texts: list) -> np.ndarray:
        """Predict class labels for a list of preprocessed texts.

        Args:
            texts: List of space-joined token strings.

        Returns:
            Integer array of predicted class labels.

        Raises:
            RuntimeError: If the model has not been trained.
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        return self._run_inference(texts).argmax(axis=1)

    def predict_proba(self, texts: list) -> np.ndarray:
        """Return softmax class probabilities.

        Args:
            texts: List of space-joined token strings.

        Returns:
            2-D array of shape (n_samples, num_classes).

        Raises:
            RuntimeError: If the model has not been trained.
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        logits = self._run_inference(texts)
        exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp_logits / exp_logits.sum(axis=1, keepdims=True)

    def _run_inference(self, texts: list) -> np.ndarray:
        """Run forward pass and return raw logits as a NumPy array."""
        ds = SentimentDataset(texts, None, self.vocab, self.max_len)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=False, num_workers=0)
        self.model.eval()
        all_logits = []
        with torch.no_grad():
            for seqs, _ in loader:
                seqs = seqs.to(_DEVICE)
                logits = self.model(seqs).cpu().numpy()
                all_logits.append(logits)
        return np.vstack(all_logits)

    def save(self) -> None:
        """Persist the trainer state (vocab + weights path reference) to disk."""
        import joblib
        path = _RESULTS_DIR / "bilstm_trainer.pkl"
        # Save everything except the nn.Module (already saved as .pt)
        state = {
            "vocab": self.vocab,
            "embed_matrix": self.embed_matrix,
            "num_classes": self.num_classes,
            "max_len": self.max_len,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "patience": self.patience,
            "max_epochs": self.max_epochs,
            "train_time": self.train_time,
        }
        try:
            joblib.dump(state, path)
            logger.info("BiLSTM trainer state saved to %s", path)
        except OSError as e:
            logger.error("Failed to save BiLSTM trainer: %s", e)

    @classmethod
    def load(cls) -> "BiLSTMTrainer":
        """Load a saved BiLSTM trainer and restore model weights.

        Returns:
            Fully restored BiLSTMTrainer with model ready for inference.

        Raises:
            FileNotFoundError: If saved state or checkpoint files are missing.
        """
        import joblib
        state_path = _RESULTS_DIR / "bilstm_trainer.pkl"
        weights_path = _RESULTS_DIR / "bilstm_best.pt"
        try:
            state = joblib.load(state_path)
        except FileNotFoundError:
            logger.error("BiLSTM trainer state not found at %s", state_path)
            raise

        trainer = cls(**{k: v for k, v in state.items() if k != "train_time"})
        trainer.train_time = state.get("train_time", 0.0)
        trainer.model = trainer._build_model()
        try:
            trainer.model.load_state_dict(torch.load(weights_path, map_location=_DEVICE))
            logger.info("BiLSTM model weights loaded from %s", weights_path)
        except FileNotFoundError:
            logger.error("BiLSTM checkpoint not found at %s", weights_path)
            raise
        return trainer
