"""
Download Vietnamese social media sentiment data from HuggingFace.

Dataset: thanhchauns2/vietnamese-sentiment-analysis
Source:  Vietnamese product/service reviews (10k rows, ~159 avg chars)
Labels:  1-5 star ratings → mapped to Tiêu cực / Trung lập / Tích cực

Mapping:
    1–2 stars → Tiêu cực
    3 stars   → Trung lập
    4–5 stars → Tích cực

Usage:
    python data/fetch_data.py
"""

import sys
from pathlib import Path

import pandas as pd

DATASET_ID = "thanhchauns2/vietnamese-sentiment-analysis"
OUTPUT_PATH = Path(__file__).parent / "social_media_raw.csv"
MAX_TEXT_LEN = 500

LABEL_MAP = {
    1: "Tiêu cực",
    2: "Tiêu cực",
    3: "Trung lập",
    4: "Tích cực",
    5: "Tích cực",
}
VALID_LABELS = set(LABEL_MAP.values())


def fetch_and_save() -> None:
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        print("ERROR: 'datasets' package not installed. Run: pip install datasets")
        sys.exit(1)

    print(f"Downloading {DATASET_ID} from HuggingFace…")
    ds = load_dataset(DATASET_ID)

    frames = []
    for split in ds:
        frames.append(ds[split].to_pandas())
    raw = pd.concat(frames, ignore_index=True)

    print(f"Raw columns: {list(raw.columns)}")
    print(f"Raw shape:   {raw.shape}")

    # text column
    text_col = next(
        (c for c in raw.columns if c.lower() in ("comment", "text", "content", "review")),
        raw.columns[0],
    )
    raw["text"] = raw[text_col].astype(str)

    # label column → map star rating to Vietnamese sentiment
    label_col = next(
        (c for c in raw.columns if c.lower() in ("label", "sentiment", "rating", "star")),
        raw.columns[1],
    )
    raw["label"] = raw[label_col].astype(int).map(LABEL_MAP)

    # platform — not in dataset, use generic
    raw["platform"] = "social_media"

    # timestamp — not in dataset
    raw["timestamp"] = pd.NaT

    # filter & clean
    df = raw[["text", "label", "platform", "timestamp"]].copy()
    before = len(df)
    df = df[df["label"].isin(VALID_LABELS)]
    df = df.dropna(subset=["text", "label"])
    df = df[df["text"].str.strip().astype(bool)]
    df = df[df["text"].str.len() <= MAX_TEXT_LEN]
    after = len(df)

    df = df.reset_index(drop=True)
    df.insert(0, "id", df.index + 1)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    counts = df["label"].value_counts().to_dict()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(f"\nSaved {after} rows (dropped {before - after}) to {OUTPUT_PATH}")
    for label, n in counts.items():
        pct = n / after * 100
        print(f"  {label}: {n} ({pct:.1f}%)")


if __name__ == "__main__":
    fetch_and_save()
