"""
Populate data/real_labels.csv with BARS (1.0-5.0) labels mapped from real
ChaLearn First Impressions V2 human annotations (0.0-1.0 Big Five + interview).

Usage:
    python populate_hf_labels.py
"""
import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LABELS_CSV_PATH = PROJECT_ROOT / "data" / "real_labels.csv"

HF_PRIMARY_DATASET = "yeray142/first-impressions-v2"
HF_ANNOTATION_MIRROR = "atad-tokyo/cxk"
ANNOTATION_FILES = [
    "First-Impression/Annotations/annotation_test.pkl",
    "First-Impression/Annotations/annotation_training.pkl",
    "First-Impression/Annotations/annotation_validation.pkl",
]
REQUIRED_TRAITS = (
    "extraversion",
    "conscientiousness",
    "agreeableness",
    "openness",
    "neuroticism",
    "interview",
)


def _to_bars(x: float) -> float:
    val = round(1.0 + 4.0 * float(x), 2)
    return float(np.clip(val, 1.0, 5.0))


def _load_annotations_lookup() -> Dict[str, Dict[str, float]]:
    """
    Check yeray142/first-impressions-v2 parquet metadata first; if the trait
    columns are absent there, load the official ChaLearn First Impressions V2
    human-annotated splits from Hugging Face (atad-tokyo/cxk).
    """
    lookup: Dict[str, Dict[str, float]] = {}

    try:
        pq_path = hf_hub_download(
            repo_id=HF_PRIMARY_DATASET,
            filename="default/test/0000.parquet",
            repo_type="dataset",
            revision="refs/convert/parquet",
        )
        pq_df = pd.read_parquet(pq_path)
        if all(t in pq_df.columns for t in REQUIRED_TRAITS) and "file_name" in pq_df.columns:
            for _, row in pq_df.iterrows():
                lookup[str(row["file_name"])] = {t: float(row[t]) for t in REQUIRED_TRAITS}
            if lookup:
                return lookup
    except Exception:
        pass

    print(
        f"[HF] Trait columns not present in '{HF_PRIMARY_DATASET}' parquet; "
        f"loading official First Impressions V2 human annotations from '{HF_ANNOTATION_MIRROR}'..."
    )
    for ann_file in ANNOTATION_FILES:
        pkl_path = hf_hub_download(
            repo_id=HF_ANNOTATION_MIRROR,
            filename=ann_file,
            repo_type="dataset",
        )
        with open(pkl_path, "rb") as f:
            raw = pickle.load(f, encoding="latin1")

        # raw is {trait_name: {video_filename: score}}
        filenames = raw["interview"].keys()
        for fname in filenames:
            lookup[str(fname)] = {t: float(raw[t][fname]) for t in REQUIRED_TRAITS}

    return lookup


def populate_labels() -> pd.DataFrame:
    if not LABELS_CSV_PATH.exists():
        raise FileNotFoundError(f"Missing {LABELS_CSV_PATH}. Run prepare_hf_dataset.py first.")

    df = pd.read_csv(LABELS_CSV_PATH)
    lookup = _load_annotations_lookup()

    missing = [fn for fn in df["video_filename"] if fn not in lookup]
    if missing:
        raise RuntimeError(f"Missing annotations for {len(missing)} clips: {missing[:5]}")

    for idx, row in df.iterrows():
        scores = lookup[str(row["video_filename"])]
        e = scores["extraversion"]
        c = scores["conscientiousness"]
        a = scores["agreeableness"]
        o = scores["openness"]
        n = scores["neuroticism"]
        iv = scores["interview"]

        df.at[idx, "Topic"] = _to_bars(o)
        df.at[idx, "Content"] = _to_bars(0.5 * o + 0.5 * c)
        df.at[idx, "Clarity"] = _to_bars(0.6 * c + 0.4 * iv)
        df.at[idx, "Voice & Talk"] = _to_bars(0.5 * e + 0.5 * (1.0 - n))
        df.at[idx, "Eye Contact"] = _to_bars(0.6 * iv + 0.4 * (1.0 - n))
        df.at[idx, "Nonverbal Expressiveness"] = _to_bars(0.7 * e + 0.3 * a)
        df.at[idx, "Overall Rating"] = _to_bars(iv)

    bars_cols = [
        "Topic",
        "Content",
        "Clarity",
        "Voice & Talk",
        "Eye Contact",
        "Nonverbal Expressiveness",
        "Overall Rating",
    ]
    if df[bars_cols].isna().any().any():
        raise RuntimeError("NaN values detected after populating BARS labels.")

    df.to_csv(LABELS_CSV_PATH, index=False)
    print(f"[DONE] Populated {len(df)} rows with zero NaNs in {LABELS_CSV_PATH}")
    print(df[bars_cols].describe().loc[["min", "mean", "max"]].round(2).to_string())
    return df


if __name__ == "__main__":
    populate_labels()
