"""
SPEAKSMART Model Training CLI
1. Bootstrap prototype weights:
     python train_models.py --bootstrap
2. Retrain on your real labeled student presentation videos (speaker-independent split):
     python train_models.py --videos ../data/real_videos --labels ../data/labels_template.csv
"""
import torch, cv2, mediapipe
import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

from app.config import BARS_DIMENSIONS, MODELS_DIR, TEMP_DIR
from app.pipeline.features import extract_multimodal_features, get_feature_names
from app.pipeline.scoring import _dim_slug, train_and_save_bootstrap_models


def train_on_real_videos(videos_dir: Path, labels_csv: Path) -> None:
    df = pd.read_csv(labels_csv)
    required_cols = ["video_filename", "speaker_id"] + BARS_DIMENSIONS
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    X_blocks: List[np.ndarray] = []
    speaker_blocks: List[np.ndarray] = []
    video_blocks: List[np.ndarray] = []
    y_blocks: Dict[str, List[np.ndarray]] = {d: [] for d in BARS_DIMENSIONS}

    for _, row in df.iterrows():
        vpath = videos_dir / str(row["video_filename"])
        if not vpath.exists():
            print(f"[SKIP] Video not found: {vpath}")
            continue
        print(f"[EXTRACT] {vpath.name} (speaker={row['speaker_id']})...")
        ext = extract_multimodal_features(vpath, TEMP_DIR)
        X_vid = ext["X"]
        n_win = len(X_vid)
        X_blocks.append(X_vid)
        speaker_blocks.append(np.full(n_win, str(row["speaker_id"])))
        video_blocks.append(np.full(n_win, str(row["video_filename"])))
        for dim in BARS_DIMENSIONS:
            y_blocks[dim].append(np.full(n_win, float(row[dim]), dtype=np.float32))

    if not X_blocks:
        raise RuntimeError("No valid videos were processed. Check paths in your CSV.")

    X_all = np.vstack(X_blocks)
    groups = np.concatenate(speaker_blocks)
    video_ids = np.concatenate(video_blocks)
    unique_speakers = np.unique(groups)
    unique_videos = np.unique(video_ids)
    print(f"\nTotal 2-second windows: {len(X_all)} across {len(unique_speakers)} speakers ({len(unique_videos)} videos).")

    n_splits = min(5, len(unique_speakers))
    gkf = GroupKFold(n_splits=n_splits) if n_splits >= 2 else None
    if gkf is None:
        print("[WARN] Fewer than 2 unique speakers; evaluating on training windows without CV.")

    def _build_xgb_regressor() -> XGBRegressor:
        return XGBRegressor(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.03,
            min_child_weight=15,
            reg_lambda=15.0,
            reg_alpha=1.0,
            subsample=0.85,
            colsample_bytree=0.25,
            random_state=42,
            n_jobs=-1,
        )

    metrics_report = {}
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for dim in BARS_DIMENSIONS:
        y_all = np.concatenate(y_blocks[dim])

        if gkf is not None:
            oof_preds = np.zeros(len(X_all), dtype=np.float32)
            for train_idx, test_idx in gkf.split(X_all, y_all, groups=groups):
                fold_model = _build_xgb_regressor()
                fold_model.fit(X_all[train_idx], y_all[train_idx])
                oof_preds[test_idx] = np.clip(fold_model.predict(X_all[test_idx]), 1.0, 5.0)
        else:
            fold_model = _build_xgb_regressor()
            fold_model.fit(X_all, y_all)
            oof_preds = np.clip(fold_model.predict(X_all), 1.0, 5.0)

        # Aggregate out-of-fold predictions at the video/speaker level
        vid_true = np.array([float(np.mean(y_all[video_ids == vid])) for vid in unique_videos], dtype=np.float32)
        vid_pred = np.array([float(np.mean(oof_preds[video_ids == vid])) for vid in unique_videos], dtype=np.float32)

        mae = float(mean_absolute_error(vid_true, vid_pred))
        rmse = float(np.sqrt(mean_squared_error(vid_true, vid_pred)))
        r2 = float(r2_score(vid_true, vid_pred)) if np.std(vid_true) > 1e-9 else 0.0
        rho = float(spearmanr(vid_true, vid_pred)[0]) if np.std(vid_true) > 1e-9 else 0.0
        metrics_report[dim] = {
            "MAE": round(mae, 3),
            "RMSE": round(rmse, 3),
            "R2": round(r2, 3),
            "Spearman_rho": round(0.0 if np.isnan(rho) else rho, 3),
        }

        # Retrain final saved model on all available windows after CV evaluation
        final_model = _build_xgb_regressor()
        final_model.fit(X_all, y_all)
        final_model.save_model(str(MODELS_DIR / f"xgb_{_dim_slug(dim)}.json"))
        print(f"  {dim:26s} -> {metrics_report[dim]}")

    meta = {
        "model_mode": "trained_real",
        "cv_strategy": f"{n_splits}-fold GroupKFold (speaker-independent, video-level aggregation)" if gkf is not None else "in_sample",
        "n_features": len(get_feature_names()),
        "n_windows": int(len(X_all)),
        "n_speakers": int(len(unique_speakers)),
        "speaker_independent_test_metrics": metrics_report,
    }
    (MODELS_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\nSaved trained models and metrics to models/model_meta.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", action="store_true", help="Train synthetic bootstrap models")
    parser.add_argument("--videos", type=Path, help="Folder containing labeled .mp4 videos")
    parser.add_argument("--labels", type=Path, help="CSV file with BARS ratings")
    args = parser.parse_args()

    if args.videos and args.labels:
        train_on_real_videos(args.videos, args.labels)
    else:
        meta = train_and_save_bootstrap_models()
        print("Bootstrap models ready:", meta["model_mode"], "| features:", meta["n_features"])
