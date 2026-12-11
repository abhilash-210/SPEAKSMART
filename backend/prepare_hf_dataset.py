"""
Download 45 distinct single-speaker .mp4 clips (>= 10s each) from the Hugging Face
dataset `yeray142/first-impressions-v2` into `data/real_videos/` and generate
`data/real_labels.csv` with blank BARS columns for human annotation.

Usage:
    python prepare_hf_dataset.py
"""
import argparse
import csv
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
from huggingface_hub import HfApi, hf_hub_download

DATASET_ID = "yeray142/first-impressions-v2"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
REAL_VIDEOS_DIR = PROJECT_ROOT / "data" / "real_videos"
LABELS_CSV_PATH = PROJECT_ROOT / "data" / "real_labels.csv"

BARS_COLUMNS = [
    "Topic",
    "Content",
    "Clarity",
    "Voice & Talk",
    "Eye Contact",
    "Nonverbal Expressiveness",
    "Overall Rating",
]


def _get_video_duration_sec(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0.0
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        if fps <= 0.0 or frame_count <= 0.0:
            return 0.0
        return frame_count / fps
    finally:
        cap.release()


def _speaker_key_from_filename(filename: str) -> str:
    # ChaLearn First Impressions V2 names clips as <youtube_id>.<clip_idx>.mp4
    return filename.split(".", 1)[0]


def prepare_dataset(target_count: int = 45, min_duration_sec: float = 10.0) -> Tuple[int, Path]:
    REAL_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"[HF] Inspecting dataset '{DATASET_ID}'...")
    api = HfApi()
    all_files = api.list_repo_files(DATASET_ID, repo_type="dataset")
    mp4_files = sorted(f for f in all_files if f.lower().endswith(".mp4"))
    print(f"[HF] Found {len(mp4_files)} .mp4 clips in repository.")

    # Keep one candidate clip per distinct speaker/source video ID
    unique_speaker_files: Dict[str, str] = {}
    for repo_file in mp4_files:
        fname = Path(repo_file).name
        spk_key = _speaker_key_from_filename(fname)
        if spk_key not in unique_speaker_files:
            unique_speaker_files[spk_key] = repo_file

    print(f"[HF] Identified {len(unique_speaker_files)} distinct speaker IDs.")

    saved_records: List[Tuple[str, str, float]] = []
    for spk_key, repo_file in unique_speaker_files.items():
        if len(saved_records) >= target_count:
            break

        fname = Path(repo_file).name
        dest_path = REAL_VIDEOS_DIR / fname

        if not dest_path.exists():
            cached_path = Path(
                hf_hub_download(
                    repo_id=DATASET_ID,
                    filename=repo_file,
                    repo_type="dataset",
                )
            )
            shutil.copy2(cached_path, dest_path)

        dur = _get_video_duration_sec(dest_path)
        if dur < min_duration_sec:
            print(f"[SKIP] {fname} duration {dur:.2f}s < {min_duration_sec:.1f}s")
            dest_path.unlink(missing_ok=True)
            continue

        idx = len(saved_records) + 1
        speaker_id = f"HF_{idx:03d}_{spk_key}"
        saved_records.append((fname, speaker_id, dur))
        print(f"[{idx:02d}/{target_count}] Saved {fname} (speaker={speaker_id}, duration={dur:.2f}s)")

    if len(saved_records) < target_count:
        raise RuntimeError(
            f"Only collected {len(saved_records)} valid clips (>= {min_duration_sec}s), "
            f"fewer than requested {target_count}."
        )

    header = ["video_filename", "speaker_id"] + BARS_COLUMNS
    with LABELS_CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for fname, speaker_id, _ in saved_records:
            writer.writerow([fname, speaker_id] + [""] * len(BARS_COLUMNS))

    print(f"\n[DONE] Saved {len(saved_records)} .mp4 clips to {REAL_VIDEOS_DIR}")
    print(f"[DONE] Generated annotation CSV at {LABELS_CSV_PATH}")
    return len(saved_records), LABELS_CSV_PATH


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare 45-clip HF First Impressions V2 subset.")
    parser.add_argument("--count", type=int, default=45, help="Number of distinct speaker clips to download")
    parser.add_argument("--min-duration", type=float, default=10.0, help="Minimum clip duration in seconds")
    args = parser.parse_args()
    prepare_dataset(target_count=args.count, min_duration_sec=args.min_duration)
