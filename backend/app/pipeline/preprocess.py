import subprocess
import wave
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np


def probe_video(video_path: Path) -> Dict[str, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open video file. Please upload a valid MP4 or WebM recording.")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    raw_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    # Browser MediaRecorder .webm files often lack header duration/frame count
    # (OpenCV reports negative/INT64_MIN frame_count or 1000.0 timebase fps).
    invalid_header = raw_frames <= 0 or raw_frames > 10_000_000 or fps <= 0.0 or fps > 120.0
    if invalid_header:
        actual_frames = 0
        last_msec = 0.0
        while cap.grab():
            actual_frames += 1
            pos = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if pos > last_msec:
                last_msec = pos
        frame_count = actual_frames
        duration = last_msec / 1000.0 if last_msec > 0.0 else (frame_count / 30.0)
        if duration > 0.0 and frame_count > 0:
            fps = max(1.0, min(120.0, frame_count / duration))
        else:
            fps = 30.0
    else:
        frame_count = int(raw_frames)
        duration = frame_count / fps

    cap.release()

    if frame_count < 15 or duration < 5.0:
        raise ValueError(
            f"Video is too short ({duration:.1f}s). Please upload a presentation video of at least 5 seconds."
        )
    return {
        "fps": float(fps),
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_sec": float(duration),
    }


def extract_audio_wav(video_path: Path, wav_path: Path, sample_rate: int = 16000) -> Path:
    """Extract 16 kHz mono PCM WAV using FFmpeg."""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        str(wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not wav_path.exists():
        raise RuntimeError(f"FFmpeg audio extraction failed: {proc.stderr[-300:]}")
    return wav_path


def load_wav_samples(wav_path: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return samples, sr


def compute_speech_windows(
    samples: np.ndarray,
    sr: int,
    trim_start_sec: float = 2.0,
    window_sec: float = 2.0,
    stride_sec: float = 1.0,
    energy_ratio_threshold: float = 0.15,
    abs_rms_threshold: float = 0.004,
) -> Tuple[List[Tuple[float, float]], float]:
    """
    Trim initial 2s onset latency and build 2-second sliding windows (1-second stride)
    filtered by combined absolute-floor + relative-energy Voice Activity Detection (VAD).
    Raises ValueError if no clear speech is detected.
    """
    total_sec = len(samples) / float(sr) if sr > 0 else 0.0
    start_offset = trim_start_sec if total_sec > (trim_start_sec + window_sec + 0.5) else 0.0

    if len(samples) == 0:
        raise ValueError("No clear speech detected. Please record or upload a presentation with audible speaking.")

    global_rms = float(np.sqrt(np.mean(samples ** 2)))
    vad_threshold = max(abs_rms_threshold, global_rms * energy_ratio_threshold)

    # Measure voiced speech duration in 0.5s frames
    frame_len = max(1, int(0.5 * sr))
    start_sample = int(start_offset * sr)
    voiced_frames = 0
    for pos in range(start_sample, len(samples), frame_len):
        seg = samples[pos : pos + frame_len]
        if len(seg) > 0 and float(np.sqrt(np.mean(seg ** 2))) >= vad_threshold:
            voiced_frames += 1
    voiced_duration_sec = voiced_frames * 0.5

    all_windows: List[Tuple[float, float]] = []
    speech_windows: List[Tuple[float, float]] = []

    t = start_offset
    while t + window_sec <= total_sec + 1e-6:
        s_idx = int(t * sr)
        e_idx = int((t + window_sec) * sr)
        chunk = samples[s_idx:e_idx]
        if len(chunk) > 0:
            win = (round(t, 2), round(t + window_sec, 2))
            all_windows.append(win)
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            if rms >= vad_threshold:
                speech_windows.append(win)
        t += stride_sec

    speech_ratio = len(speech_windows) / float(len(all_windows)) if all_windows else 0.0
    if global_rms < 0.003 or voiced_duration_sec < 2.0 or speech_ratio < 0.10 or not speech_windows:
        raise ValueError(
            "No clear speech detected. Please record or upload a presentation with audible speaking."
        )
    return speech_windows, float(speech_ratio)
