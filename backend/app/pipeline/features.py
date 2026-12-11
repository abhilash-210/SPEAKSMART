from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from typing import Any, Dict, List, Tuple
import cv2
import numpy as np
import mediapipe as mp
import torch
import opensmile
import whisper
from sentence_transformers import SentenceTransformer

from app.config import WHISPER_MODEL
from app.pipeline.preprocess import (
    compute_speech_windows,
    extract_audio_wav,
    load_wav_samples,
    probe_video,
)

# Feature group definitions (total = 32 + 8 + 88 + 384 = 512 features per 2s window)
FACIAL_FEATURE_NAMES = [
    "facial_face_detected_ratio",
    "facial_smile_ratio_mean",
    "facial_smile_ratio_std",
    "facial_mouth_open_mean",
    "facial_mouth_open_std",
    "facial_left_ear_mean",
    "facial_left_ear_std",
    "facial_right_ear_mean",
    "facial_right_ear_std",
    "facial_eyebrow_raise_mean",
    "facial_eyebrow_raise_std",
    "facial_head_yaw_mean",
    "facial_head_yaw_std",
    "facial_head_pitch_mean",
    "facial_head_pitch_std",
    "facial_head_roll_mean",
    "facial_head_roll_std",
    "facial_motion_velocity_mean",
    "facial_motion_velocity_std",
    "facial_motion_velocity_max",
    "facial_nose_x_mean",
    "facial_nose_x_std",
    "facial_nose_y_mean",
    "facial_nose_y_std",
    "facial_face_scale_mean",
    "facial_face_scale_std",
    "facial_brow_asymmetry_mean",
    "facial_brow_asymmetry_std",
    "facial_mouth_asymmetry_mean",
    "facial_mouth_asymmetry_std",
    "facial_blink_rate_proxy",
    "facial_expressiveness_energy",
]

GAZE_FEATURE_NAMES = [
    "gaze_horiz_mean",
    "gaze_horiz_std",
    "gaze_vert_mean",
    "gaze_vert_std",
    "gaze_fixation_stability",
    "gaze_saccade_rate",
    "gaze_dispersion",
    "gaze_downward_ratio",
]

SEMANTIC_FEATURE_NAMES = [f"semantic_dim_{i:03d}" for i in range(384)]

_SMILE = None
_WHISPER = None
_SBERT = None
_FACE_MESH = None
_FACE_MESH_LOCK = threading.Lock()
_ACOUSTIC_NAMES: List[str] = []


def get_smile() -> opensmile.Smile:
    global _SMILE, _ACOUSTIC_NAMES
    if _SMILE is None:
        _SMILE = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
        _ACOUSTIC_NAMES = [f"acoustic_{c}" for c in _SMILE.feature_names]
    return _SMILE


def get_feature_names() -> List[str]:
    get_smile()
    return FACIAL_FEATURE_NAMES + GAZE_FEATURE_NAMES + _ACOUSTIC_NAMES + SEMANTIC_FEATURE_NAMES


def get_modality_slices() -> Dict[str, Tuple[int, int]]:
    get_smile()
    n_fac = len(FACIAL_FEATURE_NAMES)
    n_gaze = len(GAZE_FEATURE_NAMES)
    n_ac = len(_ACOUSTIC_NAMES)
    n_sem = len(SEMANTIC_FEATURE_NAMES)
    return {
        "Facial": (0, n_fac),
        "Gaze": (n_fac, n_fac + n_gaze),
        "Acoustic": (n_fac + n_gaze, n_fac + n_gaze + n_ac),
        "Semantic": (n_fac + n_gaze + n_ac, n_fac + n_gaze + n_ac + n_sem),
    }


def _get_whisper():
    global _WHISPER
    if _WHISPER is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _WHISPER = whisper.load_model(WHISPER_MODEL, device=device)
    return _WHISPER


def _get_sbert():
    global _SBERT
    if _SBERT is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            _SBERT = SentenceTransformer("all-MiniLM-L6-v2", device=device, local_files_only=True)
        except Exception:
            _SBERT = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    return _SBERT


def _get_face_mesh():
    global _FACE_MESH
    if _FACE_MESH is None:
        _FACE_MESH = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    return _FACE_MESH


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _extract_frame_visual_metrics(
    video_path: Path, fps: float, max_sample_fps: float = 4.0
) -> List[Dict[str, Any]]:
    """
    Run MediaPipe FaceMesh (refine_landmarks=True -> 478 3D landmarks) across sampled video frames
    and compute per-frame facial + geometric eye-gaze proxy indicators.
    """
    cap = cv2.VideoCapture(str(video_path))
    step = max(1, int(round(fps / max_sample_fps)))
    records: List[Dict[str, Any]] = []
    prev_key_pts = None

    face_mesh = _get_face_mesh()
    with _FACE_MESH_LOCK:
        frame_idx = 0
        while True:
            if frame_idx % step != 0:
                if not cap.grab():
                    break
                frame_idx += 1
                continue

            ok, frame = cap.read()
            if not ok:
                break

            h, w = frame.shape[:2]
            if w > 480:
                scale = 480.0 / w
                frame = cv2.resize(frame, (480, int(h * scale)), interpolation=cv2.INTER_AREA)

            ts = frame_idx / fps
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = face_mesh.process(rgb)

            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0].landmark
                pts = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)

                # Reference face width (cheek-to-cheek: 234 to 454)
                face_scale = max(_dist(pts[234][:2], pts[454][:2]), 1e-4)

                # Mouth & smile ratios
                mouth_w = _dist(pts[61][:2], pts[291][:2])
                mouth_h = _dist(pts[13][:2], pts[14][:2])
                smile_ratio = mouth_w / face_scale
                mouth_open = mouth_h / max(mouth_w, 1e-4)

                # Eye aspect ratios (EAR)
                l_eye_w = max(_dist(pts[33][:2], pts[133][:2]), 1e-4)
                l_eye_h = _dist(pts[159][:2], pts[145][:2])
                r_eye_w = max(_dist(pts[362][:2], pts[263][:2]), 1e-4)
                r_eye_h = _dist(pts[386][:2], pts[374][:2])
                left_ear = l_eye_h / l_eye_w
                right_ear = r_eye_h / r_eye_w

                # Eyebrow raise relative to eyes
                l_brow = _dist(pts[105][:2], pts[159][:2]) / face_scale
                r_brow = _dist(pts[334][:2], pts[386][:2]) / face_scale
                eyebrow_raise = 0.5 * (l_brow + r_brow)
                brow_asym = abs(l_brow - r_brow)

                # Head pose proxies (yaw, pitch, roll)
                nose = pts[1]
                mid_cheek_x = 0.5 * (pts[234][0] + pts[454][0])
                mid_eye_y = 0.5 * (pts[33][1] + pts[263][1])
                head_yaw = (nose[0] - mid_cheek_x) / face_scale
                head_pitch = (nose[1] - mid_eye_y) / face_scale
                head_roll = (pts[263][1] - pts[33][1]) / face_scale

                mouth_asym = abs(pts[61][1] - pts[291][1]) / face_scale

                # Velocity on subset of key landmarks
                key_pts = pts[[1, 33, 133, 263, 362, 61, 291, 105, 334, 13, 14]]
                if prev_key_pts is not None:
                    vel = float(np.mean(np.linalg.norm(key_pts - prev_key_pts, axis=1)))
                else:
                    vel = 0.0
                prev_key_pts = key_pts

                # Geometric Gaze Proxy using refined iris landmarks (468..477)
                if len(pts) >= 478:
                    l_iris = pts[468][:2]
                    r_iris = pts[473][:2]
                    l_gx = (l_iris[0] - pts[33][0]) / l_eye_w
                    r_gx = (r_iris[0] - pts[362][0]) / r_eye_w
                    gaze_h = 0.5 * (l_gx + r_gx) - 0.5  # 0.0 = looking straight at camera

                    l_gy = (l_iris[1] - pts[159][1]) / max(l_eye_h, 1e-4)
                    r_gy = (r_iris[1] - pts[386][1]) / max(r_eye_h, 1e-4)
                    gaze_v = 0.5 * (l_gy + r_gy) - 0.5
                else:
                    gaze_h, gaze_v = 0.0, 0.0

                records.append(
                    {
                        "t": ts,
                        "detected": 1.0,
                        "smile_ratio": smile_ratio,
                        "mouth_open": mouth_open,
                        "left_ear": left_ear,
                        "right_ear": right_ear,
                        "eyebrow_raise": eyebrow_raise,
                        "head_yaw": head_yaw,
                        "head_pitch": head_pitch,
                        "head_roll": head_roll,
                        "vel": vel,
                        "nose_x": float(nose[0]),
                        "nose_y": float(nose[1]),
                        "face_scale": face_scale,
                        "brow_asym": brow_asym,
                        "mouth_asym": mouth_asym,
                        "gaze_h": float(np.clip(gaze_h, -1.0, 1.0)),
                        "gaze_v": float(np.clip(gaze_v, -1.0, 1.0)),
                    }
                )
            else:
                prev_key_pts = None
                records.append({"t": ts, "detected": 0.0})

            frame_idx += 1

    cap.release()
    return records


def _summarize_visual_window(
    frame_records: List[Dict[str, Any]], t_start: float, t_end: float
) -> Tuple[np.ndarray, np.ndarray]:
    win = [r for r in frame_records if t_start <= r["t"] <= t_end]
    det = [r for r in win if r["detected"] > 0.5]
    if not win or not det:
        return np.zeros(len(FACIAL_FEATURE_NAMES), dtype=np.float32), np.zeros(
            len(GAZE_FEATURE_NAMES), dtype=np.float32
        )

    det_ratio = len(det) / float(len(win))

    def ms(key: str) -> Tuple[float, float]:
        arr = np.array([r[key] for r in det], dtype=np.float32)
        return float(np.mean(arr)), float(np.std(arr))

    smile_m, smile_s = ms("smile_ratio")
    mouth_m, mouth_s = ms("mouth_open")
    lear_m, lear_s = ms("left_ear")
    rear_m, rear_s = ms("right_ear")
    brow_m, brow_s = ms("eyebrow_raise")
    yaw_m, yaw_s = ms("head_yaw")
    pitch_m, pitch_s = ms("head_pitch")
    roll_m, roll_s = ms("head_roll")
    vels = np.array([r["vel"] for r in det], dtype=np.float32)
    vel_m, vel_s, vel_max = float(np.mean(vels)), float(np.std(vels)), float(np.max(vels))
    nx_m, nx_s = ms("nose_x")
    ny_m, ny_s = ms("nose_y")
    sc_m, sc_s = ms("face_scale")
    ba_m, ba_s = ms("brow_asym")
    ma_m, ma_s = ms("mouth_asym")

    ears = np.array([0.5 * (r["left_ear"] + r["right_ear"]) for r in det], dtype=np.float32)
    blink_proxy = float(np.mean(ears < 0.18))
    expr_energy = float(smile_s + brow_s + mouth_s + vel_m)

    facial_vec = np.array(
        [
            det_ratio,
            smile_m, smile_s,
            mouth_m, mouth_s,
            lear_m, lear_s,
            rear_m, rear_s,
            brow_m, brow_s,
            yaw_m, yaw_s,
            pitch_m, pitch_s,
            roll_m, roll_s,
            vel_m, vel_s, vel_max,
            nx_m, nx_s,
            ny_m, ny_s,
            sc_m, sc_s,
            ba_m, ba_s,
            ma_m, ma_s,
            blink_proxy,
            expr_energy,
        ],
        dtype=np.float32,
    )

    # 8-D Geometric Gaze Proxy Vector
    gh = np.array([r["gaze_h"] for r in det], dtype=np.float32)
    gv = np.array([r["gaze_v"] for r in det], dtype=np.float32)
    gh_m, gh_s = float(np.mean(gh)), float(np.std(gh))
    gv_m, gv_s = float(np.mean(gv)), float(np.std(gv))

    # Fixation stability: fraction of frames where gaze stays near camera center
    # Tightened vertical band (0.10 vs 0.22 horizontal) so downward script-reading is not treated as camera contact
    centered_ellipse = (gh / 0.22) ** 2 + (gv / 0.10) ** 2
    fixation_stability = float(np.mean(centered_ellipse < 1.0))
    # Downward gaze ratio: fraction of frames looking below the camera lens (e.g., reading a script)
    downward_ratio = float(np.mean(gv > 0.10))
    # Saccade rate proxy: sudden shifts in gaze position between consecutive sampled frames
    if len(gh) > 1:
        shifts = np.sqrt(np.diff(gh) ** 2 + np.diff(gv) ** 2)
        saccade_rate = float(np.mean(shifts > 0.12))
    else:
        saccade_rate = 0.0
    dispersion = float(np.sqrt(gh_s ** 2 + gv_s ** 2))

    gaze_vec = np.array(
        [gh_m, gh_s, gv_m, gv_s, fixation_stability, saccade_rate, dispersion, downward_ratio],
        dtype=np.float32,
    )
    return facial_vec, gaze_vec


def extract_multimodal_features(
    video_path: Path, temp_dir: Path, topic_title: str = ""
) -> Dict[str, Any]:
    """
    Run the complete 4-branch multimodal feature extraction pipeline on a recorded video
    and return early-fused 2-second window feature matrix (N_windows x 512) plus quality metrics.
    """
    meta = probe_video(video_path)
    wav_path = temp_dir / f"{video_path.stem}_16k.wav"
    extract_audio_wav(video_path, wav_path, sample_rate=16000)

    try:
        samples, sr = load_wav_samples(wav_path)
        windows, speech_ratio = compute_speech_windows(
            samples, sr, trim_start_sec=2.0, window_sec=2.0, stride_sec=1.0
        )
        if not windows:
            raise ValueError("No valid 2-second speech windows could be extracted from this video.")

        # Run Visual (FaceMesh) and Audio (Whisper ASR) branches concurrently
        smile = get_smile()
        n_ac = len(smile.feature_names)
        whisper_model = _get_whisper()
        sbert = _get_sbert()

        def _run_visual():
            return _extract_frame_visual_metrics(video_path, fps=meta["fps"])

        def _run_whisper():
            return whisper_model.transcribe(
                str(wav_path),
                fp16=torch.cuda.is_available(),
                beam_size=1,
                best_of=1,
                condition_on_previous_text=False,
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            vis_future = pool.submit(_run_visual)
            asr_future = pool.submit(_run_whisper)
            frame_records = vis_future.result()
            asr_result = asr_future.result()

        # Filter Whisper hallucination segments on low-speech audio
        hallucination_phrases = {
            "",
            "...",
            "thank you",
            "thank you.",
            "thanks",
            "thanks for watching",
            "thanks for watching.",
            "thank you for watching",
            "thank you for watching.",
            "you",
            "silence",
            "bye",
            "bye.",
        }
        raw_segments = asr_result.get("segments") or []
        asr_segments = []
        for seg in raw_segments:
            if float(seg.get("no_speech_prob", 0.0)) > 0.65:
                continue
            seg_txt = (seg.get("text") or "").strip()
            norm_txt = seg_txt.lower().strip(" .,!?")
            if norm_txt in hallucination_phrases or seg_txt in hallucination_phrases:
                continue
            seg_words = [w.lower().strip(".,!?") for w in seg_txt.split() if any(c.isalnum() for c in w)]
            if len(seg_words) >= 4 and len(set(seg_words)) == 1:
                continue
            asr_segments.append(seg)

        full_transcript = " ".join((seg.get("text") or "").strip() for seg in asr_segments).strip()

        words = [w for w in full_transcript.split() if any(ch.isalnum() for ch in w)]
        word_count = len(words)
        duration_min = max(meta["duration_sec"] / 60.0, 1e-4)
        wpm = word_count / duration_min
        if word_count < 5:
            raise ValueError(
                "No clear speech detected. Please record or upload a presentation with audible speaking."
            )

        face_detected_ratio = (
            float(np.mean([r["detected"] for r in frame_records])) if frame_records else 0.0
        )
        if face_detected_ratio < 0.20:
            raise ValueError(
                "No presenter face detected. Please ensure you are visible on camera with good lighting."
            )

        window_texts: List[str] = []
        for t_start, t_end in windows:
            overlapping = [
                seg["text"].strip()
                for seg in asr_segments
                if float(seg.get("end", 0.0)) >= t_start and float(seg.get("start", 0.0)) <= t_end
            ]
            txt = " ".join(overlapping).strip()
            if not txt:
                txt = full_transcript[:300]
            window_texts.append(txt)

        unique_texts = list(dict.fromkeys(window_texts))
        unique_embs = sbert.encode(unique_texts, convert_to_numpy=True, show_progress_bar=False)
        emb_map = {txt: emb for txt, emb in zip(unique_texts, np.asarray(unique_embs, dtype=np.float32))}
        sem_embeddings = np.stack([emb_map[txt] for txt in window_texts], axis=0)

        clean_topic = (topic_title or "").strip()
        if clean_topic and full_transcript:
            topic_pair = sbert.encode([clean_topic, full_transcript], convert_to_numpy=True, show_progress_bar=False)
            t_vec = np.asarray(topic_pair[0], dtype=np.float32)
            tr_vec = np.asarray(topic_pair[1], dtype=np.float32)
            denom = float(np.linalg.norm(t_vec) * np.linalg.norm(tr_vec)) + 1e-8
            topic_similarity = float(np.clip(np.dot(t_vec, tr_vec) / denom, 0.0, 1.0))
        else:
            topic_similarity = 0.35

        fused_rows: List[np.ndarray] = []
        for idx, (t_start, t_end) in enumerate(windows):
            facial_vec, gaze_vec = _summarize_visual_window(frame_records, t_start, t_end)

            s_idx = int(t_start * sr)
            e_idx = int(t_end * sr)
            chunk = samples[s_idx:e_idx]
            if len(chunk) > 0:
                df_ac = smile.process_signal(chunk, sr)
                ac_vec = np.nan_to_num(df_ac.values[0].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            else:
                ac_vec = np.zeros(n_ac, dtype=np.float32)

            sem_vec = np.nan_to_num(sem_embeddings[idx], nan=0.0, posinf=0.0, neginf=0.0)
            fused = np.concatenate([facial_vec, gaze_vec, ac_vec, sem_vec], axis=0)
            fused_rows.append(fused)

        X = np.vstack(fused_rows).astype(np.float32)
        pitch_idx = 40 + next(
            (i for i, n in enumerate(_ACOUSTIC_NAMES) if "f0semitone" in n.lower() and "stddevnorm" in n.lower()),
            1,
        )
        loud_std_idx = 40 + next(
            (i for i, n in enumerate(_ACOUSTIC_NAMES) if "loudness_sma3_stddevnorm" in n.lower()),
            11,
        )
        avg_loud_std = float(np.mean(X[:, loud_std_idx]))
        volume_steadiness = float(np.clip(1.0 - min(1.0, avg_loud_std), 0.0, 1.0))
        delivery_metrics = {
            "word_count": int(word_count),
            "wpm": round(float(wpm), 1),
            "pause_ratio": round(float(1.0 - speech_ratio), 3),
            "speech_ratio": round(float(speech_ratio), 3),
            "speech_duration_sec": round(float(meta["duration_sec"] * speech_ratio), 1),
            "duration_sec": round(float(meta["duration_sec"]), 1),
            "eye_contact_ratio": round(float(np.mean(X[:, 32 + 4])), 3),
            "downward_gaze_ratio": round(float(np.mean(X[:, 32 + 7])), 3),
            "face_visibility_ratio": round(float(face_detected_ratio), 3),
            "pitch_variability": round(float(np.mean(X[:, pitch_idx])), 4),
            "volume_steadiness": round(volume_steadiness, 3),
            "facial_expressiveness": round(float(np.mean(X[:, 31])), 4),
            "topic_similarity": round(float(topic_similarity), 3),
            "topic_mismatch": bool(topic_similarity < 0.25),
        }
        return {
            "X": X,
            "feature_names": get_feature_names(),
            "windows": windows,
            "duration_sec": meta["duration_sec"],
            "transcript": full_transcript,
            "delivery_metrics": delivery_metrics,
            "quality_metrics": delivery_metrics,
        }
    finally:
        try:
            wav_path.unlink(missing_ok=True)
        except Exception:
            pass

