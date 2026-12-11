import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import shap
import xgboost as xgb
from xgboost import XGBRegressor

from app.config import BARS_DIMENSIONS, MODELS_DIR
from app.pipeline.features import get_feature_names, get_modality_slices

_MODELS: Dict[str, XGBRegressor] = {}
_EXPLAINERS: Dict[str, shap.TreeExplainer] = {}
_MODEL_META: Dict[str, Any] = {}


def _dim_slug(dim: str) -> str:
    return dim.lower().replace(" ", "_").replace("&", "and")


def _pretty_feature_name(raw: str) -> str:
    low = raw.lower()
    if raw.startswith("gaze_"):
        if raw == "gaze_fixation_stability":
            return "Steady Camera Eye Contact"
        if raw == "gaze_downward_ratio":
            return "Looking Down at Notes"
        if raw in ("gaze_saccade_rate", "gaze_dispersion"):
            return "Eye Focus & Movement"
        return "Gaze Alignment"

    if raw.startswith("facial_"):
        if raw == "facial_face_detected_ratio" or "nose_" in low or "face_scale" in low:
            return "Camera Framing & Visibility"
        if "smile_ratio" in low:
            return "Facial Warmth & Smiling"
        if "mouth_open" in low:
            return "Speech Articulation"
        if "eyebrow_raise" in low:
            return "Eyebrow Expressiveness"
        if any(k in low for k in ("head_yaw", "head_pitch", "head_roll")):
            return "Head Posture & Alignment"
        if "motion_velocity" in low or "expressiveness_energy" in low:
            return "Natural Movement & Energy"
        if raw == "facial_blink_rate_proxy":
            return "Blink Rate"
        if "_ear_" in low:
            return "Eye Openness"
        if "asym" in low:
            return "Facial Balance & Symmetry"
        return "Facial Expression"

    if raw.startswith("acoustic_"):
        if "f0semitone" in low:
            return "Vocal Pitch & Tone"
        if "loudness" in low:
            return "Voice Volume & Projection"
        if "mfcc" in low:
            return "Voice Quality & Clarity"
        if "jitter" in low or "shimmer" in low:
            return "Voice Steadiness"
        if any(k in low for k in ("voicedsegments", "unvoiced", "pause")):
            return "Speaking Pace & Pauses"
        if any(k in low for k in ("alpharatio", "hammarberg", "spectral", "slope", "flux")):
            return "Vocal Warmth & Resonance"
        return "Voice Delivery Dynamics"

    if raw.startswith("semantic_"):
        return "Spoken Content & Structure"

    return raw


def generate_bootstrap_dataset(
    n_samples: int = 900, seed: int = 42
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Generate a structured synthetic bootstrap dataset aligned with the exact 512-D
    multimodal feature layout so all 7 XGBoost models and TreeSHAP run end-to-end
    before real labeled student videos are collected.
    """
    rng = np.random.default_rng(seed)
    feat_names = get_feature_names()
    slices = get_modality_slices()
    n_features = len(feat_names)

    X = rng.normal(0.0, 0.35, size=(n_samples, n_features)).astype(np.float32)

    # Set realistic ranges for interpretable facial & gaze columns
    X[:, 0] = rng.uniform(0.6, 1.0, n_samples)   # face_detected_ratio
    X[:, 1] = rng.uniform(0.28, 0.52, n_samples) # smile_ratio_mean
    X[:, 10] = rng.uniform(0.01, 0.08, n_samples) # eyebrow_raise_std
    X[:, 12] = rng.uniform(0.01, 0.14, n_samples) # head_yaw_std
    X[:, 17] = rng.uniform(0.002, 0.04, n_samples) # motion_velocity_mean
    X[:, 31] = rng.uniform(0.05, 0.35, n_samples) # expressiveness_energy

    g0 = slices["Gaze"][0]
    X[:, g0 + 0] = rng.uniform(-0.35, 0.35, n_samples) # gaze_horiz_mean
    X[:, g0 + 2] = rng.uniform(-0.20, 0.35, n_samples) # gaze_vert_mean
    X[:, g0 + 4] = rng.uniform(0.25, 0.98, n_samples)  # gaze_fixation_stability
    X[:, g0 + 5] = rng.uniform(0.02, 0.45, n_samples)  # gaze_saccade_rate
    X[:, g0 + 6] = rng.uniform(0.02, 0.35, n_samples)  # gaze_dispersion
    X[:, g0 + 7] = rng.uniform(0.0, 0.95, n_samples)   # gaze_downward_ratio

    a0, a1 = slices["Acoustic"]
    s0, s1 = slices["Semantic"]

    # Create latent behavioral signals per modality
    facial_sig = (
        1.2 * (X[:, 0] - 0.75)
        + 2.5 * (X[:, 1] - 0.38)
        + 3.0 * (X[:, 31] - 0.16)
        - 2.0 * np.abs(X[:, 12] - 0.05)
    )
    gaze_sig = (
        2.4 * (X[:, g0 + 4] - 0.6)
        - 2.2 * X[:, g0 + 7]
        - 1.6 * X[:, g0 + 5]
        - 1.8 * X[:, g0 + 6]
        - 1.2 * np.abs(X[:, g0 + 0])
        - 1.0 * np.abs(X[:, g0 + 2])
    )
    acoustic_sig = (
        0.9 * X[:, a0]
        + 0.7 * X[:, a0 + 1]
        + 0.8 * X[:, a0 + 10]
        - 0.6 * np.abs(X[:, a0 + 11])
        + 0.5 * X[:, a0 + 20]
    )
    semantic_sig = (
        0.9 * X[:, s0]
        + 0.8 * X[:, s0 + 1]
        + 0.7 * X[:, s0 + 2]
        + 0.6 * X[:, s0 + 3]
        - 0.5 * X[:, s0 + 4]
    )

    def scale_bars(raw_signal: np.ndarray) -> np.ndarray:
        norm = (raw_signal - np.mean(raw_signal)) / (np.std(raw_signal) + 1e-6)
        y = 3.2 + 0.75 * norm + rng.normal(0.0, 0.18, size=n_samples)
        return np.clip(y, 1.0, 5.0).astype(np.float32)

    y_dict = {
        "Topic": scale_bars(0.75 * semantic_sig + 0.15 * acoustic_sig + 0.10 * gaze_sig),
        "Content": scale_bars(0.80 * semantic_sig + 0.10 * acoustic_sig + 0.10 * facial_sig),
        "Clarity": scale_bars(0.55 * acoustic_sig + 0.30 * semantic_sig + 0.15 * facial_sig),
        "Voice & Talk": scale_bars(0.78 * acoustic_sig + 0.12 * facial_sig + 0.10 * semantic_sig),
        "Eye Contact": scale_bars(0.82 * gaze_sig + 0.10 * facial_sig + 0.08 * semantic_sig),
        "Nonverbal Expressiveness": scale_bars(0.70 * facial_sig + 0.18 * gaze_sig + 0.12 * acoustic_sig),
    }
    y_dict["Overall Rating"] = np.clip(
        0.22 * y_dict["Voice & Talk"]
        + 0.20 * y_dict["Clarity"]
        + 0.18 * y_dict["Nonverbal Expressiveness"]
        + 0.15 * y_dict["Eye Contact"]
        + 0.15 * y_dict["Content"]
        + 0.10 * y_dict["Topic"]
        + rng.normal(0.0, 0.08, size=n_samples),
        1.0,
        5.0,
    ).astype(np.float32)
    return X, y_dict


def train_and_save_bootstrap_models() -> Dict[str, Any]:
    X, y_dict = generate_bootstrap_dataset()
    feat_names = get_feature_names()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for dim in BARS_DIMENSIONS:
        model = XGBRegressor(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.75,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X, y_dict[dim])
        model.save_model(str(MODELS_DIR / f"xgb_{_dim_slug(dim)}.json"))

    meta = {
        "model_mode": "bootstrap",
        "n_features": len(feat_names),
        "feature_names": feat_names,
        "note": "Bootstrap prototype weights. Run train_models.py with real student videos to train production models.",
    }
    (MODELS_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    reload_models()
    return meta


def reload_models() -> None:
    global _MODELS, _EXPLAINERS, _MODEL_META
    _MODELS = {}
    _EXPLAINERS = {}

    meta_path = MODELS_DIR / "model_meta.json"
    if not meta_path.exists():
        train_and_save_bootstrap_models()
        return

    _MODEL_META = json.loads(meta_path.read_text(encoding="utf-8"))
    if _MODEL_META.get("n_features") != len(get_feature_names()):
        train_and_save_bootstrap_models()
        return
    for dim in BARS_DIMENSIONS:
        path = MODELS_DIR / f"xgb_{_dim_slug(dim)}.json"
        if not path.exists():
            train_and_save_bootstrap_models()
            return
        m = XGBRegressor()
        m.load_model(str(path))
        _MODELS[dim] = m
        _EXPLAINERS[dim] = m.get_booster()


def ensure_models_loaded() -> None:
    if not _MODELS:
        reload_models()


def _calibrate_scores(
    raw_scores: Dict[str, float], qm: Dict[str, Any]
) -> Dict[str, float]:
    """
    Calibrate the 7 XGBoost BARS predictions against observable delivery_metrics
    so off-topic, sparse, monotone, or downward-gaze deliveries span the full 1.0-5.0 range.
    """
    sim = float(qm.get("topic_similarity", 0.35))
    wc = float(qm.get("word_count", 25))
    wpm = float(qm.get("wpm", 130.0))
    sr = float(qm.get("speech_ratio", 0.70))
    face_det = float(qm.get("face_visibility_ratio", qm.get("face_detected_ratio", 0.90)))
    fix = float(qm.get("eye_contact_ratio", qm.get("avg_fixation_stability", 0.55)))
    down = float(qm.get("downward_gaze_ratio", qm.get("avg_downward_ratio", 0.15)))
    pitch_std = float(qm.get("pitch_variability", qm.get("avg_pitch_std", 0.15)))
    vol_steady = float(qm.get("volume_steadiness", 0.75))
    expr = float(qm.get("facial_expressiveness", qm.get("avg_expr_energy", 0.12)))

    sim_norm = float(np.clip((sim - 0.08) / 0.45, 0.0, 1.0))
    wc_topic = min(1.0, wc / 25.0)
    wc_content = min(1.0, wc / 35.0)

    if wpm < 110.0:
        wpm_penalty = min(1.0, (110.0 - wpm) / 55.0)
    elif wpm > 160.0:
        wpm_penalty = min(1.0, (wpm - 160.0) / 55.0)
    else:
        wpm_penalty = 0.0
    wpm_score = 1.0 - wpm_penalty
    sr_score = float(np.clip((sr - 0.15) / 0.65, 0.0, 1.0))
    pitch_score = float(np.clip(pitch_std / 0.20, 0.0, 1.0))

    eye_score = float(np.clip(fix - 0.65 * down, 0.0, 1.0))
    expr_norm = float(np.clip(expr / 0.18, 0.0, 1.0))

    topic_anchor = 1.2 + 3.5 * (0.75 * sim_norm + 0.25 * wc_topic)
    content_anchor = 1.2 + 3.5 * (0.50 * sim_norm + 0.50 * wc_content)
    if sim < 0.25:
        # Enforce clear Topic/Content drop on off-topic speeches (1.2-2.5)
        topic_anchor = min(topic_anchor, 1.2 + 3.2 * sim)
        content_anchor = min(content_anchor, 1.4 + 3.0 * sim)

    anchors = {
        "Topic": topic_anchor,
        "Content": content_anchor,
        "Clarity": 1.25 + 3.45 * (0.55 * wpm_score + 0.45 * sr_score),
        "Voice & Talk": 1.25 + 3.45 * (0.40 * wpm_score + 0.25 * sr_score + 0.20 * pitch_score + 0.15 * vol_steady),
        "Eye Contact": 1.50 + 3.30 * eye_score,
        "Nonverbal Expressiveness": 1.45 + 3.20 * (0.35 * face_det + 0.65 * expr_norm),
    }

    calibrated: Dict[str, float] = {}
    for dim, anchor in anchors.items():
        xgb_val = float(raw_scores.get(dim, 3.0))
        blended = 0.20 * xgb_val + 0.80 * anchor
        calibrated[dim] = round(float(np.clip(blended, 1.0, 5.0)), 2)

    analytic_mean = float(np.mean(list(calibrated.values())))
    raw_overall = float(raw_scores.get("Overall Rating", analytic_mean))
    calibrated["Overall Rating"] = round(
        float(np.clip(0.20 * raw_overall + 0.80 * analytic_mean, 1.0, 5.0)), 2
    )
    return calibrated


def predict_and_explain(
    X: np.ndarray, quality_metrics: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Predict all 7 BARS dimensions across 2-second windows, aggregate to presentation-level
    scores (1.0 - 5.0), and compute TreeSHAP local feature attributions and modality shares.
    """
    ensure_models_loaded()
    feat_names = get_feature_names()
    slices = get_modality_slices()

    scores: Dict[str, float] = {}
    shap_explanations: Dict[str, List[Dict[str, Any]]] = {}
    modality_contributions: Dict[str, Dict[str, float]] = {}

    for dim in BARS_DIMENSIONS:
        model = _MODELS[dim]
        explainer = _EXPLAINERS[dim]

        preds = np.clip(model.predict(X), 1.0, 5.0)
        scores[dim] = round(float(np.mean(preds)), 2)

        # TreeSHAP attributions averaged across windows
        sv = explainer.predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
        sv = np.asarray(sv, dtype=np.float32)
        if sv.ndim == 1:
            mean_sv = sv
            abs_sv = np.abs(sv)
        else:
            mean_sv = np.mean(sv, axis=0)
            abs_sv = np.mean(np.abs(sv), axis=0)

        # Aggregate & deduplicate SHAP attributions by plain-English label, top 5 distinct drivers
        grouped_impacts: Dict[str, float] = {}
        grouped_rep_feat: Dict[str, Tuple[str, float]] = {}
        for idx, raw_name in enumerate(feat_names):
            label = _pretty_feature_name(raw_name)
            impact = float(mean_sv[idx])
            grouped_impacts[label] = grouped_impacts.get(label, 0.0) + impact
            prev = grouped_rep_feat.get(label)
            if prev is None or abs(impact) > prev[1]:
                grouped_rep_feat[label] = (raw_name, abs(impact))

        top_drivers = sorted(
            grouped_impacts.items(),
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )[:5]
        drivers = [
            {
                "feature": grouped_rep_feat[label][0],
                "label": label,
                "shap_value": round(impact, 4),
                "direction": "positive" if impact >= 0 else "negative",
            }
            for label, impact in top_drivers
        ]
        shap_explanations[dim] = drivers

        # Modality-level relative contribution percentages (matching Table III of base paper)
        mod_totals = {}
        for mod_name, (a, b) in slices.items():
            mod_totals[mod_name] = float(np.sum(abs_sv[a:b]))
        grand_total = sum(mod_totals.values()) + 1e-9
        modality_contributions[dim] = {
            k: round(100.0 * v / grand_total, 1) for k, v in mod_totals.items()
        }

    topic_mismatch = False
    if quality_metrics:
        scores = _calibrate_scores(scores, quality_metrics)
        topic_mismatch = bool(quality_metrics.get("topic_mismatch", float(quality_metrics.get("topic_similarity", 0.35)) < 0.25))

    return {
        "scores": scores,
        "topic_mismatch": topic_mismatch,
        "shap_explanations": shap_explanations,
        "modality_contributions": modality_contributions,
        "model_mode": _MODEL_META.get("model_mode", "bootstrap"),
    }
