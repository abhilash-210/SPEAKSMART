import torch, cv2, mediapipe
import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.config import (
    BARS_DIMENSIONS,
    LLM_PROVIDER,
    MODELS_DIR,
    SESSION_PHASES,
    STUDY_GROUPS,
    TEMP_DIR,
    TOPIC_TYPES,
    UPLOAD_DIR,
)
from app.database import (
    assign_balanced_study_group,
    authenticate_user,
    create_auth_token,
    create_organization,
    create_user,
    delete_auth_token,
    get_organization_by_id,
    get_organization_by_join_code,
    get_organization_overview,
    get_session,
    get_session_by_video_filename,
    get_user_by_token,
    init_db,
    list_blinded_sessions,
    list_human_ratings,
    list_participants,
    list_sessions,
    list_user_completed_sessions,
    save_human_rating,
    save_session,
    upsert_participant,
)
from app.pipeline.coaching import generate_coaching
from app.pipeline.evaluation import compute_human_ai_agreement, compute_itt_pilot_summary
from app.pipeline.features import _get_face_mesh, _get_sbert, _get_whisper, extract_multimodal_features, get_smile
from app.pipeline.scoring import ensure_models_loaded, predict_and_explain

app = FastAPI(
    title="SPEAKSMART API",
    description="Explainable Multimodal AI Presentation Coach with 3-Group Pilot Trial, Blinded Human Validation & ITT Analytics",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event():
    init_db()
    ensure_models_loaded()
    get_smile()
    _get_face_mesh()
    _get_whisper()
    _get_sbert()


class ParticipantPayload(BaseModel):
    participant_id: str = Field(..., min_length=1)
    display_name: str = Field(..., min_length=1)
    study_group: str = Field("full_speaksmart")
    status: str = Field("enrolled")
    withdrawal_reason: str = Field("")


class HumanRatingPayload(BaseModel):
    session_id: str
    rater_name: str = Field(..., min_length=1)
    scores: Dict[str, float]
    notes: str = ""


class RegisterPayload(BaseModel):
    account_type: str = Field("individual")
    username: str = Field(..., min_length=2)
    full_name: str = Field(..., min_length=1)
    email: str = Field("")
    password: str = Field(..., min_length=8)
    join_code: str = Field("")
    organization_name: str = Field("")


class LoginPayload(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


def _extract_bearer_token(authorization: Optional[str], token: Optional[str] = None) -> str:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization.split(" ", 1)[1].strip()
    if token:
        return token.strip()
    return ""


def get_current_user(
    authorization: Optional[str] = Header(default=None),
    token: Optional[str] = Query(default=None),
) -> Dict:
    tok = _extract_bearer_token(authorization, token)
    user = get_user_by_token(tok)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required. Please log in.")
    return user


def require_researcher(user: Dict = Depends(get_current_user)) -> Dict:
    if user.get("role") != "researcher":
        raise HTTPException(status_code=403, detail="Researcher access required.")
    return user


def require_reviewer(user: Dict = Depends(get_current_user)) -> Dict:
    if user.get("role") not in ("researcher", "evaluator"):
        raise HTTPException(status_code=403, detail="Expert reviewer access required.")
    return user


@app.post("/api/auth/register")
def register_user(payload: RegisterPayload):
    acct_type = payload.account_type.strip().lower()
    if acct_type not in ("individual", "org_student", "researcher", "evaluator"):
        raise HTTPException(status_code=400, detail="Invalid account_type.")

    role = "student"
    study_group = "full_speaksmart"
    org_id = ""
    org_name = ""

    if acct_type == "individual":
        role = "student"
        study_group = "full_speaksmart"
    elif acct_type == "org_student":
        org = get_organization_by_join_code(payload.join_code)
        if not org:
            raise HTTPException(
                status_code=400,
                detail="Invalid Organization Join Code. Please check with your instructor or organization.",
            )
        role = "student"
        org_id = org["id"]
        org_name = org["name"]
        study_group = assign_balanced_study_group(org_id)
    elif acct_type == "researcher":
        if not payload.organization_name.strip():
            raise HTTPException(status_code=400, detail="Organization Name is required for researchers.")
        try:
            org = create_organization(payload.organization_name, created_by=payload.username.strip().lower())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        role = "researcher"
        study_group = "full_speaksmart"
        org_id = org["id"]
        org_name = org["name"]
    elif acct_type == "evaluator":
        if payload.join_code.strip():
            org = get_organization_by_join_code(payload.join_code)
            if not org:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid Organization Join Code. Please check with your organization.",
                )
        else:
            org = get_organization_by_id("org_default") or {"id": "org_default", "name": "SPEAKSMART Demo Organization"}
        role = "evaluator"
        study_group = "full_speaksmart"
        org_id = org["id"]
        org_name = org["name"]

    try:
        user = create_user(
            username=payload.username,
            full_name=payload.full_name,
            password=payload.password,
            role=role,
            study_group=study_group,
            email=payload.email,
            account_type=acct_type,
            organization_id=org_id,
            organization_name=org_name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if acct_type == "org_student":
        upsert_participant(
            participant_id=user["username"].upper(),
            display_name=user["full_name"],
            study_group=study_group,
        )

    token = create_auth_token(user["user_id"])
    return {"token": token, "user": user}


@app.post("/api/auth/login")
def login_user(payload: LoginPayload):
    user = authenticate_user(payload.username, payload.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    token = create_auth_token(user["user_id"])
    return {"token": token, "user": user}


@app.post("/api/auth/logout")
def logout_user(authorization: Optional[str] = Header(default=None)):
    tok = _extract_bearer_token(authorization)
    if tok:
        delete_auth_token(tok)
    return {"ok": True}


@app.get("/api/auth/me")
def get_me(user: Dict = Depends(get_current_user)):
    return {"user": user}


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "service": "SPEAKSMART",
        "llm_provider": LLM_PROVIDER,
        "bars_dimensions": BARS_DIMENSIONS,
    }


@app.post("/api/participants")
def create_or_update_participant(payload: ParticipantPayload, user: Dict = Depends(require_researcher)):
    if payload.study_group not in STUDY_GROUPS:
        raise HTTPException(status_code=400, detail=f"study_group must be one of {STUDY_GROUPS}")
    if payload.status not in ("enrolled", "completed", "withdrawn"):
        raise HTTPException(status_code=400, detail="status must be enrolled, completed, or withdrawn")
    return upsert_participant(
        participant_id=payload.participant_id.strip(),
        display_name=payload.display_name.strip(),
        study_group=payload.study_group,
        status=payload.status,
        withdrawal_reason=payload.withdrawal_reason.strip(),
    )


@app.get("/api/participants")
def get_participants(user: Dict = Depends(require_researcher)):
    return {"participants": list_participants()}


@app.post("/api/analyze")
async def analyze_presentation(
    video: UploadFile = File(...),
    participant_id: str = Form("P01"),
    display_name: str = Form("Student Presenter"),
    study_group: str = Form("full_speaksmart"),
    session_phase: str = Form("practice"),
    topic_type: str = Form("practiced"),
    topic_title: str = Form("My Presentation"),
    user: Dict = Depends(get_current_user),
):
    if user.get("role") != "researcher":
        participant_id = user["username"].upper()
        display_name = user.get("full_name") or user["username"]
        study_group = user.get("study_group") or "full_speaksmart"

    phase_aliases = {"pre": "pretest", "post": "posttest"}
    session_phase = phase_aliases.get(session_phase.strip().lower(), session_phase.strip().lower())
    if study_group not in STUDY_GROUPS:
        raise HTTPException(status_code=400, detail=f"Invalid study_group: {study_group}")
    if session_phase not in SESSION_PHASES:
        raise HTTPException(status_code=400, detail=f"Invalid session_phase: {session_phase}")
    if topic_type not in TOPIC_TYPES:
        raise HTTPException(status_code=400, detail=f"Invalid topic_type: {topic_type}")

    # Ensure participant is logged in ITT registry (Gap 3)
    upsert_participant(
        participant_id=participant_id.strip(),
        display_name=display_name.strip(),
        study_group=study_group,
    )

    ext = Path(video.filename or "upload.mp4").suffix.lower()
    if ext not in (".mp4", ".webm", ".mov", ".mkv", ".avi"):
        # Log failed upload transparently under ITT policy (Gap 3)
        failed = save_session(
            {
                "user_id": user["user_id"],
                "participant_id": participant_id.strip(),
                "study_group": study_group,
                "session_phase": session_phase,
                "topic_type": topic_type,
                "topic_title": topic_title.strip(),
                "video_filename": video.filename or "",
                "status": "failed_validation",
                "error_message": f"Unsupported video format '{ext}'. Please upload MP4 or WebM.",
            }
        )
        raise HTTPException(status_code=400, detail=failed["error_message"])

    safe_name = f"{uuid.uuid4().hex[:10]}{ext}"
    saved_path = UPLOAD_DIR / safe_name
    with saved_path.open("wb") as buf:
        shutil.copyfileobj(video.file, buf)

    try:
        extracted = extract_multimodal_features(saved_path, TEMP_DIR, topic_title=topic_title.strip())
        scored = predict_and_explain(
            extracted["X"], quality_metrics=extracted.get("quality_metrics")
        )
        coaching = generate_coaching(
            study_group=study_group,
            topic_title=topic_title.strip(),
            scores=scored["scores"],
            shap_explanations=scored["shap_explanations"],
            topic_mismatch=scored.get("topic_mismatch", False),
        )

        record = save_session(
            {
                "user_id": user["user_id"],
                "participant_id": participant_id.strip(),
                "study_group": study_group,
                "session_phase": session_phase,
                "topic_type": topic_type,
                "topic_title": topic_title.strip(),
                "video_filename": safe_name,
                "duration_sec": extracted["duration_sec"],
                "windows_analyzed": len(extracted["windows"]),
                "status": "completed",
                "transcript": extracted["transcript"],
                "scores": scored["scores"],
                "shap_explanations": scored["shap_explanations"],
                "modality_contributions": scored["modality_contributions"],
                "coaching": coaching,
                "model_mode": scored["model_mode"],
            }
        )

        # Apply group-aware visibility to the participant-facing response
        response = dict(record)
        response["delivery_metrics"] = extracted.get("delivery_metrics", {})
        response["topic_mismatch"] = scored.get("topic_mismatch", False)
        if study_group == "waitlist":
            response["scores_hidden_for_trial"] = True
            response["visible_scores"] = {}
            response["visible_shap"] = {}
            response["visible_modalities"] = {}
        elif study_group == "generic_control":
            response["scores_hidden_for_trial"] = False
            response["visible_scores"] = record["scores"]
            response["visible_shap"] = {}
            response["visible_modalities"] = {}
        else:
            response["scores_hidden_for_trial"] = False
            response["visible_scores"] = record["scores"]
            response["visible_shap"] = record["shap_explanations"]
            response["visible_modalities"] = record["modality_contributions"]
        return response

    except ValueError as val_exc:
        save_session(
            {
                "user_id": user["user_id"],
                "participant_id": participant_id.strip(),
                "study_group": study_group,
                "session_phase": session_phase,
                "topic_type": topic_type,
                "topic_title": topic_title.strip(),
                "video_filename": safe_name,
                "status": "failed_validation",
                "error_message": str(val_exc),
            }
        )
        raise HTTPException(status_code=400, detail=str(val_exc))
    except Exception as exc:
        # Log processing failures transparently for ITT accounting (Gap 3)
        save_session(
            {
                "user_id": user["user_id"],
                "participant_id": participant_id.strip(),
                "study_group": study_group,
                "session_phase": session_phase,
                "topic_type": topic_type,
                "topic_title": topic_title.strip(),
                "video_filename": safe_name,
                "status": "processing_error",
                "error_message": str(exc),
            }
        )
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}")


@app.get("/api/sessions")
def get_all_sessions(user: Dict = Depends(get_current_user)):
    if user.get("role") == "researcher":
        return {"sessions": list_sessions()}
    return {"sessions": list_sessions(user_id=user["user_id"])}


@app.get("/api/sessions/{session_id}")
def get_one_session(session_id: str, user: Dict = Depends(get_current_user)):
    rec = get_session(session_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Session not found")
    if user.get("role") != "researcher" and rec.get("user_id") != user["user_id"]:
        raise HTTPException(status_code=403, detail="Access denied.")
    return rec


@app.get("/api/organization/overview")
def organization_overview(user: Dict = Depends(require_researcher)):
    return get_organization_overview(user.get("organization_id") or "org_default")


@app.get("/api/videos/{filename}")
def serve_video(filename: str, user: Dict = Depends(get_current_user)):
    safe_name = Path(filename).name
    sess = get_session_by_video_filename(safe_name)
    if not sess:
        by_id = get_session(safe_name)
        if by_id and by_id.get("video_filename"):
            sess = by_id
            safe_name = Path(by_id["video_filename"]).name
    if user.get("role") not in ("researcher", "evaluator"):
        if not sess or sess.get("user_id") != user["user_id"]:
            raise HTTPException(status_code=403, detail="Access denied.")
    path = UPLOAD_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Video file not found")
    return FileResponse(str(path))


@app.get("/api/progress/me")
def get_my_progress(user: Dict = Depends(get_current_user)):
    sessions = list_user_completed_sessions(user["user_id"])
    timeline = [
        {
            "session_id": s["session_id"],
            "created_at": s["created_at"],
            "topic_title": s["topic_title"],
            "session_phase": s["session_phase"],
            "scores": s["scores"],
        }
        for s in sessions
    ]
    if not sessions:
        return {
            "user_id": user["user_id"],
            "total_completed": 0,
            "sessions": [],
            "baseline": {},
            "latest": {},
            "deltas": {},
        }
    baseline = sessions[0]["scores"] or {}
    latest = sessions[-1]["scores"] or {}
    deltas = {
        dim: round(float(latest.get(dim, 0.0)) - float(baseline.get(dim, 0.0)), 2)
        for dim in BARS_DIMENSIONS
    }
    return {
        "user_id": user["user_id"],
        "total_completed": len(sessions),
        "sessions": timeline,
        "baseline": baseline,
        "latest": latest,
        "deltas": deltas,
    }


@app.get("/api/validation/blinded-sessions")
@app.get("/api/blinded/queue")
def get_blinded_sessions(user: Dict = Depends(require_reviewer)):
    return {"sessions": list_blinded_sessions()}


@app.post("/api/validation/human-rating")
@app.post("/api/blinded/rate")
def submit_human_rating(payload: HumanRatingPayload, user: Dict = Depends(require_reviewer)):
    session = get_session(payload.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    cleaned_scores: Dict[str, float] = {}
    for dim in BARS_DIMENSIONS:
        if dim not in payload.scores:
            raise HTTPException(status_code=400, detail=f"Missing score for '{dim}'")
        val = float(payload.scores[dim])
        if not (1.0 <= val <= 5.0):
            raise HTTPException(status_code=400, detail=f"Score for '{dim}' must be between 1.0 and 5.0")
        cleaned_scores[dim] = round(val, 2)

    saved = save_human_rating(
        session_id=payload.session_id,
        rater_name=payload.rater_name.strip(),
        scores=cleaned_scores,
        notes=payload.notes.strip(),
    )
    if user.get("role") == "evaluator":
        return {"rating": saved}
    return {"rating": saved, "agreement": compute_human_ai_agreement(list_human_ratings())}


@app.get("/api/validation/agreement")
def get_validation_agreement(user: Dict = Depends(require_researcher)):
    return compute_human_ai_agreement(list_human_ratings())


@app.get("/api/study/itt-summary")
def get_study_itt_summary(user: Dict = Depends(require_researcher)):
    return compute_itt_pilot_summary(list_participants(), list_sessions())


def _build_ieee_export_payload() -> Dict:
    meta_path = MODELS_DIR / "model_meta.json"
    model_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "model_test_metrics": model_meta.get("speaker_independent_test_metrics", {}),
        "model_meta": {
            "model_mode": model_meta.get("model_mode"),
            "cv_strategy": model_meta.get("cv_strategy"),
            "n_features": model_meta.get("n_features"),
            "n_windows": model_meta.get("n_windows"),
            "n_speakers": model_meta.get("n_speakers"),
        },
        "itt_summary": compute_itt_pilot_summary(list_participants(), list_sessions()),
        "human_ai_validation": compute_human_ai_agreement(list_human_ratings()),
    }


@app.get("/api/analytics")
def get_analytics(user: Dict = Depends(require_researcher)):
    return _build_ieee_export_payload()


@app.get("/api/analytics/export")
def export_analytics(user: Dict = Depends(require_researcher)):
    payload = _build_ieee_export_payload()
    return JSONResponse(
        content=payload,
        headers={"Content-Disposition": 'attachment; filename="speaksmart_ieee_study_export.json"'},
    )


@app.get("/api/coaching/test")
def test_coaching_endpoint():
    sample_scores = {
        "Topic": 4.2,
        "Content": 4.0,
        "Clarity": 3.8,
        "Voice & Talk": 3.6,
        "Eye Contact": 2.4,
        "Nonverbal Expressiveness": 3.5,
        "Overall Rating": 3.6,
    }
    sample_shap = {
        "Eye Contact": [
            {"feature": "gaze_downward_ratio", "label": "Gaze: Downward Ratio", "shap_value": -0.74, "direction": "negative"},
            {"feature": "gaze_fixation_stability", "label": "Gaze: Fixation Stability", "shap_value": -0.68, "direction": "negative"},
            {"feature": "gaze_saccade_rate", "label": "Gaze: Saccade Rate", "shap_value": 0.12, "direction": "positive"},
        ],
        "Voice & Talk": [
            {"feature": "acoustic_loudness_sma3_amean", "label": "Voice (loudness)", "shap_value": 0.21, "direction": "positive"},
            {"feature": "acoustic_F0semitoneFrom27.5Hz_sma3nz_stddevNorm", "label": "Voice (F0semitoneFrom27.5Hz)", "shap_value": -0.15, "direction": "negative"},
        ],
        "Overall Rating": [
            {"feature": "gaze_downward_ratio", "label": "Gaze: Downward Ratio", "shap_value": -0.35, "direction": "negative"},
            {"feature": "facial_expressiveness_energy", "label": "Facial: Expressiveness Energy", "shap_value": 0.24, "direction": "positive"},
        ],
    }
    coaching = generate_coaching(
        study_group="full_speaksmart",
        topic_title="Explainable AI in Healthcare",
        scores=sample_scores,
        shap_explanations=sample_shap,
    )
    return {
        "llm_provider": LLM_PROVIDER,
        "sample_scores": sample_scores,
        "coaching": coaching,
    }

