# SPEAKSMART — Explainable Multimodal AI Presentation Coach

**An end-to-end multimodal presentation assessment, plain-English explainable AI coaching, and randomized controlled trial (RCT) evaluation platform.**

---

## 2. Technology and Project Badges

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18.3-61DAFB?logo=react&logoColor=black)
![Vite](https://img.shields.io/badge/Vite-5.4-646CFF?logo=vite&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6%20CUDA-EE4C2C?logo=pytorch&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2%20TreeSHAP-1565C0)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.21-00796B)
![openSMILE](https://img.shields.io/badge/openSMILE-eGeMAPSv02-455A64)
![Whisper](https://img.shields.io/badge/OpenAI%20Whisper-base-412991)
![Google Gemini](https://img.shields.io/badge/Google%20Gemini-3.5--flash--lite-4285F4?logo=googlegemini&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-3-003B57?logo=sqlite&logoColor=white)

---

## 3. Table of Contents

1. [Project Title and Professional Tagline](#speaksmart--explainable-multimodal-ai-presentation-coach)
2. [Technology and Project Badges](#2-technology-and-project-badges)
3. [Table of Contents](#3-table-of-contents)
4. [Project Overview](#4-project-overview)
5. [Problem Statement](#5-problem-statement)
6. [Project Objectives](#6-project-objectives)
7. [Key Features](#7-key-features)
8. [System Architecture](#8-system-architecture)
9. [Technology Stack](#9-technology-stack)
10. [Project Directory Structure](#10-project-directory-structure)
11. [System Workflow and Module Explanations](#11-system-workflow-and-module-explanations)
12. [Installation and Prerequisites](#12-installation-and-prerequisites)
13. [Environment Configuration](#13-environment-configuration)
14. [Step-by-Step Execution Instructions](#14-step-by-step-execution-instructions)
15. [Application Screenshots](#15-application-screenshots)
16. [API Documentation](#16-api-documentation)
17. [Database Design and Schema](#17-database-design-and-schema)
18. [Important Technical Implementations](#18-important-technical-implementations)
19. [Testing and Results](#19-testing-and-results)
20. [Limitations](#20-limitations)
21. [Future Enhancements](#21-future-enhancements)
22. [Individual and Team Contributions](#22-individual-and-team-contributions)
23. [License and Acknowledgements](#23-license-and-acknowledgements)

---

## 4. Project Overview

SPEAKSMART is a full-stack multimodal presentation coaching and empirical evaluation platform built for both individual student self-practice and institutional randomized controlled trials (RCTs). Given a recorded `.mp4`, `.webm`, or `.mov` presentation—or a live recording captured directly in the browser—SPEAKSMART extracts synchronized visual, eye-gaze, acoustic, and semantic features across 2-second sliding windows (`512` features per window), predicts continuous `1.0–5.0` Behavioral Anchored Rating Scale (BARS) scores across seven presentation dimensions, explains every score in plain English via native XGBoost TreeSHAP (`pred_contribs=True`), and generates actionable **GROW** (**Goal**, **Reality**, **Options**, **Will**) coaching plans using Google Gemini (with a deterministic offline fallback).

Beyond individual coaching, SPEAKSMART directly operationalizes solutions for three methodological gaps identified in recent multimodal presentation coaching literature (**Suen & Hung, *IEEE Transactions on Learning Technologies*, 2026**):

1. **Gap 1 — Controlled Trial & Topic-Transfer Tracking**: Implements a three-arm randomized pilot design (`full_speaksmart`, `generic_control`, `waitlist`) with balanced automatic group assignment via organization join codes, plus explicit `session_phase` (`pretest`, `practice`, `posttest`) and `topic_type` (`practiced` vs. `unfamiliar`) tracking.
2. **Gap 2 — Blinded Independent Human Validation**: Provides an anonymized `BLD-XXXXXX` review queue for independent human evaluators that hides participant identities, study groups, and AI scores, and computes live AI-vs-Human agreement metrics (`MAE`, `RMSE`, `R²`, `Spearman ρ`, `ICC(2,1)`, and Bland–Altman bias with 95% Limits of Agreement).
3. **Gap 3 — Intention-to-Treat (ITT) & Attrition Transparency**: Permanently retains all enrolled participants, `failed_validation` attempts, `processing_error` events, and withdrawn participants (`status = "withdrawn"` with `withdrawal_reason`) in SQLite, computing attrition rates and baseline-adjusted ANCOVA (`posttest ~ pretest + C(study_group)`).

---

## 5. Problem Statement

Students preparing for technical presentations, project defenses, and job interviews rarely receive timely, structured, and objective feedback on *both* verbal content and nonverbal delivery. Existing automated speaking tools often suffer from four practical and methodological limitations:

1. **Opaque "Black-Box" Scoring**: Single numerical scores without interpretable feature-level explanations leave speakers guessing *what* to improve.
2. **Inflated Scores on Low-Effort Inputs**: Pipelines without strict audiovisual quality gates or topic-relevance checks can assign default mid-range scores (`~2.5–3.0`) to silent, blank-camera, or completely off-topic recordings.
3. **Coarse Eye-Contact Heuristics**: Simple radial gaze thresholds fail to distinguish looking directly at the webcam lens from reading notes slightly below the lens.
4. **Research Evaluation Gaps**: Educational AI prototypes often lack built-in support for randomized control arms, blinded expert validation, and transparent Intention-to-Treat attrition accounting.

---

## 6. Project Objectives

1. **Build a Synchronized 512-D Multimodal Pipeline**: Fuse Facial (`32-D`), Geometric Gaze (`8-D`), Acoustic (`88-D`), and Semantic (`384-D`) cues across 2-second sliding windows with 50% overlap.
2. **Enforce Strict Audiovisual Quality Gates**: Reject recordings that are too short (`< 5.0s`), silent (`RMS < 0.003` or `< 2.0s` voiced speech or `< 5` non-hallucinated words), or missing a visible presenter (`< 20%` face detection) with HTTP `400` while logging `failed_validation` for ITT accounting.
3. **Deliver Calibrated, Plain-English Explainability**: Combine 7 trained XGBoost regressors with observable delivery calibration (`WPM`, eye contact %, topic similarity, pitch variability) and deduplicated native TreeSHAP drivers (`pred_contribs=True`) mapped to human-friendly labels.
4. **Provide Role-Isolated Web Workspaces**: Support **Individual Learners**, **Organization Students** (auto-randomized via join code), **Blinded Evaluators**, and **Researchers** with salted `PBKDF2-HMAC-SHA256` authentication and strict per-user data privacy.
5. **Enable Reproducible IEEE Study Exports**: Provide a one-click JSON export (`/api/analytics/export`) containing model metrics, ITT participant flow, ANCOVA statistics, and AI-vs-Human agreement tables.

---

## 7. Key Features

### Multimodal AI Coaching & Quality Gates
- **512-D Feature Fusion**: MediaPipe FaceMesh (`478` landmarks), 8-D geometric iris-to-eyelid gaze proxies, openSMILE `eGeMAPSv02` (`88-D`), and Whisper (`base`) → `all-MiniLM-L6-v2` (`384-D`).
- **Strict Input Validation**: Rejects `< 5.0s` clips, silent/mic-off videos, Whisper silence hallucinations (`no_speech_prob > 0.65` and common hallucination phrases), and `< 20%` face visibility.
- **Topic-Mismatch Detection**: Computes cosine similarity between the entered `topic_title` and spoken transcript embeddings, flagging `topic_mismatch` and scaling `Topic` / `Content` scores when `< 0.25`.
- **Behavioral Delivery Metrics**: Reports `WPM`, `eye_contact_ratio`, `downward_gaze_ratio`, `topic_similarity`, `pause_ratio`, `pitch_variability`, and `volume_steadiness`.

### Explainable Feedback & GROW Coaching
- **7-BARS Scorecard & Radar Profile**: Interactive cards for `Topic`, `Content`, `Clarity`, `Voice & Talk`, `Eye Contact`, `Nonverbal Expressiveness`, and `Overall Rating` alongside a pure-SVG 7-axis radar chart and statistical KPIs.
- **Plain-English TreeSHAP Drivers**: Native XGBoost `pred_contribs=True` values aggregated by readable label (top 5 distinct drivers per dimension, zero raw `dim_` or `F0semitone` codes) plus 4-modality contribution shares.
- **Gemini GROW Coaching**: Uses `google-genai` (`response_mime_type="application/json"`) to generate warm **Goal**, **Reality**, **Options** (3 tips), and **Will** cards without leaking internal metric names or raw decimals, with automatic offline fallback.
- **Improvement Over Time & PDF Export**: Tracks Baseline vs. Latest scores with `+ / -` deltas (`GET /api/progress/me`) and supports clean `@media print` PDF report export.

### 4-Step Webcam Studio
- **Step 1 — Live Preview**: Mirrored camera feed with head-and-shoulders framing guide and real-time Web Audio `AnalyserNode` microphone level meter (does not auto-record on open).
- **Step 2 — Countdown**: `3 → 2 → 1` visual overlay before capture begins.
- **Step 3 — Active Recording**: `MediaRecorder` `.webm` capture with pulsing `REC MM:SS` timer.
- **Step 4 — Clip Review & Cleanup**: Playback preview (`Use This Recording`, `Re-record`, `Cancel`) with guaranteed `track.stop()` and `AudioContext.close()` hardware cleanup.

### Role-Based Access & Research Evaluation
- **4 Account Types**: `individual`, `org_student`, `researcher`, and `evaluator`.
- **Organization Study Hub**: Researchers generate unique `PREFIX-XXXX` join codes (default demo org: `DEMO-2026`) with one-click copy, 3-group live headcounts, and an enrolled participant roster.
- **Balanced 3-Arm Auto-Randomization**: Organization student signups are automatically balanced across `full_speaksmart`, `generic_control`, and `waitlist`.
- **Blinded Expert Review & Study Analytics**: Dedicated evaluator queue (`BLD-XXXXXX`), 7-dimension `1.0–5.0` sliders, live AI-vs-Human agreement metrics, ITT attrition summary, ANCOVA, and JSON study export.

---

## 8. System Architecture

```mermaid
flowchart TB
    U["React 18 Frontend (Vite + 4-Step Webcam Studio)"] -->|POST /api/analyze + Bearer Token| API["FastAPI Backend (app/main.py)"]
    API --> QG["Quality Gates (preprocess.py): >=5s, VAD RMS >=0.004, >=2s Voiced"]
    QG -->|Fail| ITT_ERR["Log failed_validation in SQLite + HTTP 400"]
    QG -->|Pass| PAR["Concurrent Extraction (features.py)"]
    PAR --> VIS["Visual Branch: MediaPipe 478 Landmarks (32-D Facial + 8-D Gaze)"]
    PAR --> AUD["Audio Branch: FFmpeg 16kHz WAV + openSMILE eGeMAPS (88-D)"]
    PAR --> SEM["Semantic Branch: Whisper Base + MiniLM-L6-v2 (384-D + Topic Sim)"]
    VIS --> FUSE["512-D Window Matrix + Gate Checks (>=5 Words, >=20% Face)"]
    AUD --> FUSE
    SEM --> FUSE
    FUSE --> XGB["7 XGBoost Models + Calibration + Native TreeSHAP (scoring.py)"]
    XGB --> GROW["Gemini 3.5 Flash Lite / Offline GROW Coach (coaching.py)"]
    GROW --> DB["SQLite Database (data/speaksmart.db)"]
    DB --> RES["Role-Filtered Response: Full Coaching / General Guide / Waitlist"]
    DB --> REV["Blinded Expert Review (/api/blinded/queue & /rate)"]
    DB --> AN["ITT & ANCOVA Analytics (/api/analytics & /export)"]
```

---

## 9. Technology Stack

| Category | Technologies & Libraries |
| :--- | :--- |
| **Frontend** | React `18.3.1`, Vite `5.4.8`, `@vitejs/plugin-react`, Web Audio API (`AudioContext`, `AnalyserNode`), `MediaRecorder` API, SVG Radar Visualization, CSS Print Media Queries |
| **Backend** | Python `3.11`, FastAPI `0.165.1`, Uvicorn `0.55.0`, Pydantic, `python-multipart`, `python-dotenv` |
| **Database & Auth** | SQLite 3, `hashlib.pbkdf2_hmac("sha256", ...)` (120,000 iterations), `secrets.token_hex(32)` Bearer tokens |
| **AI/ML & Signal Processing** | PyTorch `2.6.0` (CUDA-enabled when available), XGBoost `3.2.0` (`pred_contribs=True`), MediaPipe `0.10.21`, OpenCV `4.11.0`, openSMILE `2.6.0` (`eGeMAPSv02`), OpenAI Whisper `20250625`, Sentence-Transformers `6.3.0` (`all-MiniLM-L6-v2`), `google-genai` `3.7.0`, scikit-learn `1.9.1`, SciPy `1.17.1`, statsmodels `0.15.0`, pandas `3.0.6`, NumPy `1.26.4` |
| **Tools & Dataset** | FFmpeg (CLI audio extraction), Hugging Face Hub `2.5.0` (`yeray142/first-impressions-v2`), PyArrow `17.0.0`, Git / GitHub |

---

## 10. Project Directory Structure

```text
SPEAKSMART/
├── .gitignore
├── README.md
├── backend/
│   ├── .env.example
│   ├── requirements.txt
│   ├── prepare_hf_dataset.py
│   ├── populate_hf_labels.py
│   ├── train_models.py
│   └── app/
│       ├── __init__.py
│       ├── config.py
│       ├── database.py
│       ├── main.py
│       └── pipeline/
│           ├── __init__.py
│           ├── coaching.py
│           ├── evaluation.py
│           ├── features.py
│           ├── preprocess.py
│           └── scoring.py
├── data/
│   ├── labels_template.csv
│   └── real_labels.csv
├── docs/
│   └── screenshots/
│       ├── analysis-dashboard.png
│       ├── blinded-review.png
│       ├── register.png
│       └── study-analytics.png
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx
│       ├── main.jsx
│       └── styles.css
└── models/
    ├── model_meta.json
    ├── xgb_clarity.json
    ├── xgb_content.json
    ├── xgb_eye_contact.json
    ├── xgb_nonverbal_expressiveness.json
    ├── xgb_overall_rating.json
    ├── xgb_topic.json
    └── xgb_voice_and_talk.json
```

---

## 11. System Workflow and Module Explanations

### Backend Modules (`backend/app/`)
- **`main.py`**: Initializes FastAPI, pre-warms SQLite, XGBoost models, openSMILE, FaceMesh, Whisper, and SBERT on startup, and exposes authentication, organization overview, video upload/analysis, video streaming, personal progress, blinded expert review, and IEEE study analytics endpoints.
- **`config.py`**: Loads environment variables from `backend/.env`, manages data/upload/model directories, and defines `BARS_DIMENSIONS`, `STUDY_GROUPS`, `SESSION_PHASES`, and `TOPIC_TYPES`.
- **`database.py`**: Manages SQLite schema creation and safe column migrations (`organizations`, `users`, `auth_tokens`, `participants`, `sessions`, `human_ratings`), seeds the default `DEMO-2026` organization and `admin` researcher account, handles PBKDF2 password hashing, and performs balanced 3-arm student randomization.
- **`pipeline/preprocess.py`**: Validates video headers (with `cap.grab()` + `CAP_PROP_POS_MSEC` fallback for headerless browser `.webm` streams), extracts 16 kHz mono PCM WAV via FFmpeg, trims the initial 2s onset, and builds 2-second sliding windows (1s stride) filtered by absolute + relative VAD.
- **`pipeline/features.py`**: Runs MediaPipe FaceMesh (`478` landmarks, max width `480px`, `4.0` FPS sampling) concurrently with greedy Whisper transcription (`beam_size=1`), filters silence hallucinations, enforces `< 5` words and `< 20%` face visibility gates, computes MiniLM embeddings + cosine `topic_similarity`, extracts openSMILE `eGeMAPSv02` features, and returns the `N × 512` matrix plus `delivery_metrics`.
- **`pipeline/scoring.py`**: Loads the 7 trained `XGBRegressor` models, computes native TreeSHAP attributions via `explainer.predict(xgb.DMatrix(X), pred_contribs=True)`, aggregates/deduplicates drivers into top 5 plain-English labels per dimension, computes 4-modality shares, and calibrates predictions with `delivery_metrics`.
- **`pipeline/coaching.py`**: Generates structured JSON GROW coaching (`goal`, `reality`, `options`, `will`) using `google-genai` (`gemini-3.5-flash-lite`) or OpenAI (`gpt-4.1`), with clean terminal warnings and automatic offline fallback (`explainable_ai_coach`) when keys or network are unavailable.
- **`pipeline/evaluation.py`**: Computes Gap 2 AI-vs-Human agreement (`MAE`, `RMSE`, `R²`, `Spearman ρ`, `ICC(2,1)`, Bland–Altman bias & 95% LoA) and Gap 3 Intention-to-Treat flow, attrition rate, pre-to-post gains, and baseline-adjusted ANCOVA.

### Frontend (`frontend/src/App.jsx` & `styles.css`)
- **Auth Gate**: Sign In (username or email + show/hide password toggle) and Create Account with dynamic fields for `Individual`, `Student` (with Organization Join Code), and `Organization` (`Researcher` / `Blinded Evaluator`).
- **Role-Based Tabs**:
  - *Individual / Org Student*: `Analyze`, `History` (with organization program banners and Waitlist confirmation card).
  - *Blinded Evaluator*: `Expert Review` only (anonymized queue, inline video, 7 rating sliders).
  - *Researcher*: `Analyze` (with Pilot Study Controls), `Expert Review`, `Study Analytics` (Organization Study Hub, join code copy button, 3-group explainer cards, roster, ITT KPIs, ANCOVA, AI-vs-Human table, JSON export), and `History`.

---

## 12. Installation and Prerequisites

### Prerequisites
- **Python 3.11**
- **Node.js 18+** and **npm**
- **FFmpeg** installed and available on your system `PATH` (`ffmpeg -version`)
- *(Optional)* NVIDIA CUDA-capable GPU for accelerated PyTorch / Whisper inference (automatically falls back to CPU)

### Clone Repository
```powershell
git clone https://github.com/abhilash-210/SPEAKSMART.git
cd SPEAKSMART
```

---

## 13. Environment Configuration

Copy `backend/.env.example` to `backend/.env` and configure your local environment variables (never commit `backend/.env`):

```powershell
copy backend\.env.example backend\.env
```

| Variable | Example / Default | Description |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `gemini` | Coaching provider: `gemini`, `openai`, or `offline` |
| `GEMINI_API_KEY` | `your_gemini_api_key_here` | Google AI Studio API key (required when `LLM_PROVIDER=gemini`) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Configured Gemini model (`coaching.py` automatically maps `gemini-2.5-flash` to `gemini-3.5-flash-lite` if needed) |
| `OPENAI_API_KEY` | *(blank)* | Optional OpenAI API key when `LLM_PROVIDER=openai` |
| `OPENAI_MODEL` | `gpt-4.1` | OpenAI model name when `LLM_PROVIDER=openai` |
| `WHISPER_MODEL` | `base` | OpenAI Whisper model size (`tiny`, `base`, `small`, `large-v2`) |

---

## 14. Step-by-Step Execution Instructions

### 1. Start the Backend Server (Terminal 1)
> **Windows Note**: Always run Uvicorn **without** `--reload` so the startup import order (`import torch, cv2, mediapipe`) initializes MediaPipe DLLs reliably.

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000
```

- Backend API: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`
- Coaching Health Test: `http://127.0.0.1:8000/api/coaching/test`

### 2. Start the Frontend Dev Server (Terminal 2)
```powershell
cd frontend
npm install
npm run dev
```

- Web Application: `http://localhost:5173/`
- Demo Researcher Login: `admin` / `speaksmart123` (Organization Join Code: `DEMO-2026`)

### 3. Optional: Re-download Dataset & Retrain Models
```powershell
cd backend
.\.venv\Scripts\python.exe prepare_hf_dataset.py
.\.venv\Scripts\python.exe populate_hf_labels.py
.\.venv\Scripts\python.exe train_models.py --videos ..\data\real_videos --labels ..\data\real_labels.csv
```

---

## 15. Application Screenshots

### Registration & Role Selection
![SPEAKSMART Registration Screen](docs/screenshots/register.png)

### Individual Presentation Analysis Dashboard
![SPEAKSMART Analysis Dashboard](docs/screenshots/analysis-dashboard.png)

### Blinded Expert Review Interface
![SPEAKSMART Blinded Expert Review](docs/screenshots/blinded-review.png)

### Researcher Study Analytics & Organization Hub
![SPEAKSMART Researcher Study Analytics](docs/screenshots/study-analytics.png)

---

## 16. API Documentation

All protected routes read `Authorization: Bearer <token>` (and `/api/videos/{filename}` also accepts `?token=<token>` for HTML5 `<video>` playback).

| Method | Endpoint | Auth / Role | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/health` | Public | Service status, active `llm_provider`, and 7 `bars_dimensions` |
| `GET` | `/api/coaching/test` | Public | Tests live Gemini / offline GROW coaching on sample BARS + SHAP inputs |
| `POST` | `/api/auth/register` | Public | Registers `individual`, `org_student` (join code + balanced randomization), `researcher` (new org), or `evaluator` |
| `POST` | `/api/auth/login` | Public | Authenticates via `username` or `email` + `password`; returns `{token, user}` |
| `POST` | `/api/auth/logout` | Authenticated | Invalidates Bearer token |
| `GET` | `/api/auth/me` | Authenticated | Returns current authenticated user profile |
| `POST` | `/api/analyze` | Authenticated | Uploads video, runs quality gates + 512-D extraction + XGBoost/SHAP + GROW; returns HTTP `400` on validation gate failure |
| `GET` | `/api/sessions` | Authenticated | Lists own sessions (students) or all sessions (researchers) |
| `GET` | `/api/sessions/{session_id}` | Authenticated | Returns single session (`403` if student requests another user's session) |
| `GET` | `/api/videos/{filename}` | Authenticated | Streams video by filename or `session_id` (enforces ownership for students; allows blinded playback for reviewers) |
| `GET` | `/api/progress/me` | Authenticated | Returns chronological completed sessions, `baseline`, `latest`, and `+ / -` `deltas` across 7 BARS dimensions |
| `GET` | `/api/organization/overview` | Researcher | Returns org `name`, `join_code`, live 3-arm `group_counts`, and enrolled `roster` |
| `GET` | `/api/blinded/queue` | Researcher / Evaluator | Returns anonymized `BLD-XXXXXX` queue (`participant_id`, `study_group`, and AI scores stripped) |
| `POST` | `/api/blinded/rate` | Researcher / Evaluator | Submits 7 human BARS scores (`1.0–5.0`); returns agreement metrics to researchers only |
| `GET` | `/api/validation/agreement` | Researcher | Computes live `MAE`, `RMSE`, `R²`, `Spearman ρ`, `ICC(2,1)`, and Bland–Altman metrics |
| `GET` | `/api/study/itt-summary` | Researcher | Returns 3-group ITT counts, attrition rate, practiced/unfamiliar means, and ANCOVA |
| `GET` | `/api/analytics` | Researcher | Combined model metrics, ITT summary, and AI-vs-Human validation payload |
| `GET` | `/api/analytics/export` | Researcher | Downloads `speaksmart_ieee_study_export.json` |
| `GET` / `POST` | `/api/participants` | Researcher | Lists participants or logs participant withdrawals (`status = "withdrawn"`) |

#### Example `GET /api/progress/me` Response
```json
{
  "user_id": "usr_4a91bc02ef",
  "total_completed": 2,
  "baseline": { "Topic": 3.1, "Eye Contact": 2.4, "Overall Rating": 2.9 },
  "latest": { "Topic": 3.8, "Eye Contact": 3.6, "Overall Rating": 3.7 },
  "deltas": { "Topic": 0.7, "Eye Contact": 1.2, "Overall Rating": 0.8 }
}
```

---

## 17. Database Design and Schema

SPEAKSMART uses SQLite (`data/speaksmart.db`) with safe `CREATE TABLE IF NOT EXISTS` and `ALTER TABLE ... ADD COLUMN` migrations in `backend/app/database.py`:

- **`organizations`**: `id` (PK), `name`, `join_code` (UNIQUE), `created_by`, `created_at`
- **`users`**: `user_id` (PK), `username` (UNIQUE), `email`, `full_name`, `password_hash`, `salt`, `role` (`student` | `researcher` | `evaluator`), `account_type` (`individual` | `org_student` | `researcher` | `evaluator`), `study_group`, `organization_id`, `organization_name`, `created_at`
- **`auth_tokens`**: `token` (PK), `user_id` (FK → `users`), `created_at`
- **`participants`**: `participant_id` (PK), `display_name`, `study_group`, `status` (`enrolled` | `completed` | `withdrawn`), `withdrawal_reason`, `enrolled_at`
- **`sessions`**: `session_id` (PK), `blind_code` (UNIQUE), `user_id`, `participant_id` (FK → `participants`), `study_group`, `session_phase`, `topic_type`, `topic_title`, `video_filename`, `duration_sec`, `windows_analyzed`, `status` (`completed` | `failed_validation` | `processing_error`), `error_message`, `transcript`, `scores_json`, `shap_json`, `modality_json`, `coaching_json`, `model_mode`, `created_at`
- **`human_ratings`**: `rating_id` (PK), `session_id` (FK → `sessions`), `rater_name`, `scores_json`, `notes`, `created_at`

---

## 18. Important Technical Implementations

1. **Windows DLL Initialization Order (`import torch, cv2, mediapipe`)**: Line 1 of `backend/app/main.py` and the top of `backend/train_models.py` import `torch`, `cv2`, and `mediapipe` in that exact order so PyTorch's native runtime initializes cleanly before MediaPipe's `_framework_bindings` on Windows.
2. **Native XGBoost C++ TreeSHAP (`pred_contribs=True`)**: `backend/app/pipeline/scoring.py` computes exact TreeSHAP attributions directly from `booster.predict(xgb.DMatrix(X), pred_contribs=True)` instead of `shap.TreeExplainer`, avoiding `shap` / `xgboost` base-score parsing incompatibilities and aggregating raw features into 5 deduplicated plain-English drivers per dimension.
3. **Strict Audiovisual Quality Gates & Hallucination Filtering**: `preprocess.py` and `features.py` reject `< 5.0s` videos, silent audio (`RMS < 0.003` or `< 2.0s` voiced frames), Whisper silence hallucinations (`no_speech_prob > 0.65`, repeated single-word loops, and common phantom phrases), `< 5` spoken words, and `< 20%` face visibility, returning HTTP `400` while logging `failed_validation` for ITT accounting.
4. **8-D Elliptical Gaze vs. Downward Note-Reading Proxy**: `features.py` replaces the earlier circular gaze center check with an elliptical band `(gh / 0.22)^2 + (gv / 0.10)^2 < 1.0` for `gaze_fixation_stability` and adds `gaze_downward_ratio` (`gv > 0.10`) so looking downward at notes is penalized separately from direct webcam lens contact.
5. **Headerless Browser `.webm` Probing**: `preprocess.py` detects `INT64_MIN` frame counts and `1000.0` timebase FPS on live `MediaRecorder` `.webm` streams and scans `cap.grab()` + `CAP_PROP_POS_MSEC` to recover true duration and FPS.
6. **Balanced 3-Arm RCT Auto-Randomization**: `assign_balanced_study_group()` in `database.py` inspects live `org_student` counts per organization and randomly assigns new signups from the least-populated arm(s) across `full_speaksmart`, `generic_control`, and `waitlist`.
7. **4-Step Webcam Studio**: Separates camera preview (mirrored feed + framing guide + Web Audio `AnalyserNode` mic meter) from `3-2-1` countdown, `MediaRecorder` capture, and clip review, ensuring `track.stop()` and `audioCtx.close()` always release hardware.

---

## 19. Testing and Results

### 5-Fold Speaker-Independent Cross-Validation (`models/model_meta.json`)
Trained on **45** distinct single-speaker `.mp4` clips from `yeray142/first-impressions-v2` (**538** two-second windows, **512** features) using `GroupKFold(n_splits=5)` with regularized `XGBRegressor` (`max_depth=3`, `learning_rate=0.03`, `n_estimators=100`, `min_child_weight=15`, `reg_lambda=15.0`, `reg_alpha=1.0`, `colsample_bytree=0.25`) and video-level prediction aggregation:

| BARS Dimension | MAE | RMSE | R² | Spearman ρ |
| :--- | :---: | :---: | :---: | :---: |
| **Topic** | 0.401 | 0.533 | -0.125 | -0.136 |
| **Content** | 0.349 | 0.471 | -0.060 | -0.047 |
| **Clarity** | 0.431 | 0.536 | -0.066 | -0.073 |
| **Voice & Talk** | 0.147 | 0.186 | -0.025 | 0.000 |
| **Eye Contact** | 0.131 | 0.163 | -0.000 | 0.115 |
| **Nonverbal Expressiveness** | 0.382 | 0.484 | 0.031 | 0.132 |
| **Overall Rating** | 0.408 | 0.532 | -0.062 | -0.116 |

### Verified Quality-Gate, Calibration & End-to-End Checks
- **Silent Video Rejection**: A 7-second silent black `.mp4` was rejected before scoring with `ValueError: No clear speech detected. Please record or upload a presentation with audible speaking.` (HTTP `400` in API, logged as `failed_validation`).
- **No-Face Video Rejection**: A 10-second blank video with real speech audio was rejected with HTTP `400` (`No presenter face detected...`).
- **Topic-Mismatch Sensitivity** (`--Ymqszjv54.000.mp4`):
  - Relevant topic (`"Tasting and Reviewing Fresh Fruit"`): `topic_similarity = 0.263`, `Topic = 3.17`, `Overall Rating = 3.42`.
  - Unrelated topic (`"Quantum Computing"`): `topic_similarity = 0.028`, `Topic = 1.68`, `topic_mismatch = True`.
- **Role, Randomization & Frontend Build**: Verified `frontend/` production build (`vite build`, `0` errors), balanced 1/1/1 `org_student` randomization, evaluator `403` isolation on `/api/analytics`, and `GET /api/health` / `/api/analytics` / `/api/blinded/queue` returning HTTP `200` with zero `NaN` values.

---

## 20. Limitations

1. **Pilot Training Set Size**: Models are currently trained on a 45-speaker (`538`-window) subset of ChaLearn First Impressions V2 with Big Five + interview scores mapped onto BARS dimensions; out-of-fold `R²` reflects small-sample cross-speaker variance.
2. **ANCOVA Sample Requirement**: Baseline-adjusted ANCOVA in `evaluation.py` requires at least `6` paired `pretest` + `posttest` participants across `>= 2` study groups before computing F-statistics and p-values.
3. **Single-Node SQLite & Local Disk Storage**: Sessions, tokens, and uploaded videos are stored locally in `data/speaksmart.db` and `data/uploads/`, suitable for single-server academic deployments rather than multi-instance horizontal scaling.
4. **Browser MediaRecorder Dependency**: Live webcam capture relies on browser `MediaRecorder` `.webm` support (`vp9`/`vp8` + `opus`) and requires explicit user permission for camera and microphone access.

---

## 21. Future Enhancements

1. **Domain-Specific Presentation Datasets**: Retrain the 7 XGBoost regressors on larger presentation-specific corpora (e.g., SOPHIAS or multi-institutional student presentation recordings with direct faculty BARS labels).
2. **Cloud Storage & Database Migration**: Migrate SQLite to PostgreSQL and local `data/uploads/` to S3 / Google Cloud Storage with signed URLs for multi-campus deployment.
3. **Real-Time Streaming Feedback**: Add WebSocket-based live gaze and pacing cues during rehearsal.
4. **Multi-Rater Consensus Workflows**: Support inter-rater reliability across multiple faculty evaluators per blinded video.
5. **Automated CI/CD**: Add GitHub Actions workflows for backend `pytest` regression suites and frontend `vite build` checks.

---

## 22. Individual and Team Contributions

**Team A6** — Department of Computer Science & Engineering (Cyber Security)  
**Sphoorthy Engineering College (Autonomous)**, Hyderabad (2026–2027)

- **G. Abhilash** (`23N81A6210`) — Multimodal ML Pipeline, Native TreeSHAP & Behavioral Calibration, FastAPI Architecture, and Frontend Integration
- **Ch. Lokesh** (`23N81A6209`) — Dataset Curation, Feature Engineering Validation, and Blinded Evaluation Workflow
- **K. Manoj** (`23N81A6211`) — Audio/Visual Preprocessing, Webcam Studio Testing, and ITT Analytics Verification
- **P. Sai Krishna** (`23N81A6216`) — UI/UX Styling, Study Hub Workflows, and Documentation

**Project Guide**: Dr. K.S.R. Radhika  
**Head of Department**: Mrs. P. Sandhya Rani

---

## 23. License and Acknowledgements

- **License**: Released for academic, research, and educational portfolio use (MIT-compatible).
- **Base Research Reference**:
  > H.-Y. Suen and K.-E. Hung, "Explainable Multimodal AI Presentation Coaching: A Three-Group Randomized Pilot Study," *IEEE Transactions on Learning Technologies*, 2026.
- **Datasets & Open-Source Ecosystem**:
  - **ChaLearn First Impressions V2** (`yeray142/first-impressions-v2` & official ground-truth annotations)
  - **OpenAI Whisper**, **Hugging Face Sentence-Transformers**, **Google MediaPipe**, **audEERING openSMILE**, **XGBoost**, **Google Gemini (`google-genai`)**, **FastAPI**, and **React / Vite**.
