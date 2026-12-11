# SPEAKSMART — Explainable Multimodal AI Presentation Coach

SPEAKSMART is a full-stack presentation coaching and research evaluation platform that scores recorded or webcam-captured student presentations across seven Behavioral Anchored Rating Scale (BARS) dimensions, explains predictions with plain-English feature attributions, and delivers structured GROW coaching.

---

## Core Features

- **512-D Multimodal Feature Pipeline**: Extracts 2-second sliding windows (1-second stride, energy-based VAD, 2s onset trim) across four synchronized branches:
  - **Facial (32-D)**: MediaPipe FaceMesh (`478` landmarks) for smile ratio, mouth openness, eye aspect ratios, brow movement, head pose, and motion energy.
  - **Gaze Proxies (8-D)**: Geometric iris-to-eyelid proxies including elliptical camera-center `gaze_fixation_stability` and `gaze_downward_ratio` to separate script-reading from direct lens contact.
  - **Acoustic (88-D)**: openSMILE `eGeMAPSv02` functionals (F0 pitch, loudness, jitter/shimmer, MFCCs, speaking/pause dynamics).
  - **Semantic (384-D)**: OpenAI Whisper (`base`) transcription with hallucination filtering → `all-MiniLM-L6-v2` embeddings and topic relevance scoring.
- **Calibrated XGBoost + Native TreeSHAP Explainability**: Seven per-dimension `XGBRegressor` models calibrated with observable delivery metrics (`WPM`, eye contact %, topic match %, pitch variability) and explained via native XGBoost `pred_contribs=True` mapped to deduplicated, plain-English drivers.
- **Structured GROW Coaching**: Generates personalized **Goal**, **Reality**, **Options**, and **Next Step** plans via Google Gemini (`google-genai` JSON mode) with automatic offline fallback.
- **4-Step Webcam Studio**: In-browser capture (`MediaRecorder` `.webm`) with Live Mirrored Preview + framing guide + Web Audio mic level meter → `3-2-1` countdown → active recording → clip review before analysis.
- **Organization Study Hub & Balanced RCT Randomization**: Researchers create organizations with unique join codes (`DEMO-2026`); student signups are automatically balanced across **Full Coaching**, **General Guide**, and **Waitlist** arms.
- **Blinded Expert Review & ITT Analytics**: Anonymized `BLD-XXXXXX` review queue with 7 rating sliders, live AI-vs-Human agreement metrics (`MAE`, `RMSE`, `R²`, `Spearman ρ`, `ICC(2,1)`, Bland–Altman bias & 95% LoA), Intention-to-Treat attrition tracking, baseline-adjusted ANCOVA, and JSON export.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend API** | Python 3.11, FastAPI, Uvicorn, Pydantic |
| **ML & Signal Processing** | XGBoost (`pred_contribs=True`), MediaPipe FaceMesh, OpenCV, FFmpeg, openSMILE (`eGeMAPSv02`), OpenAI Whisper, Sentence-Transformers (`all-MiniLM-L6-v2`), SciPy, statsmodels |
| **Frontend** | React 18, Vite 5, custom CSS, Web Audio API & `MediaRecorder` |
| **Database & Auth** | SQLite, salted `PBKDF2-HMAC-SHA256` password hashing, Bearer token auth |

---

## Screenshots

### Registration & Role Selection
![Registration Screen](docs/screenshots/register.png)

### Presentation Analysis Dashboard
![Analysis Dashboard](docs/screenshots/analysis-dashboard.png)

### Blinded Expert Review
![Blinded Expert Review](docs/screenshots/blinded-review.png)

### Researcher Study Analytics & Organization Hub
![Study Analytics](docs/screenshots/study-analytics.png)

---

## Local Setup & Run Guide

### Prerequisites
- Python **3.11**
- Node.js **18+** & `npm`
- **FFmpeg** available on system `PATH`

### 1. Backend Setup
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Edit `backend/.env` to set your `GEMINI_API_KEY` (or set `LLM_PROVIDER=offline` for offline GROW coaching). Start the FastAPI server:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

- API base URL: `http://127.0.0.1:8000`
- Interactive Swagger docs: `http://127.0.0.1:8000/docs`

### 2. Frontend Setup
```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173/` in your browser.

> **Demo Credentials**: Researcher account `admin` / `speaksmart123` | Demo Organization Join Code: `DEMO-2026`

---

## Dataset Preparation & Model Training

To download a 45-speaker subset from Hugging Face (`yeray142/first-impressions-v2`), map human annotations to 1.0–5.0 BARS scores, and train all 7 XGBoost regressors with 5-fold speaker-independent cross-validation (`GroupKFold`):

```powershell
cd backend
.\.venv\Scripts\python.exe prepare_hf_dataset.py
.\.venv\Scripts\python.exe populate_hf_labels.py
.\.venv\Scripts\python.exe train_models.py --videos ..\data\real_videos --labels ..\data\real_labels.csv
```

---

## Project Team & Academic Credits

**Team A6** — Department of Computer Science & Engineering (Cyber Security),  
**Sphoorthy Engineering College**, Hyderabad.
