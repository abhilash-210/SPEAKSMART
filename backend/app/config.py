import os
from pathlib import Path
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
TEMP_DIR = DATA_DIR / "temp"
MODELS_DIR = PROJECT_ROOT / "models"
DB_PATH = DATA_DIR / "speaksmart.db"

for d in (DATA_DIR, UPLOAD_DIR, TEMP_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

load_dotenv(BACKEND_DIR / ".env")

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "offline").strip().lower()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1").strip()
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base").strip()

BARS_DIMENSIONS = [
    "Topic",
    "Content",
    "Clarity",
    "Voice & Talk",
    "Eye Contact",
    "Nonverbal Expressiveness",
    "Overall Rating",
]

STUDY_GROUPS = ("full_speaksmart", "generic_control", "waitlist")
SESSION_PHASES = ("pretest", "practice", "posttest")
TOPIC_TYPES = ("practiced", "unfamiliar")
