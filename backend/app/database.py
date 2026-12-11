import hashlib
import hmac
import json
import secrets
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from app.config import DB_PATH


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS organizations (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                join_code TEXT UNIQUE NOT NULL,
                created_by TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                email TEXT DEFAULT '',
                full_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'student',
                account_type TEXT DEFAULT 'individual',
                study_group TEXT NOT NULL DEFAULT 'full_speaksmart',
                organization_id TEXT DEFAULT '',
                organization_name TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS auth_tokens (
                token TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            );

            CREATE TABLE IF NOT EXISTS participants (
                participant_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                study_group TEXT NOT NULL DEFAULT 'full_speaksmart',
                status TEXT NOT NULL DEFAULT 'enrolled',
                withdrawal_reason TEXT DEFAULT '',
                enrolled_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                blind_code TEXT UNIQUE NOT NULL,
                user_id TEXT DEFAULT '',
                participant_id TEXT NOT NULL,
                study_group TEXT NOT NULL,
                session_phase TEXT NOT NULL DEFAULT 'practice',
                topic_type TEXT NOT NULL DEFAULT 'practiced',
                topic_title TEXT NOT NULL,
                video_filename TEXT NOT NULL,
                duration_sec REAL DEFAULT 0.0,
                windows_analyzed INTEGER DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'completed',
                error_message TEXT DEFAULT '',
                transcript TEXT DEFAULT '',
                scores_json TEXT DEFAULT '{}',
                shap_json TEXT DEFAULT '{}',
                modality_json TEXT DEFAULT '{}',
                coaching_json TEXT DEFAULT '{}',
                model_mode TEXT DEFAULT 'bootstrap',
                created_at TEXT NOT NULL,
                FOREIGN KEY (participant_id) REFERENCES participants(participant_id)
            );

            CREATE TABLE IF NOT EXISTS human_ratings (
                rating_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                rater_name TEXT NOT NULL,
                scores_json TEXT NOT NULL,
                notes TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            );
            """
        )
        cols = [r["name"] for r in conn.execute("PRAGMA table_info(sessions)").fetchall()]
        if "user_id" not in cols:
            conn.execute("ALTER TABLE sessions ADD COLUMN user_id TEXT DEFAULT ''")

        ucols = [r["name"] for r in conn.execute("PRAGMA table_info(users)").fetchall()]
        for col_name, col_def in (
            ("email", "TEXT DEFAULT ''"),
            ("account_type", "TEXT DEFAULT 'individual'"),
            ("organization_id", "TEXT DEFAULT ''"),
            ("organization_name", "TEXT DEFAULT ''"),
        ):
            if col_name not in ucols:
                conn.execute(f"ALTER TABLE users ADD COLUMN {col_name} {col_def}")
    seed_default_researcher()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        120_000,
    ).hex()


def _safe_user(row: sqlite3.Row, join_code: str = "") -> Dict[str, Any]:
    d = dict(row)
    d.pop("password_hash", None)
    d.pop("salt", None)
    if join_code:
        d["join_code"] = join_code
    elif "join_code" not in d:
        d["join_code"] = ""
    return d


def seed_default_researcher() -> None:
    with get_conn() as conn:
        org_exists = conn.execute(
            "SELECT id FROM organizations WHERE id = 'org_default' OR UPPER(join_code) = 'DEMO-2026'"
        ).fetchone()
        if not org_exists:
            conn.execute(
                """
                INSERT INTO organizations (id, name, join_code, created_by, created_at)
                VALUES ('org_default', 'SPEAKSMART Demo Organization', 'DEMO-2026', 'admin_researcher', ?)
                """,
                (_now(),),
            )

        cnt = conn.execute(
            "SELECT COUNT(*) FROM users WHERE role = 'researcher'"
        ).fetchone()[0]
        if cnt == 0:
            salt = secrets.token_hex(16)
            pw_hash = _hash_password("speaksmart123", salt)
            conn.execute(
                """
                INSERT INTO users (
                    user_id, username, email, full_name, password_hash, salt,
                    role, account_type, study_group, organization_id, organization_name, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'researcher', 'researcher', 'full_speaksmart', 'org_default', 'SPEAKSMART Demo Organization', ?)
                """,
                ("admin_researcher", "admin", "admin@speaksmart.local", "Lead Researcher", pw_hash, salt, _now()),
            )
        else:
            conn.execute(
                """
                UPDATE users
                SET account_type = 'researcher',
                    organization_id = 'org_default',
                    organization_name = 'SPEAKSMART Demo Organization'
                WHERE user_id = 'admin_researcher' AND (organization_id IS NULL OR organization_id = '')
                """
            )


def _generate_join_code(org_name: str, conn: sqlite3.Connection) -> str:
    letters = "".join(ch for ch in org_name.upper() if ch.isalpha())
    prefix = (letters[:3] if len(letters) >= 3 else (letters + "ORG")[:3])
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    for _ in range(20):
        suffix = "".join(secrets.choice(alphabet) for _ in range(4))
        code = f"{prefix}-{suffix}"
        exists = conn.execute(
            "SELECT id FROM organizations WHERE UPPER(join_code) = UPPER(?)", (code,)
        ).fetchone()
        if not exists:
            return code
    return f"{prefix}-{uuid.uuid4().hex[:4].upper()}"


def get_organization_by_join_code(join_code: str) -> Optional[Dict[str, Any]]:
    clean = (join_code or "").strip()
    if not clean:
        return None
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM organizations WHERE UPPER(join_code) = UPPER(?)", (clean,)
        ).fetchone()
        return dict(row) if row else None


def get_organization_by_id(org_id: str) -> Optional[Dict[str, Any]]:
    if not org_id:
        return None
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM organizations WHERE id = ?", (org_id,)
        ).fetchone()
        return dict(row) if row else None


def create_organization(name: str, created_by: str = "") -> Dict[str, Any]:
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Organization name is required.")
    org_id = f"org_{uuid.uuid4().hex[:8]}"
    with get_conn() as conn:
        join_code = _generate_join_code(clean_name, conn)
        conn.execute(
            """
            INSERT INTO organizations (id, name, join_code, created_by, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (org_id, clean_name, join_code, created_by, _now()),
        )
        row = conn.execute("SELECT * FROM organizations WHERE id = ?", (org_id,)).fetchone()
        return dict(row)


def assign_balanced_study_group(organization_id: str) -> str:
    groups = ["full_speaksmart", "generic_control", "waitlist"]
    with get_conn() as conn:
        counts = {g: 0 for g in groups}
        rows = conn.execute(
            """
            SELECT study_group, COUNT(*) AS cnt
            FROM users
            WHERE organization_id = ? AND account_type = 'org_student'
            GROUP BY study_group
            """,
            (organization_id,),
        ).fetchall()
        for r in rows:
            if r["study_group"] in counts:
                counts[r["study_group"]] = int(r["cnt"])
    min_cnt = min(counts.values())
    candidates = [g for g, c in counts.items() if c == min_cnt]
    return secrets.choice(candidates)


def create_user(
    username: str,
    full_name: str,
    password: str,
    role: str = "student",
    study_group: str = "full_speaksmart",
    email: str = "",
    account_type: str = "individual",
    organization_id: str = "",
    organization_name: str = "",
) -> Dict[str, Any]:
    clean_username = username.strip().lower()
    clean_email = (email or "").strip().lower()
    if not clean_username or len(password) < 8:
        raise ValueError("Username is required and password must be at least 8 characters.")
    if role not in ("student", "researcher", "evaluator"):
        raise ValueError("Invalid role.")

    user_id = f"usr_{uuid.uuid4().hex[:10]}"
    salt = secrets.token_hex(16)
    pw_hash = _hash_password(password, salt)

    with get_conn() as conn:
        existing = conn.execute(
            "SELECT user_id FROM users WHERE username = ?", (clean_username,)
        ).fetchone()
        if existing:
            raise ValueError("Username already exists. Please choose another.")
        if clean_email:
            email_exists = conn.execute(
                "SELECT user_id FROM users WHERE email != '' AND LOWER(email) = ?", (clean_email,)
            ).fetchone()
            if email_exists:
                raise ValueError("An account with this email already exists.")
        conn.execute(
            """
            INSERT INTO users (
                user_id, username, email, full_name, password_hash, salt,
                role, account_type, study_group, organization_id, organization_name, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                clean_username,
                clean_email,
                full_name.strip() or clean_username,
                pw_hash,
                salt,
                role,
                account_type,
                study_group,
                organization_id or "",
                organization_name or "",
                _now(),
            ),
        )
        row = conn.execute(
            """
            SELECT u.*, COALESCE(o.join_code, '') AS join_code
            FROM users u
            LEFT JOIN organizations o ON u.organization_id = o.id
            WHERE u.user_id = ?
            """,
            (user_id,),
        ).fetchone()
        return _safe_user(row)


def authenticate_user(identifier: str, password: str) -> Optional[Dict[str, Any]]:
    clean_id = identifier.strip().lower()
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT u.*, COALESCE(o.join_code, '') AS join_code
            FROM users u
            LEFT JOIN organizations o ON u.organization_id = o.id
            WHERE LOWER(u.username) = ? OR (u.email != '' AND LOWER(u.email) = ?)
            """,
            (clean_id, clean_id),
        ).fetchone()
        if not row:
            return None
        expected = row["password_hash"]
        actual = _hash_password(password, row["salt"])
        if not hmac.compare_digest(expected, actual):
            return None
        return _safe_user(row)


def create_auth_token(user_id: str) -> str:
    token = secrets.token_hex(32)
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO auth_tokens (token, user_id, created_at) VALUES (?, ?, ?)",
            (token, user_id, _now()),
        )
    return token


def get_user_by_token(token: str) -> Optional[Dict[str, Any]]:
    if not token:
        return None
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT u.*, COALESCE(o.join_code, '') AS join_code
            FROM auth_tokens t
            JOIN users u ON t.user_id = u.user_id
            LEFT JOIN organizations o ON u.organization_id = o.id
            WHERE t.token = ?
            """,
            (token,),
        ).fetchone()
        return _safe_user(row) if row else None


def get_organization_overview(organization_id: str) -> Dict[str, Any]:
    org = get_organization_by_id(organization_id) or {
        "id": organization_id or "org_default",
        "name": "SPEAKSMART Demo Organization",
        "join_code": "DEMO-2026",
    }
    group_counts = {"full_speaksmart": 0, "generic_control": 0, "waitlist": 0}
    roster: List[Dict[str, Any]] = []
    with get_conn() as conn:
        students = conn.execute(
            """
            SELECT u.user_id, u.username, u.email, u.full_name, u.study_group, u.created_at,
                   COALESCE(p.status, 'enrolled') AS status,
                   SUM(CASE WHEN s.status = 'completed' THEN 1 ELSE 0 END) AS completed_sessions,
                   SUM(CASE WHEN s.status = 'failed_validation' THEN 1 ELSE 0 END) AS failed_validations
            FROM users u
            LEFT JOIN participants p ON UPPER(u.username) = UPPER(p.participant_id)
            LEFT JOIN sessions s ON u.user_id = s.user_id
            WHERE u.organization_id = ? AND u.account_type = 'org_student'
            GROUP BY u.user_id
            ORDER BY u.created_at DESC
            """,
            (org["id"],),
        ).fetchall()
        for r in students:
            d = dict(r)
            d["participant_id"] = d["username"].upper()
            d["completed_sessions"] = int(d["completed_sessions"] or 0)
            d["failed_validations"] = int(d["failed_validations"] or 0)
            if d["study_group"] in group_counts:
                group_counts[d["study_group"]] += 1
            roster.append(d)
    return {
        "organization": org,
        "group_counts": group_counts,
        "roster": roster,
    }


def delete_auth_token(token: str) -> None:
    if not token:
        return
    with get_conn() as conn:
        conn.execute("DELETE FROM auth_tokens WHERE token = ?", (token,))


def upsert_participant(
    participant_id: str,
    display_name: str,
    study_group: str = "full_speaksmart",
    status: str = "enrolled",
    withdrawal_reason: str = "",
) -> Dict[str, Any]:
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT * FROM participants WHERE participant_id = ?", (participant_id,)
        ).fetchone()
        if existing:
            conn.execute(
                """
                UPDATE participants
                SET display_name = ?, study_group = ?, status = ?, withdrawal_reason = ?
                WHERE participant_id = ?
                """,
                (display_name, study_group, status, withdrawal_reason, participant_id),
            )
        else:
            conn.execute(
                """
                INSERT INTO participants (participant_id, display_name, study_group, status, withdrawal_reason, enrolled_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (participant_id, display_name, study_group, status, withdrawal_reason, _now()),
            )
        row = conn.execute(
            "SELECT * FROM participants WHERE participant_id = ?", (participant_id,)
        ).fetchone()
        return dict(row)


def list_participants() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM participants ORDER BY enrolled_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]


def save_session(record: Dict[str, Any]) -> Dict[str, Any]:
    session_id = record.get("session_id") or uuid.uuid4().hex[:12]
    blind_code = record.get("blind_code") or f"BLD-{uuid.uuid4().hex[:6].upper()}"
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO sessions (
                session_id, blind_code, user_id, participant_id, study_group, session_phase,
                topic_type, topic_title, video_filename, duration_sec, windows_analyzed,
                status, error_message, transcript, scores_json, shap_json,
                modality_json, coaching_json, model_mode, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                blind_code,
                record.get("user_id", ""),
                record["participant_id"],
                record["study_group"],
                record.get("session_phase", "practice"),
                record.get("topic_type", "practiced"),
                record.get("topic_title", "Untitled Presentation"),
                record.get("video_filename", ""),
                float(record.get("duration_sec", 0.0)),
                int(record.get("windows_analyzed", 0)),
                record.get("status", "completed"),
                record.get("error_message", ""),
                record.get("transcript", ""),
                json.dumps(record.get("scores", {})),
                json.dumps(record.get("shap_explanations", {})),
                json.dumps(record.get("modality_contributions", {})),
                json.dumps(record.get("coaching", {})),
                record.get("model_mode", "bootstrap"),
                _now(),
            ),
        )
    return get_session(session_id)


def _deserialize_session(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["scores"] = json.loads(d.pop("scores_json", "{}") or "{}")
    d["shap_explanations"] = json.loads(d.pop("shap_json", "{}") or "{}")
    d["modality_contributions"] = json.loads(d.pop("modality_json", "{}") or "{}")
    d["coaching"] = json.loads(d.pop("coaching_json", "{}") or "{}")
    return d


def get_session(session_id: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        return _deserialize_session(row) if row else None


def list_sessions(limit: int = 100, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        if user_id:
            rows = conn.execute(
                "SELECT * FROM sessions WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [_deserialize_session(r) for r in rows]


def get_session_by_video_filename(video_filename: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM sessions WHERE video_filename = ? ORDER BY created_at DESC LIMIT 1",
            (video_filename,),
        ).fetchone()
        return _deserialize_session(row) if row else None


def list_user_completed_sessions(user_id: str) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT * FROM sessions
            WHERE user_id = ? AND status = 'completed'
            ORDER BY created_at ASC
            """,
            (user_id,),
        ).fetchall()
        return [_deserialize_session(r) for r in rows]


def list_blinded_sessions() -> List[Dict[str, Any]]:
    """Return completed sessions stripped of participant ID, study group, and AI scores (Gap 2)."""
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT s.session_id, s.blind_code, s.topic_title, s.video_filename,
                   s.duration_sec, s.transcript, s.created_at,
                   COUNT(h.rating_id) AS human_rating_count
            FROM sessions s
            LEFT JOIN human_ratings h ON s.session_id = h.session_id
            WHERE s.status = 'completed'
            GROUP BY s.session_id
            ORDER BY s.created_at DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def save_human_rating(
    session_id: str, rater_name: str, scores: Dict[str, float], notes: str = ""
) -> Dict[str, Any]:
    rating_id = uuid.uuid4().hex[:12]
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO human_ratings (rating_id, session_id, rater_name, scores_json, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (rating_id, session_id, rater_name, json.dumps(scores), notes, _now()),
        )
        row = conn.execute(
            "SELECT * FROM human_ratings WHERE rating_id = ?", (rating_id,)
        ).fetchone()
        out = dict(row)
        out["scores"] = json.loads(out.pop("scores_json"))
        return out


def list_human_ratings() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT h.*, s.blind_code, s.participant_id, s.study_group,
                   s.session_phase, s.topic_type, s.scores_json AS ai_scores_json
            FROM human_ratings h
            JOIN sessions s ON h.session_id = s.session_id
            ORDER BY h.created_at DESC
            """
        ).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["human_scores"] = json.loads(d.pop("scores_json"))
            d["ai_scores"] = json.loads(d.pop("ai_scores_json") or "{}")
            result.append(d)
        return result
