"""
database.py — Multi-User Accounts, Auth Sessions & Saved Lectures Library (SQLite)

Provides:
- Per-user isolated accounts (Register / Login / Instant Guest Workspace)
- Salted PBKDF2-SHA256 password hashing + secure random bearer tokens
- Persistent Saved Lectures library (Save, Rename Title/Course, Edit Notes, Search, Delete)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional


class LectureDatabase:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    display_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    is_guest INTEGER DEFAULT 0,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS lectures (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    course TEXT DEFAULT '',
                    lecturer_name TEXT DEFAULT '',
                    duration_sec REAL DEFAULT 0,
                    snr_before_db REAL DEFAULT 0,
                    snr_after_db REAL DEFAULT 0,
                    snr_gain_db REAL DEFAULT 0,
                    job_id TEXT DEFAULT '',
                    segments_json TEXT NOT NULL,
                    paragraph_text TEXT NOT NULL,
                    notes_text TEXT DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_lectures_user ON lectures(user_id, updated_at DESC);
                """
            )

    @staticmethod
    def _hash_password(password: str, salt: Optional[bytes] = None) -> str:
        salt_b = salt or secrets.token_bytes(16)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_b, 120_000)
        return f"{salt_b.hex()}:{dk.hex()}"

    @classmethod
    def _verify_password(cls, password: str, stored: str) -> bool:
        try:
            salt_hex, hash_hex = stored.split(":", 1)
            expected = cls._hash_password(password, bytes.fromhex(salt_hex))
            return hmac.compare_digest(expected, stored)
        except Exception:
            return False

    # -------------------- AUTH --------------------

    def register_user(self, username: str, password: str, display_name: str = "") -> Dict:
        uname = username.strip().lower()
        if len(uname) < 3 or len(uname) > 32 or not all(c.isalnum() or c in "._-" for c in uname):
            raise ValueError("Username must be 3–32 characters (letters, numbers, ., _, -).")
        if len(password) < 4:
            raise ValueError("Password must be at least 4 characters.")
        dname = (display_name or username).strip()[:48]
        uid = "u_" + uuid.uuid4().hex[:10]
        now = time.time()
        pw_hash = self._hash_password(password)

        try:
            with self._conn() as conn:
                conn.execute(
                    "INSERT INTO users (id, username, display_name, password_hash, is_guest, created_at) VALUES (?, ?, ?, ?, 0, ?)",
                    (uid, uname, dname, pw_hash, now),
                )
        except sqlite3.IntegrityError:
            raise ValueError("Username already exists. Please sign in or pick another username.")

        token = self._create_session(uid)
        return {"token": token, "user": {"id": uid, "username": uname, "display_name": dname, "is_guest": False}}

    def login_user(self, username: str, password: str) -> Dict:
        uname = username.strip().lower()
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ? AND is_guest = 0", (uname,)).fetchone()
        if not row or not self._verify_password(password, row["password_hash"]):
            raise ValueError("Invalid username or password.")
        token = self._create_session(row["id"])
        return {
            "token": token,
            "user": {
                "id": row["id"],
                "username": row["username"],
                "display_name": row["display_name"],
                "is_guest": False,
            },
        }

    def create_guest(self) -> Dict:
        uid = "g_" + uuid.uuid4().hex[:10]
        uname = f"guest_{uid[2:8]}"
        now = time.time()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO users (id, username, display_name, password_hash, is_guest, created_at) VALUES (?, ?, ?, ?, 1, ?)",
                (uid, uname, "Guest Student", "guest", now),
            )
        token = self._create_session(uid)
        return {"token": token, "user": {"id": uid, "username": uname, "display_name": "Guest Student", "is_guest": True}}

    def _create_session(self, user_id: str) -> str:
        token = secrets.token_urlsafe(32)
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)",
                (token, user_id, time.time()),
            )
        return token

    def get_user_by_token(self, token: Optional[str]) -> Optional[Dict]:
        if not token:
            return None
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.username, u.display_name, u.is_guest
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token = ?
                """,
                (token.strip(),),
            ).fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "username": row["username"],
            "display_name": row["display_name"],
            "is_guest": bool(row["is_guest"]),
        }

    def delete_session(self, token: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))

    # -------------------- SAVED LECTURES --------------------

    def save_lecture(
        self,
        user_id: str,
        title: str,
        course: str,
        lecturer_name: str,
        duration_sec: float,
        snr_before_db: float,
        snr_after_db: float,
        snr_gain_db: float,
        job_id: str,
        segments: List[Dict],
        paragraph_text: str,
        notes_text: str = "",
        lecture_id: Optional[str] = None,
    ) -> Dict:
        now = time.time()
        clean_title = (title or "Untitled Lecture").strip()[:120]
        clean_course = (course or "").strip()[:60]
        seg_json = json.dumps(segments, ensure_ascii=False)

        target_id = None
        with self._conn() as conn:
            if lecture_id:
                existing = conn.execute(
                    "SELECT id FROM lectures WHERE id = ? AND user_id = ?",
                    (lecture_id, user_id),
                ).fetchone()
                if existing:
                    conn.execute(
                        """
                        UPDATE lectures
                        SET title = ?, course = ?, lecturer_name = ?, duration_sec = ?,
                            snr_before_db = ?, snr_after_db = ?, snr_gain_db = ?,
                            job_id = ?, segments_json = ?, paragraph_text = ?,
                            notes_text = ?, updated_at = ?
                        WHERE id = ? AND user_id = ?
                        """,
                        (
                            clean_title,
                            clean_course,
                            lecturer_name or "",
                            duration_sec,
                            snr_before_db,
                            snr_after_db,
                            snr_gain_db,
                            job_id or "",
                            seg_json,
                            paragraph_text,
                            notes_text or "",
                            now,
                            lecture_id,
                            user_id,
                        ),
                    )
                    target_id = lecture_id

            if not target_id:
                lid = "lec_" + uuid.uuid4().hex[:10]
                conn.execute(
                    """
                    INSERT INTO lectures (
                        id, user_id, title, course, lecturer_name, duration_sec,
                        snr_before_db, snr_after_db, snr_gain_db, job_id,
                        segments_json, paragraph_text, notes_text, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        lid,
                        user_id,
                        clean_title,
                        clean_course,
                        lecturer_name or "",
                        duration_sec,
                        snr_before_db,
                        snr_after_db,
                        snr_gain_db,
                        job_id or "",
                        seg_json,
                        paragraph_text,
                        notes_text or "",
                        now,
                        now,
                    ),
                )
                target_id = lid

        return self.get_lecture(user_id, target_id)

    def list_lectures(self, user_id: str, query: str = "") -> List[Dict]:
        q = (query or "").strip().lower()
        with self._conn() as conn:
            if q:
                like = f"%{q}%"
                rows = conn.execute(
                    """
                    SELECT id, title, course, lecturer_name, duration_sec, snr_gain_db,
                           job_id, substr(paragraph_text, 1, 160) AS preview, created_at, updated_at
                    FROM lectures
                    WHERE user_id = ? AND (
                        lower(title) LIKE ? OR lower(course) LIKE ? OR lower(paragraph_text) LIKE ?
                    )
                    ORDER BY updated_at DESC
                    """,
                    (user_id, like, like, like),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, title, course, lecturer_name, duration_sec, snr_gain_db,
                           job_id, substr(paragraph_text, 1, 160) AS preview, created_at, updated_at
                    FROM lectures
                    WHERE user_id = ?
                    ORDER BY updated_at DESC
                    """,
                    (user_id,),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_lecture(self, user_id: str, lecture_id: str) -> Optional[Dict]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM lectures WHERE id = ? AND user_id = ?",
                (lecture_id, user_id),
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        try:
            d["segments"] = json.loads(d.pop("segments_json"))
        except Exception:
            d["segments"] = []
        return d

    def update_lecture_meta(
        self,
        user_id: str,
        lecture_id: str,
        title: Optional[str] = None,
        course: Optional[str] = None,
        paragraph_text: Optional[str] = None,
        notes_text: Optional[str] = None,
    ) -> Optional[Dict]:
        existing = self.get_lecture(user_id, lecture_id)
        if not existing:
            return None
        new_title = (title.strip()[:120] if title is not None and title.strip() else existing["title"])
        new_course = (course.strip()[:60] if course is not None else existing["course"])
        new_para = paragraph_text if paragraph_text is not None else existing["paragraph_text"]
        new_notes = notes_text if notes_text is not None else existing["notes_text"]
        with self._conn() as conn:
            conn.execute(
                """
                UPDATE lectures
                SET title = ?, course = ?, paragraph_text = ?, notes_text = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (new_title, new_course, new_para, new_notes, time.time(), lecture_id, user_id),
            )
        return self.get_lecture(user_id, lecture_id)

    def delete_lecture(self, user_id: str, lecture_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM lectures WHERE id = ? AND user_id = ?",
                (lecture_id, user_id),
            )
            return cur.rowcount > 0
