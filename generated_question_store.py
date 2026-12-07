"""Local persistent queue for generated question drafts; never auto-approves content."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path


class GeneratedQuestionStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS generated_questions (
                    candidate_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    validation_json TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('pending_teacher_review','approved','rejected')),
                    reviewer_id TEXT,
                    reviewer_notes TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    reviewed_at TEXT
                )
            """)

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=20)
        db.row_factory = sqlite3.Row
        return db

    def add_pending(self, candidate_id, payload, validation):
        if validation.get("valid") is not True:
            raise ValueError("Only structurally valid drafts can enter the teacher queue")
        with self._connect() as db:
            db.execute(
                "INSERT INTO generated_questions(candidate_id,payload_json,validation_json,status) VALUES(?,?,?,'pending_teacher_review')",
                (str(candidate_id), json.dumps(payload, ensure_ascii=False), json.dumps(validation, ensure_ascii=False)),
            )

    def list_by_status(self, status="pending_teacher_review"):
        if status not in {"pending_teacher_review", "approved", "rejected"}:
            raise ValueError("Unknown generated-question status")
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM generated_questions WHERE status=? ORDER BY created_at DESC, candidate_id",
                (status,),
            ).fetchall()
        return [self._decode(row) for row in rows]

    def get(self, candidate_id):
        with self._connect() as db:
            row = db.execute("SELECT * FROM generated_questions WHERE candidate_id=?", (str(candidate_id),)).fetchone()
        return self._decode(row) if row else None

    def resolve(self, candidate_id, status, reviewer_id, notes=""):
        if status not in {"approved", "rejected"}:
            raise ValueError("A teacher must approve or reject a candidate")
        reviewer = str(reviewer_id or "").strip()
        if not reviewer:
            raise ValueError("reviewer_id is required to resolve a generated question")
        with self._connect() as db:
            cursor = db.execute(
                "UPDATE generated_questions SET status=?,reviewer_id=?,reviewer_notes=?,reviewed_at=CURRENT_TIMESTAMP "
                "WHERE candidate_id=? AND status='pending_teacher_review'",
                (status, reviewer, str(notes or "").strip(), str(candidate_id)),
            )
            if cursor.rowcount != 1:
                raise ValueError("Candidate is missing or no longer pending teacher review")
        return self.get(candidate_id)

    @staticmethod
    def _decode(row):
        value = dict(row)
        value["payload"] = json.loads(value.pop("payload_json"))
        value["validation"] = json.loads(value.pop("validation_json"))
        return value
