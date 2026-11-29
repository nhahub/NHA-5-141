from __future__ import annotations

import json
import logging
import os
import random
import sqlite3
import sys
import uuid
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(os.getenv("ADAPTIVE_TUTOR_ROOT", Path(__file__).resolve().parents[1])).resolve()
load_dotenv(PROJECT_ROOT / "backend" / ".env", override=False)
CORE_DIR = Path(__file__).resolve().parent / "core"
sys.path.insert(0, str(CORE_DIR))

import integrated_inference_candidate as base  # noqa: E402
import adaptive_feedback_engine_candidate_v0_3_1 as feedback_core  # noqa: E402
import follow_up_assessment_engine_candidate_v0_2 as follow_up_core  # noqa: E402

# Gemini is the authoritative provider in this candidate. Optional imports may
# fail at import time, but the API then fails closed (503); there is no Local ML fallback.
try:
    from gemini_service_semantic_validation_candidate_v0_4_3 import GeminiSemanticAnalyzer  # noqa: E402
    from fusion_engine import resolve_assessments  # noqa: E402
except Exception:
    GeminiSemanticAnalyzer = None  # type: ignore[assignment,misc]
    resolve_assessments = None  # type: ignore[assignment]
    logger.exception("Gemini/Fusion imports failed; Gemini-primary API will remain unavailable (fail closed).")

API_PREFIX = "/api/v1"
LOCAL_LEARNER_ID = "local-student"
DB_PATH = PROJECT_ROOT / "artifacts" / "api_runtime" / "adaptive_tutor_sessions.sqlite3"
QUESTIONS_PATH = PROJECT_ROOT / "data" / "processed" / "questions.csv"
TAXONOMY_PATH = PROJECT_ROOT / "data" / "processed" / "misconceptions.csv"
INTERVENTIONS_PATH = PROJECT_ROOT / "data" / "processed" / "interventions.csv"
EVIDENCE_CONTRACTS_PATH = Path("data/processed/evidence_contracts_candidate_v0_1.json")

CORRECTNESS_BUNDLE = Path("artifacts/baseline_v0_3_0_20261117_171517/correctness_baseline.joblib")
MISCONCEPTION_BUNDLE = Path("artifacts/baseline_v0_3_0_20261117_171517/misconception_baseline.joblib")
GATE_BUNDLE = Path("artifacts/diagnosis_gate_candidate_v0_3_0_20261117_190356/diagnosis_gate_candidate.joblib")
OPEN_SET_REPORT = Path(
    "artifacts/misconception_open_set_abstention_v0_3_0_20261117_213856/"
    "misconception_open_set_abstention_report.json"
)

CONCEPT_NAMES = {
    "GD_01": "Gradient Descent",
    "OG_01": "Overfitting and Underfitting",
    "RC_01": "Regression vs. Classification",
    "TV_01": "Train, Validation, and Test",
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def connect_db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=20)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def db_connection():
    conn = connect_db()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with db_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                learner_id TEXT NOT NULL,
                concept_id TEXT NOT NULL,
                question_id TEXT NOT NULL,
                question_text TEXT NOT NULL,
                difficulty TEXT NOT NULL DEFAULT '',
                skill TEXT NOT NULL DEFAULT '',
                question_type TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'awaiting_answer',
                student_answer TEXT NOT NULL DEFAULT '',
                prediction_json TEXT NOT NULL DEFAULT '',
                feedback_json TEXT NOT NULL DEFAULT '',
                follow_up_answer TEXT NOT NULL DEFAULT '',
                follow_up_status TEXT NOT NULL DEFAULT 'not_requested',
                follow_up_assessment_json TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_sessions_learner ON sessions(learner_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_sessions_concept_question ON sessions(learner_id, concept_id, question_id);
            """
        )
        columns = {row[1] for row in conn.execute('PRAGMA table_info(sessions)').fetchall()}
        if "follow_up_assessment_json" not in columns:
            conn.execute(
                "ALTER TABLE sessions ADD COLUMN follow_up_assessment_json TEXT NOT NULL DEFAULT ''"
            )
        if "adaptive_recommendation_json" not in columns:
            conn.execute(
                "ALTER TABLE sessions ADD COLUMN adaptive_recommendation_json TEXT NOT NULL DEFAULT ''"
            )


def recover_interrupted_evaluations() -> dict[str, int]:
    """Recover interrupted local-demo evaluations on single-worker startup."""
    with db_connection() as conn:
        answer_cursor = conn.execute(
            """UPDATE sessions
               SET status = 'awaiting_answer', updated_at = ?
               WHERE learner_id = ? AND status = 'evaluating_answer'""",
            (now_iso(), LOCAL_LEARNER_ID),
        )
        follow_cursor = conn.execute(
            """UPDATE sessions
               SET follow_up_status = 'awaiting_response', updated_at = ?
               WHERE learner_id = ?
                 AND status = 'answer_evaluated'
                 AND follow_up_status = 'evaluating'""",
            (now_iso(), LOCAL_LEARNER_ID),
        )
    return {
        "answers_recovered": answer_cursor.rowcount,
        "follow_ups_recovered": follow_cursor.rowcount,
    }


class CreateSessionRequest(BaseModel):
    concept_id: str = Field(min_length=2, max_length=32)
    learner_id: str = Field(default="local-student", min_length=1, max_length=80)


class AnswerRequest(BaseModel):
    answer_text: str = Field(min_length=5, max_length=12000)


class FollowUpRequest(BaseModel):
    follow_up_answer: str = Field(min_length=2, max_length=12000)


class Services:
    def __init__(self) -> None:
        self.engine: base.AdaptiveTutorInference | None = None
        self.threshold: float | None = None
        self.threshold_report: dict[str, Any] = {}
        self.taxonomy: dict[str, dict[str, str]] = {}
        self.interventions: dict[str, list[dict[str, str]]] = {}
        self.reference_status: dict[str, Any] = {}
        self.questions: pd.DataFrame | None = None
        self.gemini: Any | None = None
        self.evidence_contracts: dict[str, Any] = {}
        self.gemini_shadow_enabled = False
        self.gemini_synthetic_only = False

    def load(self) -> None:
        self.engine = None
        self.threshold = None
        self.threshold_report = {}
        self.gemini = None
        self.gemini_shadow_enabled = False
        self.gemini_synthetic_only = os.getenv("GEMINI_SYNTHETIC_DATA_ONLY", "false").strip().lower() == "true"
        requested_primary = os.getenv("GEMINI_PRIMARY_MODE", "false").strip().lower() == "true"
        paths = {"questions": QUESTIONS_PATH, "taxonomy": TAXONOMY_PATH, "interventions": INTERVENTIONS_PATH}
        missing = [f"{label}: {path}" for label, path in paths.items() if not path.is_file()]
        if missing:
            raise FileNotFoundError("Backend prerequisites are missing:\\n" + "\\n".join(missing))
        self.taxonomy, self.interventions, self.reference_status = feedback_core.load_reference_tables(
            paths["taxonomy"], paths["interventions"]
        )
        self.questions = pd.read_csv(paths["questions"], dtype=str, keep_default_na=False)
        required = {"question_id", "concept_id", "question_text"}
        missing_columns = required - set(self.questions.columns)
        if missing_columns:
            raise ValueError(f"questions.csv missing columns: {sorted(missing_columns)}")
        self.questions = self.questions[
            self.questions["question_id"].str.strip().ne("")
            & self.questions["concept_id"].str.strip().ne("")
            & self.questions["question_text"].str.strip().ne("")
        ].copy()
        if self.questions.empty:
            raise ValueError("questions.csv contains no usable questions")
        if len(self.taxonomy) < 12 or len(self.interventions) < 12:
            raise ValueError("Expected at least 12 taxonomy and intervention entries.")
        self.evidence_contracts = {}
        if requested_primary and self.gemini_synthetic_only and GeminiSemanticAnalyzer is not None:
            contract_path = resolve_project_path(EVIDENCE_CONTRACTS_PATH)
            if not contract_path.is_file():
                raise FileNotFoundError("Evidence Contracts file is missing.")
            contract_payload = json.loads(contract_path.read_text(encoding="utf-8"))
            raw_contracts = contract_payload.get("contracts") if isinstance(contract_payload, dict) else None
            if not isinstance(raw_contracts, list) or len(raw_contracts) != 12:
                raise ValueError("Expected exactly 12 Evidence Contracts.")
            contract_map = {}
            for contract in raw_contracts:
                if not isinstance(contract, dict):
                    raise ValueError("Invalid Evidence Contract entry.")
                mid = str(contract.get("misconception_id", "")).strip()
                concept = str(contract.get("concept_id", "")).strip()
                if not mid or mid in contract_map:
                    raise ValueError("Missing or duplicate misconception_id in contracts.")
                taxonomy_entry = self.taxonomy.get(mid)
                if not taxonomy_entry or str(taxonomy_entry.get("concept_id", "")).strip() != concept:
                    raise ValueError(f"Contract taxonomy mismatch: {mid}")
                contract_map[mid] = contract
            if set(contract_map) != set(self.taxonomy):
                raise ValueError("Evidence Contracts do not cover the complete taxonomy.")
            self.evidence_contracts = contract_payload
            analyzer = GeminiSemanticAnalyzer()
            if analyzer.enabled:
                self.gemini = analyzer
                self.gemini_shadow_enabled = True
            else:
                logger.error("Gemini primary mode requested but Gemini client is not configured.")
        else:
            logger.warning("Gemini primary mode disabled. Set GEMINI_PRIMARY_MODE=true and GEMINI_SYNTHETIC_DATA_ONLY=true.")
        init_db()

    @property
    def ready(self) -> bool:
        return self.questions is not None and not self.questions.empty and self.gemini is not None and self.gemini.enabled and self.gemini_shadow_enabled


services = Services()


@asynccontextmanager
async def lifespan(app: FastAPI):
    services.load()
    recovered = recover_interrupted_evaluations()
    if recovered["answers_recovered"] or recovered["follow_ups_recovered"]:
        logger.warning("Recovered interrupted local sessions: %s", recovered)
    app.state.services = services
    yield


app = FastAPI(
    title="Adaptive Tutor AI API",
    version="0.2.0-gemini-primary",
    description="Gemini-primary semantic assessment API candidate.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:5174",
        "http://localhost:5174",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


def get_services() -> Services:
    svc = getattr(app.state, "services", services)
    if not svc.ready:
        raise HTTPException(status_code=503, detail="Gemini primary service is not ready. Check GEMINI_PRIMARY_MODE, GEMINI_SYNTHETIC_DATA_ONLY, GEMINI_API_KEY, and backend startup logs.")
    return svc


def public_question(row: pd.Series) -> dict[str, Any]:
    # Never expose reference_answer, expected_key_points, or expected_misconceptions.
    return {
        "question_id": str(row.get("question_id", "")),
        "concept_id": str(row.get("concept_id", "")),
        "concept_name": str(row.get("concept_name", CONCEPT_NAMES.get(str(row.get("concept_id", "")), "Learning Concept"))),
        "question_text": str(row.get("question_text", "")),
        "difficulty": str(row.get("difficulty", "Intermediate")),
        "skill": str(row.get("topic", row.get("question_type", "Concept Practice"))),
        "question_type": str(row.get("question_type", "practice")),
    }


def _adaptive_json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value

    if not isinstance(value, str) or not value.strip():
        return {}

    try:
        parsed = json.loads(value)
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}

    return parsed if isinstance(parsed, dict) else {}


def build_learner_profile(
    learner_id: str,
    concept_id: str,
) -> dict[str, Any]:
    """Normalize historical and Gemini assessments without mixing provenance."""

    with db_connection() as conn:
        totals = conn.execute(
            """SELECT
                   COUNT(*) AS total_sessions,
                   SUM(
                       CASE WHEN status = 'answer_evaluated'
                       THEN 1 ELSE 0 END
                   ) AS evaluated_sessions
               FROM sessions
               WHERE learner_id = ? AND concept_id = ?""",
            (learner_id, concept_id),
        ).fetchone()

        rows = conn.execute(
            """SELECT
                   session_id, question_id, question_text,
                   difficulty, skill, status, student_answer,
                   prediction_json, feedback_json,
                   follow_up_answer, follow_up_status,
                   follow_up_assessment_json, created_at
               FROM sessions
               WHERE learner_id = ? AND concept_id = ?
               ORDER BY created_at DESC
               LIMIT 12""",
            (learner_id, concept_id),
        ).fetchall()

    attempts = []

    source_counts = {
        "gemini_semantic_assessment": 0,
        "legacy_local_model": 0,
        "unknown_or_unverified": 0,
    }

    def safe_coverage(value):
        if value is None or isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if number != number or number < 0 or number > 1:
            return None
        return number

    for row in reversed(rows):
        feedback_doc = _adaptive_json_object(row["feedback_json"])
        prediction_doc = _adaptive_json_object(row["prediction_json"])

        feedback_section = feedback_doc.get("feedback")
        if not isinstance(feedback_section, dict):
            feedback_section = {}

        nested_prediction = feedback_doc.get("prediction")
        if not isinstance(nested_prediction, dict):
            nested_prediction = {}

        gemini_doc = feedback_doc.get("gemini")
        if not isinstance(gemini_doc, dict):
            gemini_doc = {}

        # Only a genuine stored Gemini assessment receives Gemini provenance.
        if (
            gemini_doc
            and (
                gemini_doc.get("available") is True
                or gemini_doc.get("status") == "completed"
                or gemini_doc.get("assessment_source") == "gemini"
            )
        ):
            assessment = gemini_doc
            assessment_source = "gemini_semantic_assessment"

        elif nested_prediction or prediction_doc:
            assessment = nested_prediction or prediction_doc

            pipeline_status = str(
                assessment.get(
                    "pipeline_status",
                    feedback_doc.get("pipeline_status", ""),
                )
            )

            has_legacy_label = (
                "correctness_label" in assessment
                or "diagnosis_gate_decision" in assessment
                or pipeline_status == "abstained_by_diagnosis_gate"
            )

            assessment_source = (
                "legacy_local_model"
                if has_legacy_label
                else "unknown_or_unverified"
            )
        else:
            assessment = {}
            assessment_source = "unknown_or_unverified"

        source_counts[assessment_source] += 1

        raw_correctness = (
            assessment.get("correctness")
            or assessment.get("correctness_label")
            or nested_prediction.get("correctness_label")
            or prediction_doc.get("correctness_label")
            or "unknown"
        )

        correctness = str(raw_correctness)

        if assessment_source == "gemini_semantic_assessment":
            correctness_provenance = "gemini_semantic_assessment"
        elif (
            assessment.get("correctness_label") is not None
            or nested_prediction.get("correctness_label") is not None
            or prediction_doc.get("correctness_label") is not None
        ):
            correctness_provenance = "legacy_classifier_label"
        else:
            correctness_provenance = "not_available"

        # Never equate overall coverage with required-only coverage.
        required_coverage = safe_coverage(
            assessment.get("required_key_points_coverage")
        )

        overall_coverage = safe_coverage(
            assessment.get("key_points_coverage")
        )

        supporting_coverage = safe_coverage(
            assessment.get("supporting_key_points_coverage")
        )

        all_coverage = safe_coverage(
            assessment.get("all_key_points_coverage")
        )

        if required_coverage is not None:
            coverage_basis = "required_key_points_only"
        elif overall_coverage is not None:
            coverage_basis = "overall_coverage_not_separated"
        else:
            coverage_basis = "not_available"

        raw_points = assessment.get("key_points")

        if not isinstance(raw_points, list) or not raw_points:
            raw_points = feedback_section.get("key_points", [])

        key_points = []

        if isinstance(raw_points, list):
            for point in raw_points[:8]:
                if isinstance(point, dict):
                    key_points.append({
                        "expected_key_point": str(
                            point.get(
                                "expected_key_point",
                                point.get("key_point", ""),
                            )
                        )[:250],
                        "importance": str(
                            point.get("importance", "not_available")
                        ),
                        "status": str(
                            point.get("status", "not_available")
                        ),
                        "evidence_quote": str(
                            point.get("evidence_quote", "")
                        )[:250],
                    })
                elif isinstance(point, str):
                    key_points.append({
                        "expected_key_point": point[:250],
                        "importance": "not_available",
                        "status": "not_available",
                        "evidence_quote": "",
                    })

        raw_candidates = assessment.get(
            "misconception_candidates",
            feedback_section.get("misconception_candidates", []),
        )

        signals = []

        if isinstance(raw_candidates, list):
            for item in raw_candidates[:8]:
                if not isinstance(item, dict):
                    continue

                mid = str(
                    item.get("misconception_id", "")
                ).strip()

                if mid:
                    signals.append({
                        "misconception_id": mid,
                        "validation_status": str(
                            item.get("semantic_validation", "unverified")
                        ),
                        "evidence_quote": str(
                            item.get("evidence_quote", "")
                        )[:250],
                        "interpretation": "unreviewed_signal_only",
                    })

        raw_feedback = assessment.get("feedback")

        if not isinstance(raw_feedback, str):
            raw_feedback = (
                feedback_section.get("message")
                or feedback_section.get("explanation")
                or ""
            )

        follow_up = _adaptive_json_object(
            row["follow_up_assessment_json"]
        )

        if not follow_up:
            nested_follow = feedback_doc.get("follow_up_assessment")
            if isinstance(nested_follow, dict):
                follow_up = nested_follow

        follow_answer = str(
            row["follow_up_answer"] or ""
        ).strip()

        follow_status = str(
            row["follow_up_status"] or "not_requested"
        )

        if (
            follow_up.get("available") is True
            or follow_up.get("status") == "completed"
        ) and follow_up.get("correctness"):

            follow_assessment_status = "semantically_assessed"

        elif (
            follow_answer
            and follow_status == "received_pending_review"
        ):
            follow_assessment_status = (
                "received_pending_review_unassessed"
            )

        elif follow_answer:
            follow_assessment_status = (
                "answer_saved_not_semantically_assessed"
            )

        elif follow_status == "awaiting_response":
            follow_assessment_status = "awaiting_response"

        else:
            follow_assessment_status = "not_submitted"

        attempts.append({
            "session_id": str(row["session_id"]),
            "question_id": str(row["question_id"]),
            "question_text": str(row["question_text"] or "")[:500],
            "difficulty": str(row["difficulty"] or ""),
            "skill": str(row["skill"] or ""),
            "status": str(row["status"]),
            "student_answer_excerpt": str(
                row["student_answer"] or ""
            )[:650],

            "correctness": correctness,
            "recorded_correctness": correctness,
            "correctness_provenance": correctness_provenance,
            "assessment_source": assessment_source,

            "required_key_points_coverage": required_coverage,
            "overall_key_points_coverage": overall_coverage,
            "supporting_key_points_coverage": supporting_coverage,
            "all_key_points_coverage": all_coverage,
            "coverage_basis": coverage_basis,
            "key_points": key_points,

            "legacy_pipeline_status": str(
                assessment.get(
                    "pipeline_status",
                    feedback_doc.get("pipeline_status", ""),
                )
            ),

            "diagnosis_validation_status": str(
                assessment.get(
                    "diagnosis_validation_status",
                    "not_available",
                )
            ),

            "unreviewed_misconception_signals": signals,
            "feedback_excerpt": str(raw_feedback or "")[:500],

            "follow_up": {
                "status": follow_status,
                "assessment_status": follow_assessment_status,
                "answer_excerpt": follow_answer[:450],
                "correctness": str(
                    follow_up.get("correctness", "not_assessed")
                ),
                "understanding_change": str(
                    follow_up.get(
                        "understanding_change",
                        "not_assessed",
                    )
                ),
                "feedback_excerpt": str(
                    follow_up.get("feedback", "")
                )[:350],
            },

            "created_at": str(row["created_at"]),
        })

    return {
        "concept_id": concept_id,
        "total_sessions": int(totals["total_sessions"] or 0),
        "evaluated_sessions": int(
            totals["evaluated_sessions"] or 0
        ),
        "recent_attempts_limit": 12,
        "recent_attempts_oldest_to_newest": attempts,
        "assessment_source_counts": source_counts,
        "mastery_status": "not_established",
        "interpretation_limits": [
            "Legacy local-model classifier labels are historical signals, not Gemini semantic assessments.",
            "The original student answer may be interpreted independently, but assessment provenance must be preserved.",
            "Overall key-point coverage is not equivalent to required key-point coverage.",
            "A received or pending-review follow-up is not a completed semantic assessment.",
            "Pending-review misconception candidates are not confirmed diagnoses.",
            "No mastery decision is made by the backend profile builder.",
        ],
    }


def get_adaptive_question_candidates(
    svc: Services,
    concept_id: str,
    learner_id: str,
    limit: int = 40,
) -> pd.DataFrame:
    if concept_id not in base.CONCEPT_PREFIX:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown concept_id: {concept_id}",
        )

    pool = svc.questions[
        svc.questions["concept_id"].eq(concept_id)
    ].copy()

    if pool.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No questions are available for {concept_id}",
        )

    if "question_split" not in pool.columns:
        raise HTTPException(
            status_code=503,
            detail="Question split metadata is required.",
        )

    split_values = (
        pool["question_split"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
    )

    safe_labels = {
        "train", "training", "validation", "valid", "val"
    }

    pool = pool[split_values.isin(safe_labels)].copy()

    if pool.empty:
        raise HTTPException(
            status_code=503,
            detail="No train/validation questions are available.",
        )

    with db_connection() as conn:
        used = {
            item[0]
            for item in conn.execute(
                """SELECT question_id FROM sessions
                   WHERE learner_id = ? AND concept_id = ?""",
                (learner_id, concept_id),
            ).fetchall()
        }

        last = conn.execute(
            """SELECT question_id FROM sessions
               WHERE learner_id = ? AND concept_id = ?
               ORDER BY created_at DESC LIMIT 1""",
            (learner_id, concept_id),
        ).fetchone()

    available = pool[
        ~pool["question_id"].isin(used)
    ]

    if available.empty:
        last_id = last[0] if last else ""
        available = pool[
            pool["question_id"].ne(last_id)
        ]

    if available.empty:
        available = pool

    return (
        available
        .sort_values("question_id")
        .head(max(1, min(int(limit), 40)))
        .copy()
    )


def select_question(svc: Services, concept_id: str, learner_id: str) -> pd.Series:
    if concept_id not in base.CONCEPT_PREFIX:
        raise HTTPException(status_code=404, detail=f"Unknown concept_id: {concept_id}")
    pool = svc.questions[svc.questions["concept_id"].eq(concept_id)].copy()
    if pool.empty:
        raise HTTPException(status_code=404, detail=f"No questions are available for {concept_id}")

    # Fail closed: only explicitly labelled training/validation questions are learner-facing.
    if "question_split" not in pool.columns:
        raise HTTPException(status_code=503, detail="Question split metadata is required; refusing to serve an unverified question.")
    split_values = pool["question_split"].fillna("").astype(str).str.strip().str.casefold()
    safe_labels = {"train", "training", "validation", "valid", "val"}
    safe_pool = pool[split_values.isin(safe_labels)].copy()
    if safe_pool.empty:
        raise HTTPException(status_code=503, detail="No train/validation questions are available; test questions are never served to learners.")
    pool = safe_pool

    with db_connection() as conn:
        used = {
            row[0]
            for row in conn.execute(
                "SELECT question_id FROM sessions WHERE learner_id = ? AND concept_id = ?",
                (learner_id, concept_id),
            ).fetchall()
        }
        last = conn.execute(
            "SELECT question_id FROM sessions WHERE learner_id = ? AND concept_id = ? ORDER BY created_at DESC LIMIT 1",
            (learner_id, concept_id),
        ).fetchone()

    available = pool[~pool["question_id"].isin(used)]
    if available.empty:
        last_id = last[0] if last else ""
        available = pool[pool["question_id"].ne(last_id)]
    if available.empty:
        available = pool
    return available.sample(n=1).iloc[0]


def make_student_feedback(prediction: dict[str, Any], source: dict[str, Any], svc: Services) -> dict[str, Any]:
    # Compose intervention content using the same selected intervention table and selector as v0.3.1.
    raw_feedback = feedback_core.compose_feedback(prediction, source, svc.taxonomy, svc.interventions)
    status = str(prediction.get("pipeline_status", ""))
    correctness = str(prediction.get("correctness_label", ""))
    misconception_id = str(prediction.get("misconception_id", ""))
    tax = svc.taxonomy.get(misconception_id, {}) if misconception_id else {}
    short_name = str(tax.get("short_name", "the target concept"))
    feedback_mode_override = ""

    if status == "diagnosed":
        if correctness == "partially_correct":
            title = "Good start — let's strengthen one part"
            message = f"Your answer shows some correct understanding. One part may be related to {short_name}. Review the explanation, then try the follow-up question."
        else:
            title = "Let's work through this idea"
            message = f"Your answer may show a misunderstanding related to {short_name}. Use the step-by-step support below, then answer the follow-up."
        diagnosis = {
            "misconception_id": misconception_id,
            "label": short_name,
        }
    elif status == "abstained_by_diagnosis_gate":
        diagnosis = None
        answer_lower = str(source.get("student_answer", "")).casefold()
        question_lower = str(source.get("question_text", "")).casefold()
        has_learning_rate = "learning rate" in answer_lower and "learning rate" in question_lower
        has_epoch = ("epoch" in answer_lower or "epochs" in answer_lower) and ("epoch" in question_lower or "epochs" in question_lower)
        is_gradient_descent = str(source.get("concept_id", "")) == "GD_01"

        if is_gradient_descent and has_learning_rate and has_epoch:
            # Concept-level clarification only. No specific misconception is asserted.
            title = "Let's separate learning rate from epochs"
            message = (
                "Your answer refers to both learning rate and epochs, but the system "
                "did not reach a safe threshold for a specific diagnosis. Let's check "
                "what each control changes before assigning a misconception."
            )
            hint = (
                "Think about two different scales: an individual parameter update "
                "and one complete pass through the training data."
            )
            explanation = (
                "Learning rate and epoch count describe different parts of training. "
                "One acts at each gradient update; the other counts complete passes "
                "through the training set. Use that distinction to review your statement."
            )
            follow_up = (
                "Which setting controls the size of each gradient update (learning rate), "
                "and which setting controls the number of epochs (complete passes over "
                "the training data)? Explain how reducing each one changes training."
            )
            feedback_mode_override = "targeted_conceptual_clarification"
        else:
            title = "Let's understand your reasoning"
            message = "The system could not identify enough evidence for a specific misconception. Explain how you reached your answer."
            hint = "Show the rule, step, or assumption you used to reach your answer."
            explanation = "No specific misconception has been assigned. We need a little more evidence before choosing a targeted explanation."
            follow_up = "Can you explain your reasoning step by step or give a small example?"
            feedback_mode_override = "diagnostic_clarification"
    elif status == "abstained_by_misconception_confidence":
        title = "A little more explanation is needed"
        message = "Your answer does not clearly match one of the known misconception patterns. We will not force a diagnosis."
        diagnosis = None
        hint = "Add the reason or rule behind your answer."
        explanation = "No specific misconception was selected because the evidence was not strong enough."
        follow_up = "What made you choose this answer? Explain it in one or two steps."
    elif status == "abstained_concept_mismatch":
        title = "Let's reconnect this to the question"
        message = "The predicted concept did not match the question's learning concept, so no specific diagnosis was returned."
        diagnosis = None
        hint = "Re-read the question and identify the concept it is asking about."
        explanation = "The system stopped the diagnosis to avoid assigning a misconception from a different concept."
        follow_up = "Which part of the question guided your answer?"
    elif status == "abstained_insufficient_evidence":
        title = "Please add a little more detail"
        message = "There is not enough information in the response to assess the concept. Add a reason or a short example."
        diagnosis = None
        hint = "Include one reason, calculation, or example that shows your thinking."
        explanation = "More evidence is needed before the system can assess your understanding."
        follow_up = "Can you explain why you chose this answer?"
    elif status == "no_misconception_for_correct_answer":
        title = "Well done — your answer is correct"
        message = "Your answer was classified as correct. Try applying the same idea to a new situation."
        diagnosis = None
        hint = "State the rule in your own words, then apply it to a different example."
        explanation = "No misconception was assigned because the answer was classified as correct."
        follow_up = "Can you give a new example that uses the same idea?"
    elif status == "off_topic":
        title = "Let's return to the question"
        message = "Your response appears unrelated to the question. Read the prompt again and answer the specific task it asks."
        diagnosis = None
        hint = str(source.get("question_text", "Focus on the question's main task."))
        explanation = "No conceptual diagnosis was returned for an off-topic response."
        follow_up = "Can you answer the original question directly?"
    else:
        title = "Let's clarify your answer"
        message = "The system did not return a specific diagnosis. Please explain one step of your reasoning."
        diagnosis = None
        hint = "Add one step that shows how you reached your answer."
        explanation = "The system chose a safe clarification path rather than assuming a misconception."
        follow_up = "Can you explain how you reached your answer?"

    if status == "diagnosed":
        hint = raw_feedback.get("feedback_hint", "")
        explanation = raw_feedback.get("feedback_explanation", "")
        follow_up = raw_feedback.get("remediation_question", "")

    # All student-facing strings and intervention content are English.
    return {
        "mode": feedback_mode_override or raw_feedback.get("feedback_mode", status),
        "title": title,
        "message": message,
        "hint": hint,
        "explanation": explanation,
        "follow_up_question": follow_up,
        "intervention_type": raw_feedback.get("selected_intervention_type", ""),
        "intervention_difficulty": raw_feedback.get("selected_intervention_difficulty", ""),
        "intervention_id": raw_feedback.get("selected_intervention_id", ""),
        "intervention_validation_status": raw_feedback.get("intervention_validation_status", "not_available"),
        "diagnosis": diagnosis,
        "diagnosis_note": "The intervention content is an AI-revised draft pending instructor review.",
    }


@app.get(f"{API_PREFIX}/health")
def health() -> dict[str, Any]:
    svc = getattr(app.state, "services", services)
    ready = bool(svc.ready)
    return {
        "status": "ok" if ready else "not_ready",
        "mode": "gemini_primary",
        "evaluation_provider": "gemini",
        "gemini_ready": bool(svc.gemini is not None and svc.gemini.enabled),
        "local_ml_authoritative": False,
        "models_loaded": False,
        "questions_loaded": 0 if svc.questions is None else int(len(svc.questions)),
        "concepts": 0 if svc.questions is None else int(svc.questions["concept_id"].nunique()),
        "evidence_contract_review_status": "pending_human_sme_review",
    }


@app.get(f"{API_PREFIX}/concepts")
def concepts() -> dict[str, Any]:
    svc = get_services()
    result = []
    for concept_id, frame in svc.questions.groupby("concept_id"):
        result.append({
            "concept_id": concept_id,
            "title": str(frame.iloc[0].get("concept_name", CONCEPT_NAMES.get(concept_id, concept_id))),
            "question_count": int(len(frame)),
        })
    return {"concepts": result}


def validate_gemini_answer_result(
    result: Any, taxonomy: dict[str, dict[str, str]], expected_concept_id: str
) -> list[dict[str, Any]]:
    """Validate provider output before it can affect persisted learner state."""
    if not isinstance(result, dict):
        raise ValueError("Gemini answer must be a JSON object.")
    if result.get("available") is not True or result.get("status") != "completed":
        raise ValueError("Gemini answer is not a completed assessment.")
    # Strict JSON serialization rejects NaN/Infinity and non-serializable provider values.
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    allowed_correctness = {"correct", "partially_correct", "incorrect", "insufficient_evidence", "off_topic"}
    if result.get("correctness") not in allowed_correctness:
        raise ValueError("Gemini returned an unsupported correctness label.")
    for field in ("feedback", "follow_up_question"):
        value = result.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Gemini field {field} must be a non-empty string.")
    for field in ("key_points", "evidence", "misconception_candidates"):
        if not isinstance(result.get(field, []), list):
            raise ValueError(f"Gemini field {field} must be a list.")
    coverage = result.get("key_points_coverage", 0.0)
    if isinstance(coverage, bool) or not isinstance(coverage, (int, float)) or not 0.0 <= float(coverage) <= 1.0:
        raise ValueError("Gemini key_points_coverage must be a finite number between 0 and 1.")
    for field in ("required_key_points_coverage", "supporting_key_points_coverage", "all_key_points_coverage"):
        value = result.get(field)
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0.0 <= float(value) <= 1.0
        ):
            raise ValueError(f"Gemini {field} must be a number between 0 and 1.")
    candidates = result.get("misconception_candidates", [])
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("Each misconception candidate must be an object.")
        if candidate.get("semantic_validation") == "supported_pending_sme_review":
            mid = candidate.get("misconception_id")
            if not isinstance(mid, str) or not mid.strip() or mid not in taxonomy:
                raise ValueError("Gemini supported a misconception outside the project taxonomy.")
            if str(taxonomy[mid].get("concept_id", "")).strip() != expected_concept_id:
                raise ValueError("Gemini misconception candidate belongs to a different concept.")
    return candidates


def _reset_answer_for_retry(session_id: str) -> None:
    with db_connection() as conn:
        conn.execute(
            "UPDATE sessions SET status = 'awaiting_answer', updated_at = ? WHERE session_id = ? AND learner_id = ? AND status = 'evaluating_answer'",
            (now_iso(), session_id, LOCAL_LEARNER_ID),
        )


def _reset_follow_up_for_retry(session_id: str) -> None:
    with db_connection() as conn:
        conn.execute(
            "UPDATE sessions SET follow_up_status = 'awaiting_response', updated_at = ? WHERE session_id = ? AND learner_id = ? AND follow_up_status = 'evaluating'",
            (now_iso(), session_id, LOCAL_LEARNER_ID),
        )


@app.post(f"{API_PREFIX}/sessions")
def create_session(payload: CreateSessionRequest) -> dict[str, Any]:
    svc = get_services()

    candidates = get_adaptive_question_candidates(
        svc,
        payload.concept_id,
        LOCAL_LEARNER_ID,
    )

    learner_profile = build_learner_profile(
        LOCAL_LEARNER_ID,
        payload.concept_id,
    )

    candidate_payload = [
        public_question(row)
        for _, row in candidates.iterrows()
    ]

    try:
        decision = svc.gemini.recommend_next_step(
            learner_profile=learner_profile,
            candidate_questions=candidate_payload,
            concept_id=payload.concept_id,
        )
    except Exception:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "GEMINI_ADAPTIVE_DECISION_UNAVAILABLE",
                "message": "Gemini could not make the next learning decision. Retry session creation.",
            },
        )

    if (
        not isinstance(decision, dict)
        or decision.get("available") is not True
        or decision.get("status") != "completed"
    ):
        detail = {
            "code": "GEMINI_ADAPTIVE_DECISION_UNAVAILABLE",
            "message": "Gemini adaptive decision is unavailable. No session was created.",
        }

        if isinstance(decision, dict):
            for key in (
                "execution_stage",
                "execution_error_type",
                "execution_http_status",
                "execution_retryability",
            ):
                if decision.get(key) is not None:
                    detail[key] = decision[key]

        raise HTTPException(status_code=503, detail=detail)

    selected_id = str(
        decision.get("selected_question_id", "")
    ).strip()

    selected_rows = candidates[
        candidates["question_id"].astype(str).eq(selected_id)
    ]

    if not selected_id or len(selected_rows) != 1:
        raise HTTPException(
            status_code=502,
            detail={
                "code": "GEMINI_ADAPTIVE_DECISION_INVALID",
                "message": "Gemini selected a question outside the safe candidate set. No session was created.",
            },
        )

    question = selected_rows.iloc[0]
    public = public_question(question)

    allowed_actions = {
        "targeted_practice",
        "reteach_then_practice",
        "transfer_practice",
        "spaced_review",
        "evidence_gathering",
    }

    action = str(
        decision.get("learning_action", "")
    ).strip()

    rationale = str(
        decision.get("rationale", "")
    ).strip()[:700]

    target_skill = str(
        decision.get("target_skill", public["skill"])
    ).strip()[:180]

    guidance = str(
        decision.get("intervention_guidance", "")
    ).strip()[:900]

    if (
        action not in allowed_actions
        or not rationale
        or not target_skill
        or not guidance
    ):
        raise HTTPException(
            status_code=502,
            detail={
                "code": "GEMINI_ADAPTIVE_DECISION_INVALID",
                "message": "Gemini returned an incomplete or unsupported decision. No session was created.",
            },
        )

    recommendation = {
        "decision_source": "gemini",
        "learning_action": action,
        "rationale": rationale,
        "target_skill": target_skill,
        "intervention_guidance": guidance,
        "mastery_status": "not_established",
        "review_status": "pending_human_review",
    }

    session_id = f"AT-{uuid.uuid4().hex.upper()}"
    timestamp = now_iso()

    with db_connection() as conn:
        conn.execute(
            """INSERT INTO sessions (
                session_id, learner_id, concept_id, question_id,
                question_text, difficulty, skill, question_type,
                adaptive_recommendation_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                session_id,
                LOCAL_LEARNER_ID,
                public["concept_id"],
                public["question_id"],
                public["question_text"],
                public["difficulty"],
                public["skill"],
                public["question_type"],
                json.dumps(recommendation, ensure_ascii=False),
                timestamp,
                timestamp,
            ),
        )

    return {
        "session_id": session_id,
        **public,
        "status": "created",
        "question_source": "project_questions_csv",
        "selection_source": "gemini_adaptive_decision",
        "adaptive_recommendation": recommendation,
    }


@app.post(f"{API_PREFIX}/sessions/{{session_id}}/answers")
def submit_answer(session_id: str, payload: AnswerRequest) -> dict[str, Any]:
    svc = get_services()
    answer_text = payload.answer_text.strip()
    with db_connection() as conn:
        session = conn.execute(
            "SELECT * FROM sessions WHERE session_id = ? AND learner_id = ?",
            (session_id, LOCAL_LEARNER_ID),
        ).fetchone()
        if session is None:
            raise HTTPException(status_code=404, detail="Learning session not found")
        if session["status"] != "awaiting_answer":
            raise HTTPException(status_code=409, detail="An answer has already been submitted for this session")

    question_matches = svc.questions[svc.questions["question_id"].eq(str(session["question_id"]))]
    if question_matches.empty:
        raise HTTPException(status_code=500, detail="The source question is unavailable.")
    question_record = question_matches.iloc[0].to_dict()

    # Atomic reservation: persist the first answer and reject concurrent/different retries.
    with db_connection() as conn:
        cursor = conn.execute(
            """UPDATE sessions
               SET status = 'evaluating_answer',
                   student_answer = CASE WHEN student_answer = '' THEN ? ELSE student_answer END,
                   updated_at = ?
               WHERE session_id = ? AND learner_id = ?
                 AND status = 'awaiting_answer'
                 AND (student_answer = '' OR student_answer = ?)""",
            (answer_text, now_iso(), session_id, LOCAL_LEARNER_ID, answer_text),
        )
        if cursor.rowcount != 1:
            raise HTTPException(status_code=409, detail="This answer is already being evaluated, was submitted, or differs from the saved answer.")
        session = conn.execute(
            "SELECT * FROM sessions WHERE session_id = ? AND learner_id = ?",
            (session_id, LOCAL_LEARNER_ID),
        ).fetchone()

    try:
        gemini_result = svc.gemini.analyze(
            question=question_record, student_answer=str(session["student_answer"]),
            taxonomy=svc.taxonomy, evidence_contracts=svc.evidence_contracts,
        )
        if not isinstance(gemini_result, dict):
            raise ValueError("Gemini returned a malformed answer payload.")
        if gemini_result.get("available") is not True or gemini_result.get("status") != "completed":
            raise HTTPException(status_code=503, detail={
                "code": "GEMINI_EVALUATION_UNAVAILABLE",
                "message": "Gemini could not evaluate this answer. Your original answer has been retained; retry with the same answer when the service is available.",
                "provider_status": gemini_result.get("status", "unknown"),
                "execution_stage": gemini_result.get("execution_stage"),
                "execution_http_status": gemini_result.get("execution_http_status"),
                "retryability": gemini_result.get("execution_retryability", "unknown"),
            })

        candidates = validate_gemini_answer_result(gemini_result, svc.taxonomy, str(session["concept_id"]))
        supported = [x for x in candidates if x.get("semantic_validation") == "supported_pending_sme_review"]
        diagnosis = None
        if len(supported) == 1:
            mid = supported[0]["misconception_id"]
            tax = svc.taxonomy[mid]
            diagnosis = {
                "misconception_id": mid,
                "label": str(tax.get("short_name") or tax.get("misconception_name") or mid),
                "status": "candidate_pending_human_sme_review",
            }
        correctness = str(gemini_result["correctness"])
        feedback_text = str(gemini_result["feedback"])
        feedback = {
            "mode": "gemini_semantic_assessment",
            "title": "Good work — let's strengthen your understanding" if correctness == "correct" else "Let's work through your reasoning",
            "message": feedback_text,
            "hint": "Use the key points and evidence below to review your reasoning.",
            "explanation": feedback_text,
            "follow_up_question": str(gemini_result["follow_up_question"]),
            "intervention_type": "gemini_generated",
            "intervention_difficulty": str(session["difficulty"] or ""),
            "intervention_id": "",
            "intervention_validation_status": "ai_generated_pending_instructor_review",
            "diagnosis": diagnosis,
            "diagnosis_note": "Any misconception candidate remains pending human/SME review.",
            "key_points": gemini_result.get("key_points", []),
            "key_points_coverage": float(gemini_result.get("key_points_coverage", 0.0)),
            "required_key_points_coverage": float(gemini_result.get("required_key_points_coverage", gemini_result.get("key_points_coverage", 0.0))),
            "supporting_key_points_coverage": float(gemini_result.get("supporting_key_points_coverage", 0.0)),
            "all_key_points_coverage": float(gemini_result.get("all_key_points_coverage", gemini_result.get("key_points_coverage", 0.0))),
            "required_key_points_count": int(gemini_result.get("required_key_points_count", len(gemini_result.get("key_points", [])))),
            "supporting_key_points_count": int(gemini_result.get("supporting_key_points_count", 0)),
            "misconception_candidates": candidates,
            "evidence": gemini_result.get("evidence", []),
        }
        safe_prediction = {
            "correctness_label": correctness,
            "pipeline_status": "gemini_semantic_assessment",
            "diagnosis_validation_status": gemini_result.get("diagnosis_validation_status", "not_run"),
            "misconception_candidate_count": len(candidates),
            "assessment_source": "gemini",
        }
        result = {
            "session_id": session_id, "status": "evaluated", "evaluated": True,
            "pipeline_status": "gemini_semantic_assessment", "prediction": safe_prediction,
            "feedback": feedback, "gemini": gemini_result, "follow_up_status": "awaiting_response",
            "mastery_status": "not_established", "review_status": "pending_human_sme_review",
            "message": "Your answer was evaluated by Gemini semantic assessment.",
        }
        prediction_json = json.dumps(safe_prediction, ensure_ascii=False, allow_nan=False)
        feedback_json = json.dumps(result, ensure_ascii=False, allow_nan=False)
        with db_connection() as conn:
            cursor = conn.execute(
                """UPDATE sessions SET status = 'answer_evaluated',
                   prediction_json = ?, feedback_json = ?, follow_up_status = ?, updated_at = ?
                   WHERE session_id = ? AND learner_id = ? AND status = 'evaluating_answer'""",
                (prediction_json, feedback_json, "awaiting_response", now_iso(), session_id, LOCAL_LEARNER_ID),
            )
            if cursor.rowcount != 1:
                raise HTTPException(status_code=409, detail="The answer evaluation state changed; please reload the session.")
        return result
    except HTTPException:
        _reset_answer_for_retry(session_id)
        raise
    except Exception as exc:
        logger.exception("Gemini answer post-processing failed for local session %s", session_id)
        _reset_answer_for_retry(session_id)
        raise HTTPException(status_code=502, detail={
            "code": "GEMINI_ANSWER_INVALID",
            "message": "The assessment could not be safely processed. Your original answer was retained; retry with the same answer.",
        }) from exc


@app.post(f"{API_PREFIX}/sessions/{{session_id}}/follow-up")
def submit_follow_up(session_id: str, payload: FollowUpRequest) -> dict[str, Any]:
    svc = get_services()
    follow_answer = payload.follow_up_answer.strip()
    with db_connection() as conn:
        session = conn.execute(
            "SELECT * FROM sessions WHERE session_id = ? AND learner_id = ?",
            (session_id, LOCAL_LEARNER_ID),
        ).fetchone()
        if session is None:
            raise HTTPException(status_code=404, detail="Learning session not found")
        if session["status"] != "answer_evaluated":
            raise HTTPException(status_code=409, detail="Submit the original answer before the follow-up response")
        saved_answer = str(session["follow_up_answer"] or "").strip()
        if saved_answer and saved_answer != follow_answer:
            raise HTTPException(status_code=409, detail="A different follow-up response cannot replace the saved response; retry with the original text.")
        if session["follow_up_status"] != "awaiting_response":
            raise HTTPException(status_code=409, detail="This session does not have a pending follow-up question")
        try:
            prior_result = json.loads(str(session["feedback_json"] or "{}"))
        except (json.JSONDecodeError, TypeError):
            prior_result = {}

    question_matches = svc.questions[svc.questions["question_id"].eq(str(session["question_id"]))]
    if question_matches.empty:
        raise HTTPException(status_code=500, detail="The source question is unavailable.")
    question_record = question_matches.iloc[0].to_dict()
    prior_gemini = prior_result.get("gemini", {}) if isinstance(prior_result, dict) else {}
    prior_feedback = prior_result.get("feedback", {}) if isinstance(prior_result, dict) else {}
    if not isinstance(prior_feedback, dict):
        prior_feedback = {}
    follow_up_question = str(prior_feedback.get("follow_up_question", ""))

    # Save the exact answer before contacting the provider. A retry must match it.
    with db_connection() as conn:
        cursor = conn.execute(
            """UPDATE sessions
               SET follow_up_answer = CASE WHEN follow_up_answer = '' THEN ? ELSE follow_up_answer END,
                   follow_up_status = 'evaluating', updated_at = ?
               WHERE session_id = ? AND learner_id = ?
                 AND status = 'answer_evaluated'
                 AND follow_up_status = 'awaiting_response'
                 AND (follow_up_answer = '' OR follow_up_answer = ?)""",
            (follow_answer, now_iso(), session_id, LOCAL_LEARNER_ID, follow_answer),
        )
        if cursor.rowcount != 1:
            raise HTTPException(status_code=409, detail="This follow-up is already being evaluated or a different response was saved.")

    try:
        assessment = svc.gemini.assess_follow_up(
            question=question_record, initial_answer=str(session["student_answer"] or ""),
            follow_up_question=follow_up_question, prior_assessment=prior_gemini,
            follow_up_answer=follow_answer, taxonomy=svc.taxonomy,
        )
        if not isinstance(assessment, dict) or assessment.get("available") is not True or assessment.get("status") != "completed":
            provider_status = assessment.get("status", "unknown") if isinstance(assessment, dict) else "malformed_response"
            raise HTTPException(status_code=503, detail={
                "code": "GEMINI_FOLLOW_UP_UNAVAILABLE",
                "message": "Gemini could not assess the follow-up. Your response was retained; retry later with the same text.",
                "provider_status": provider_status,
                "execution_stage": assessment.get("execution_stage") if isinstance(assessment, dict) else None,
                "execution_http_status": assessment.get("execution_http_status") if isinstance(assessment, dict) else None,
                "retryability": assessment.get("execution_retryability", "unknown") if isinstance(assessment, dict) else "unknown",
            })
        json.dumps(assessment, ensure_ascii=False, allow_nan=False)
        with db_connection() as conn:
            cursor = conn.execute(
                """UPDATE sessions SET follow_up_status = ?,
                   follow_up_assessment_json = ?, updated_at = ?
                   WHERE session_id = ? AND learner_id = ?
                     AND status = 'answer_evaluated' AND follow_up_status = 'evaluating'
                     AND follow_up_answer = ?""",
                ("completed_gemini", json.dumps(assessment, ensure_ascii=False, allow_nan=False),
                 now_iso(), session_id, LOCAL_LEARNER_ID, follow_answer),
            )
            if cursor.rowcount != 1:
                raise HTTPException(status_code=409, detail="The follow-up state changed; please reload the session.")
        return {
            "session_id": session_id, "status": "completed_gemini", "evaluated": True,
            "assessment": assessment, "assessment_method": "gemini_semantic",
            "mastery_status": "not_established", "review_status": "pending_human_review",
            "message": "Gemini semantically assessed your follow-up response. Mastery is not established by one response.",
        }
    except HTTPException:
        _reset_follow_up_for_retry(session_id)
        raise
    except Exception as exc:
        logger.exception("Gemini follow-up processing failed for local session %s", session_id)
        _reset_follow_up_for_retry(session_id)
        raise HTTPException(status_code=502, detail={
            "code": "GEMINI_FOLLOW_UP_INVALID",
            "message": "The follow-up could not be safely processed. Your response was retained; retry with the same text.",
        }) from exc


def _safe_json_object(raw_value: Any) -> dict[str, Any]:
    """Decode a persisted JSON object without failing report retrieval."""
    if not raw_value:
        return {}
    try:
        decoded = json.loads(str(raw_value))
    except (json.JSONDecodeError, TypeError, ValueError):
        return {}
    return decoded if isinstance(decoded, dict) else {}


@app.get(f"{API_PREFIX}/sessions/{{session_id}}")
def get_session_details(session_id: str) -> dict[str, Any]:
    """Return the saved report for the requesting local learner; never re-run Gemini."""
    with db_connection() as conn:
        row = conn.execute(
            """SELECT session_id, concept_id, question_id, question_text,
                      difficulty, skill, question_type, status, student_answer,
                      prediction_json, feedback_json, follow_up_answer,
                      follow_up_status, follow_up_assessment_json,
                      adaptive_recommendation_json,
                      created_at, updated_at
               FROM sessions
               WHERE session_id = ? AND learner_id = ?""",
            (session_id, LOCAL_LEARNER_ID),
        ).fetchone()

    if row is None:
        # A session belonging to another learner is indistinguishable from a missing session.
        raise HTTPException(status_code=404, detail="Learning session not found.")

    saved_result = _safe_json_object(row["feedback_json"])
    prediction = _safe_json_object(row["prediction_json"])
    feedback = saved_result.get("feedback")
    if not isinstance(feedback, dict):
        feedback = {}
    gemini_result = saved_result.get("gemini")
    if not isinstance(gemini_result, dict):
        gemini_result = {}
    follow_up_assessment = _safe_json_object(row["follow_up_assessment_json"])
    adaptive_recommendation = _safe_json_object(
        row["adaptive_recommendation_json"]
    )

    return {
        "session": {
            "session_id": str(row["session_id"]),
            "concept_id": str(row["concept_id"]),
            "question_id": str(row["question_id"]),
            "difficulty": str(row["difficulty"] or ""),
            "skill": str(row["skill"] or ""),
            "question_type": str(row["question_type"] or ""),
            "status": str(row["status"]),
            "follow_up_status": str(row["follow_up_status"]),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        },
        "question": {
            "question_id": str(row["question_id"]),
            "concept_id": str(row["concept_id"]),
            "question_text": str(row["question_text"]),
        },
        "student_answer": str(row["student_answer"] or ""),
        "prediction": prediction,
        "feedback": feedback,
        "gemini": gemini_result,
        "follow_up": {
            "question": str(feedback.get("follow_up_question") or ""),
            "answer": str(row["follow_up_answer"] or ""),
            "status": str(row["follow_up_status"]),
            "assessment": follow_up_assessment,
        },
        "adaptive_recommendation": adaptive_recommendation,
        "mastery_status": str(saved_result.get("mastery_status") or "not_established"),
        "review_status": str(saved_result.get("review_status") or "pending_human_sme_review"),
        "report_available": bool(prediction or feedback or gemini_result or follow_up_assessment),
    }


@app.get(f"{API_PREFIX}/history")
def history(limit: int = 30) -> dict[str, Any]:
    get_services()
    safe_limit = max(1, min(limit, 100))
    with db_connection() as conn:
        rows = conn.execute(
            "SELECT session_id, concept_id, question_id, status, created_at, follow_up_status FROM sessions WHERE learner_id = ? ORDER BY created_at DESC LIMIT ?",
            (LOCAL_LEARNER_ID, safe_limit),
        ).fetchall()
    return {"sessions": [dict(row) for row in rows]}


@app.get(f"{API_PREFIX}/progress")
def progress() -> dict[str, Any]:
    get_services()
    with db_connection() as conn:
        rows = conn.execute(
            "SELECT concept_id, COUNT(*) AS sessions, SUM(CASE WHEN status = 'answer_evaluated' THEN 1 ELSE 0 END) AS evaluated FROM sessions WHERE learner_id = ? GROUP BY concept_id",
            (LOCAL_LEARNER_ID,),
        ).fetchall()
    # Deliberately no mastery inference from one or more unvalidated prototype scores.
    return {
        "learner_id": LOCAL_LEARNER_ID,
        "concepts": [dict(row) for row in rows],
        "mastery_status": "not_established",
        "note": "Progress counts are recorded activity only; mastery is not inferred by this prototype.",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=int(os.getenv("API_PORT", "8000")), reload=False)
