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
    question = select_question(svc, payload.concept_id, LOCAL_LEARNER_ID)
    public = public_question(question)
    session_id = f"AT-{uuid.uuid4().hex.upper()}"
    timestamp = now_iso()
    with db_connection() as conn:
        conn.execute(
            """INSERT INTO sessions (
                session_id, learner_id, concept_id, question_id, question_text,
                difficulty, skill, question_type, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                session_id, LOCAL_LEARNER_ID, public["concept_id"], public["question_id"],
                public["question_text"], public["difficulty"], public["skill"],
                public["question_type"], timestamp, timestamp,
            ),
        )
    return {
        "session_id": session_id,
        **public,
        "status": "created",
        "question_source": "project_questions_csv",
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
