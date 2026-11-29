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
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(os.getenv("ADAPTIVE_TUTOR_ROOT", Path(__file__).resolve().parents[1])).resolve()
CORE_DIR = Path(__file__).resolve().parent / "core"
sys.path.insert(0, str(CORE_DIR))

import integrated_inference_candidate as base  # noqa: E402
import adaptive_feedback_engine_candidate_v0_3_1 as feedback_core  # noqa: E402
import follow_up_assessment_engine_candidate_v0_2 as follow_up_core  # noqa: E402

# Gemini and Fusion are optional: their import/initialization must never
# prevent the existing Local ML backend from starting.
try:
    from gemini_service_semantic_validation_candidate_v0_4_2 import GeminiSemanticAnalyzer  # noqa: E402
    from fusion_engine import resolve_assessments  # noqa: E402
except Exception:
    GeminiSemanticAnalyzer = None  # type: ignore[assignment,misc]
    resolve_assessments = None  # type: ignore[assignment]
    logger.exception("Optional Gemini/Fusion imports failed; Local ML remains available.")

API_PREFIX = "/api/v1"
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
        sklearn_version = __import__("sklearn").__version__
        if sklearn_version != base.EXPECTED_SKLEARN_VERSION:
            raise RuntimeError(
                f"scikit-learn version mismatch: runtime={sklearn_version}, "
                f"expected={base.EXPECTED_SKLEARN_VERSION}. Activate the project's .venv."
            )

        paths = {
            "correctness model": resolve_project_path(CORRECTNESS_BUNDLE),
            "misconception model": resolve_project_path(MISCONCEPTION_BUNDLE),
            "diagnosis gate": resolve_project_path(GATE_BUNDLE),
            "open-set threshold report": resolve_project_path(OPEN_SET_REPORT),
            "questions": QUESTIONS_PATH,
            "taxonomy": TAXONOMY_PATH,
            "interventions": INTERVENTIONS_PATH,
        }
        missing = [f"{label}: {path}" for label, path in paths.items() if not path.is_file()]
        if missing:
            raise FileNotFoundError("Backend prerequisites are missing:\n" + "\n".join(missing))

        cb = base.load_bundle(paths["correctness model"], "correctness bundle")
        mb = base.load_bundle(paths["misconception model"], "misconception bundle")
        gb = base.load_bundle(paths["diagnosis gate"], "Diagnosis Gate bundle")
        self.engine = base.AdaptiveTutorInference(cb, mb, gb)
        self.threshold, self.threshold_report = feedback_core.read_open_set_threshold(
            paths["open-set threshold report"], paths["misconception model"]
        )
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

        if len(self.taxonomy) < 12:
            raise ValueError(f"Expected 12 taxonomy keys, loaded {len(self.taxonomy)}")
        if len(self.interventions) < 12:
            raise ValueError(f"Expected 12 intervention keys, loaded {len(self.interventions)}")

        # Gemini runs only when BOTH explicit environment switches are true.
        # Set SYNTHETIC_DATA_ONLY=true only while testing with synthetic or
        # properly anonymized test answers; this flag is an operator assertion,
        # not an automatic detector of personal data.
        self.gemini_synthetic_only = (
            os.getenv("GEMINI_SYNTHETIC_DATA_ONLY", "false").strip().lower() == "true"
        )
        requested_shadow_mode = (
            os.getenv("GEMINI_SHADOW_MODE", "false").strip().lower() == "true"
        )

        self.gemini = None
        self.gemini_shadow_enabled = False
        if requested_shadow_mode and self.gemini_synthetic_only and GeminiSemanticAnalyzer is not None:
            try:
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
                    logger.warning("Gemini is not configured; continuing with Local ML only.")
            except Exception:
                logger.exception("Gemini initialization failed; continuing with Local ML only.")
        elif requested_shadow_mode and not self.gemini_synthetic_only:
            logger.warning(
                "Gemini Shadow Mode was requested but remains disabled: "
                "GEMINI_SYNTHETIC_DATA_ONLY must be true for synthetic-data testing."
            )

        init_db()

    @property
    def ready(self) -> bool:
        return self.engine is not None and self.questions is not None and self.threshold is not None


services = Services()


@asynccontextmanager
async def lifespan(app: FastAPI):
    services.load()
    app.state.services = services
    yield


app = FastAPI(
    title="Adaptive Tutor AI API",
    version="0.1.1",
    description="Local prototype API for the existing Adaptive Tutor ML pipeline.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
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
        raise HTTPException(status_code=503, detail="The model service is not ready. Check the backend startup log.")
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

    # Keep the previously reserved unseen test questions out of the learner pool.
    if "question_split" in pool.columns:
        safe_pool = pool[~pool["question_split"].str.lower().isin({"test_unseen_question", "test_unseen_questions", "test"})]
        if not safe_pool.empty:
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
    return {
        "status": "ok" if services.ready else "not_ready",
        "mode": "local_model_api",
        "models_loaded": services.engine is not None,
        "questions_loaded": 0 if services.questions is None else int(len(services.questions)),
        "concepts": 0 if services.questions is None else int(services.questions["concept_id"].nunique()),
        "diagnosis_gate_threshold": services.engine.threshold if services.engine else None,
        "misconception_open_set_threshold": services.threshold,
        "scikit_learn_expected": base.EXPECTED_SKLEARN_VERSION,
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


@app.post(f"{API_PREFIX}/sessions")
def create_session(payload: CreateSessionRequest) -> dict[str, Any]:
    svc = get_services()
    question = select_question(svc, payload.concept_id, payload.learner_id)
    public = public_question(question)
    session_id = f"AT-{uuid.uuid4().hex[:16].upper()}"
    timestamp = now_iso()
    with db_connection() as conn:
        conn.execute(
            """INSERT INTO sessions (
                session_id, learner_id, concept_id, question_id, question_text,
                difficulty, skill, question_type, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                session_id, payload.learner_id, public["concept_id"], public["question_id"],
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
    with db_connection() as conn:
        session = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        if session is None:
            raise HTTPException(status_code=404, detail="Learning session not found")
        if session["status"] != "awaiting_answer":
            raise HTTPException(status_code=409, detail="An answer has already been submitted for this session")

    input_row = {
        "response_id": session_id,
        "question_id": session["question_id"],
        "concept_id": session["concept_id"],
        "question_text": session["question_text"],
        "student_answer": payload.answer_text.strip(),
    }
    prediction = svc.engine.predict_one(
        question_id=input_row["question_id"],
        concept_id=input_row["concept_id"],
        question_text=input_row["question_text"],
        student_answer=input_row["student_answer"],
        response_id=session_id,
    )
    frame = pd.DataFrame([prediction])
    frame = feedback_core.apply_open_set_policy(frame, svc.engine, pd.DataFrame([input_row]), svc.threshold)
    final_prediction = frame.iloc[0].to_dict()
    # Preserve the Local ML prediction as the sole source of student-facing
    # feedback in this initial Shadow Mode integration.
    student_feedback = make_student_feedback(final_prediction, input_row, svc)

    gemini_shadow_result: dict[str, Any] | None = None
    fusion_result: dict[str, Any] | None = None
    if svc.gemini_shadow_enabled and svc.gemini is not None and resolve_assessments is not None:
        try:
            question_matches = svc.questions[
                svc.questions["question_id"].eq(str(session["question_id"]))
            ]
            if question_matches.empty:
                raise ValueError("The source question row was not found for Gemini analysis.")

            question_record = question_matches.iloc[0].to_dict()
            gemini_shadow_result = svc.gemini.analyze(
                question=question_record,
                student_answer=input_row["student_answer"],
                taxonomy=svc.taxonomy,
                evidence_contracts=svc.evidence_contracts,
            )
            fusion_result = resolve_assessments(
                final_prediction,
                gemini_shadow_result,
            )
        except Exception as exc:
            # A Gemini/Fusion problem must never interrupt the Local ML response.
            logger.warning(
                "Gemini Shadow Mode failed; Local ML response is unchanged. Error type: %s",
                type(exc).__name__,
            )
            gemini_shadow_result = {
                "available": False,
                "status": "integration_error",
                "correctness": "insufficient_evidence",
                "misconception_ids": [],
                "evidence": [],
                "confidence": 0.0,
                "feedback": "",
                "recommended_action": "use_local_ml_only",
            }
            try:
                fusion_result = resolve_assessments(
                    final_prediction,
                    gemini_shadow_result,
                )
            except Exception:
                logger.exception("Fusion comparison failed; Local ML response is unchanged.")
                fusion_result = {
                    "mode": "shadow",
                    "comparison_status": "comparison_error",
                    "agreement": "not_comparable",
                    "fusion_decision": "local_ml_unchanged",
                    "fusion_reason": "Gemini/Fusion failed; Local ML remains authoritative.",
                    "mastery_status": "not_established",
                }
    pipeline_status = str(final_prediction.get("pipeline_status", ""))
    safe_prediction = {
        "correctness_label": str(final_prediction.get("correctness_label", "")),
        "pipeline_status": pipeline_status,
        "diagnosis_gate_decision": str(final_prediction.get("diagnosis_gate_decision", "")),
        "misconception_confidence_decision": str(final_prediction.get("misconception_confidence_decision", "not_run")),
        "diagnosis_gate_threshold": float(final_prediction.get("diagnosis_gate_threshold", svc.engine.threshold)),
        "misconception_confidence_threshold": float(svc.threshold),
    }
    result = {
        "session_id": session_id,
        "status": "evaluated",
        "evaluated": True,
        "pipeline_status": pipeline_status,
        "prediction": safe_prediction,
        "feedback": student_feedback,
        "gemini_shadow": gemini_shadow_result,
        "fusion": fusion_result,
        "follow_up_status": "awaiting_response" if student_feedback["follow_up_question"] else "not_required",
        "mastery_status": "not_established",
        "message": "Your answer was evaluated by the local Adaptive Tutor models.",
    }
    timestamp = now_iso()
    with db_connection() as conn:
        conn.execute(
            """UPDATE sessions SET status = 'answer_evaluated', student_answer = ?,
               prediction_json = ?, feedback_json = ?, follow_up_status = ?, updated_at = ?
               WHERE session_id = ? AND status = 'awaiting_answer'""",
            (
                payload.answer_text.strip(), json.dumps(safe_prediction),
                json.dumps(result), result["follow_up_status"], timestamp, session_id,
            ),
        )
    return result


@app.post(f"{API_PREFIX}/sessions/{{session_id}}/follow-up")
def submit_follow_up(session_id: str, payload: FollowUpRequest) -> dict[str, Any]:
    svc = get_services()

    with db_connection() as conn:
        session = conn.execute(
            "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()

        if session is None:
            raise HTTPException(status_code=404, detail="Learning session not found")
        if session["status"] != "answer_evaluated":
            raise HTTPException(
                status_code=409,
                detail="Submit the original answer before the follow-up response",
            )
        if str(session["follow_up_answer"] or "").strip():
            raise HTTPException(
                status_code=409,
                detail="A follow-up response has already been submitted",
            )
        if session["follow_up_status"] != "awaiting_response":
            raise HTTPException(
                status_code=409,
                detail="This session does not have a pending follow-up question",
            )

        question_matches = svc.questions[
            svc.questions["question_id"].eq(str(session["question_id"]))
        ] if svc.questions is not None else pd.DataFrame()

        question_record = (
            question_matches.iloc[0].to_dict()
            if not question_matches.empty
            else {}
        )

        assessment = follow_up_core.assess_follow_up(
            question_record=question_record,
            initial_answer=str(session["student_answer"] or ""),
            follow_up_answer=payload.follow_up_answer.strip(),
        )

        assessment_json = json.dumps(assessment, ensure_ascii=False)
        assessment_status = str(assessment.get("assessment_status", "inconclusive"))

        conn.execute(
            """
            UPDATE sessions
            SET follow_up_answer = ?,
                follow_up_status = ?,
                follow_up_assessment_json = ?,
                updated_at = ?
            WHERE session_id = ?
            """,
            (
                payload.follow_up_answer.strip(),
                assessment_status,
                assessment_json,
                now_iso(),
                session_id,
            ),
        )

    completed = assessment_status == "completed_surface_only"
    return {
        "session_id": session_id,
        "status": assessment_status,
        "evaluated": completed,
        "assessment": assessment,
        "assessment_method": assessment.get("assessment_method"),
        "mastery_status": "not_established",
        "review_status": "pending_human_review",
        "message": (
            "A surface-level key-point coverage comparison is complete. "
            "This does not establish semantic understanding or mastery."
            if completed
            else
            "The follow-up response was saved, but the available evidence was insufficient "
            "for a surface-level comparison. No mastery decision has been made."
        ),
    }


@app.get(f"{API_PREFIX}/history")
def history(learner_id: str = "local-student", limit: int = 30) -> dict[str, Any]:
    get_services()
    safe_limit = max(1, min(limit, 100))
    with db_connection() as conn:
        rows = conn.execute(
            "SELECT session_id, concept_id, question_id, status, created_at, follow_up_status FROM sessions WHERE learner_id = ? ORDER BY created_at DESC LIMIT ?",
            (learner_id, safe_limit),
        ).fetchall()
    return {"sessions": [dict(row) for row in rows]}


@app.get(f"{API_PREFIX}/progress")
def progress(learner_id: str = "local-student") -> dict[str, Any]:
    get_services()
    with db_connection() as conn:
        rows = conn.execute(
            "SELECT concept_id, COUNT(*) AS sessions, SUM(CASE WHEN status = 'answer_evaluated' THEN 1 ELSE 0 END) AS evaluated FROM sessions WHERE learner_id = ? GROUP BY concept_id",
            (learner_id,),
        ).fetchall()
    # Deliberately no mastery inference from one or more unvalidated prototype scores.
    return {
        "learner_id": learner_id,
        "concepts": [dict(row) for row in rows],
        "mastery_status": "not_established",
        "note": "Progress counts are recorded activity only; mastery is not inferred by this prototype.",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=int(os.getenv("API_PORT", "8000")), reload=False)
