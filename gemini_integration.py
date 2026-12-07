"""Safe, opt-in adapter for the merged project's Gemini research assessor."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "research_v0_3" / "data" / "processed"
QUESTION_PATH = DATA_ROOT / "questions.csv"
RESPONSE_PATH = DATA_ROOT / "responses_master.csv"
TAXONOMY_PATH = DATA_ROOT / "misconceptions.csv"
CONTRACT_PATH = DATA_ROOT / "evidence_contracts_candidate_v0_1.json"
GEMINI_503_FALLBACK_MODEL = "gemini-3.5-flash-lite"


def _enabled(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def gemini_mode_enabled() -> bool:
    """Require both source-project opt-in flags; disabled by default."""
    return _enabled(os.getenv("GEMINI_SHADOW_MODE")) and _enabled(
        os.getenv("GEMINI_SYNTHETIC_DATA_ONLY")
    )


@lru_cache(maxsize=1)
def load_gemini_research_data() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, str]], dict[str, Any]]:
    """Load only the source project's train questions and reference metadata."""
    questions = pd.read_csv(QUESTION_PATH, dtype=str, keep_default_na=False)
    required_questions = {
        "question_id", "concept_id", "question_text", "reference_answer",
        "expected_key_points", "possible_misconception_ids", "question_split",
    }
    missing = required_questions - set(questions.columns)
    if missing:
        raise ValueError(f"Gemini question bank is missing fields: {sorted(missing)}")
    questions = questions.loc[questions["question_split"].eq("train")].copy()
    if questions.empty:
        raise ValueError("No training-split questions are available for the Gemini lab")

    responses = pd.read_csv(RESPONSE_PATH, dtype=str, keep_default_na=False)
    if not {"question_id", "student_answer", "split"}.issubset(responses.columns):
        raise ValueError("Gemini response dataset does not match the expected research schema")
    responses = responses.loc[
        responses["split"].eq("train"), ["question_id", "student_answer", "split"]
    ].copy()

    taxonomy_frame = pd.read_csv(TAXONOMY_PATH, dtype=str, keep_default_na=False)
    if not {"misconception_id", "concept_id", "evidence_requirements"}.issubset(taxonomy_frame.columns):
        raise ValueError("Gemini taxonomy does not match the expected research schema")
    taxonomy = {
        str(row["misconception_id"]): {str(k): str(v) for k, v in row.to_dict().items()}
        for _, row in taxonomy_frame.iterrows()
        if str(row["misconception_id"]).strip()
    }

    contracts = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    contract_rows = contracts.get("contracts") if isinstance(contracts, dict) else None
    if not isinstance(contract_rows, list):
        raise ValueError("Gemini evidence contracts must contain a contracts list")
    contract_ids = {
        str(item.get("misconception_id", "")).strip()
        for item in contract_rows if isinstance(item, dict)
    }
    if contract_ids != set(taxonomy):
        raise ValueError("Gemini evidence contracts do not match the research taxonomy")
    return questions.reset_index(drop=True), responses.reset_index(drop=True), taxonomy, contracts


def sample_answer_for_question(question_id: str) -> str:
    """Return a source project's synthetic training example for demo use."""
    _, responses, _, _ = load_gemini_research_data()
    examples = responses.loc[responses["question_id"].eq(str(question_id)), "student_answer"]
    return str(examples.iloc[0]) if not examples.empty else ""


def get_gemini_api_key() -> str:
    """Read a local Streamlit secret first, then a session environment variable."""
    try:
        key = str(__import__("streamlit").secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        key = ""
    return key or os.getenv("GEMINI_API_KEY", "").strip()


def get_gemini_model() -> str:
    """Read the optional configured model without requiring a secrets file."""
    try:
        model = str(__import__("streamlit").secrets.get("GEMINI_MODEL", "")).strip()
    except Exception:
        model = ""
    return model or os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite").strip()


def run_gemini_assessment(
    question_id: str,
    student_answer: str,
    *,
    api_key: str,
    model: str | None = None,
    synthetic_opt_in: bool = False,
) -> dict[str, Any]:
    """Run the upstream assessor on a selected synthetic train-split question."""
    if not gemini_mode_enabled() and not synthetic_opt_in:
        raise RuntimeError("Gemini research mode is disabled; enable both opt-in flags first")
    answer = str(student_answer or "").strip()
    if not answer:
        raise ValueError("Enter a test answer before running Gemini")
    questions, _, taxonomy, contracts = load_gemini_research_data()
    matches = questions.loc[questions["question_id"].eq(str(question_id))]
    if matches.empty:
        raise ValueError("The selected question is not in the research training split")
    if not api_key.strip():
        raise ValueError("A Gemini API key is required for this opt-in analysis")

    # The upstream provider reads its key/model from the environment. The key is
    # kept only in this process; it is never written to the learner database.
    prior_key = os.environ.get("GEMINI_API_KEY")
    prior_model = os.environ.get("GEMINI_MODEL")
    os.environ["GEMINI_API_KEY"] = api_key.strip()
    if model and model.strip():
        os.environ["GEMINI_MODEL"] = model.strip()
    try:
        try:
            from gemini_support.core.gemini_service_semantic_validation_candidate_v0_4_3 import (
                GeminiSemanticAnalyzer,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Optional Gemini packages are missing. Install requirements-gemini.txt first."
            ) from exc
        analyzer = GeminiSemanticAnalyzer()
        if not analyzer.enabled:
            raise RuntimeError("Gemini client could not be initialized; check the key and optional dependencies")
        return analyzer.analyze(
            question=matches.iloc[0].to_dict(),
            student_answer=answer,
            taxonomy=taxonomy,
            evidence_contracts=contracts,
        )
    finally:
        if prior_key is None:
            os.environ.pop("GEMINI_API_KEY", None)
        else:
            os.environ["GEMINI_API_KEY"] = prior_key
        if prior_model is None:
            os.environ.pop("GEMINI_MODEL", None)
        else:
            os.environ["GEMINI_MODEL"] = prior_model


def run_linear_svc_fallback(question_id: str, question: str, student_answer: str) -> dict[str, Any]:
    """Use the active LinearSVC policy without saving research checks or reviews."""
    from demo_support import get_engine

    return get_engine().decide(
        answer=student_answer.strip(),
        question_id=f"gemini-fallback-{question_id}",
        question=question,
        persist_review=False,
    )


def run_gemini_with_fallback(
    question_id: str,
    question: str,
    student_answer: str,
    *,
    api_key: str,
    model: str | None = None,
    synthetic_opt_in: bool = False,
) -> dict[str, Any]:
    """Prefer Gemini for the research page and fall back to the active tutor model on failure."""
    try:
        result = run_gemini_assessment(
            question_id,
            student_answer,
            api_key=api_key,
            model=model,
            synthetic_opt_in=synthetic_opt_in,
        )
        if result.get("available") is True and result.get("status") == "completed":
            return {"provider": "gemini", "result": result, "fallback_reason": None, "model_used": model}
        reason = _gemini_result_failure_reason(result)
    except Exception as exc:
        reason = f"{type(exc).__name__}: {_redact_api_key(str(exc), api_key)}"

    if "503" in reason and model != GEMINI_503_FALLBACK_MODEL:
        try:
            alternate = run_gemini_assessment(
                question_id,
                student_answer,
                api_key=api_key,
                model=GEMINI_503_FALLBACK_MODEL,
                synthetic_opt_in=synthetic_opt_in,
            )
            if alternate.get("available") is True and alternate.get("status") == "completed":
                return {
                    "provider": "gemini",
                    "result": alternate,
                    "fallback_reason": "Primary Gemini model returned 503; the alternate model succeeded.",
                    "model_used": GEMINI_503_FALLBACK_MODEL,
                }
            reason = f"{reason}; alternate Gemini model: {_gemini_result_failure_reason(alternate)}"
        except Exception as exc:
            reason = (
                f"{reason}; alternate Gemini model failed: "
                f"{type(exc).__name__}: {_redact_api_key(str(exc), api_key)}"
            )

    fallback = run_linear_svc_fallback(question_id, question, student_answer)
    return {"provider": "linear_svc", "result": fallback, "fallback_reason": reason}


def _redact_api_key(message: str, api_key: str) -> str:
    """Keep useful API diagnostics while removing the configured credential."""
    import re

    safe = str(message or "").replace("\n", " ").replace("\r", " ")
    if api_key:
        safe = safe.replace(api_key, "[REDACTED]")
    safe = re.sub(r"(?i)(key=)[^&\s]+", r"\1[REDACTED]", safe)
    safe = re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "[REDACTED_KEY]", safe)
    return safe[:240] or "Gemini request failed"


def _gemini_result_failure_reason(result: dict[str, Any]) -> str:
    """Summarize provider-returned failure metadata for the student UI."""
    status = str(result.get("status") or "unavailable")
    error_type = result.get("execution_error_type")
    http_status = result.get("execution_http_status")
    message = result.get("execution_error_message")
    parts = [f"Gemini status: {status}"]
    if http_status:
        parts.append(f"HTTP {http_status}")
    if message:
        parts.append(_redact_api_key(str(message), ""))
    elif error_type:
        parts.append(str(error_type))
    return ": ".join(parts)[:320]
