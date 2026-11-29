#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Prepare privacy-conscious learner session queues from Adaptive Feedback v0.3.1.

This script does NOT assess follow-up answers or claim mastery. It creates a
student-facing queue and a separate reviewer-only rubric queue so the next
follow-up assessment can be collected without exposing expected answer points.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = {
    "question_id", "concept_id", "question_text", "student_answer",
    "correctness_label", "pipeline_status", "misconception_id",
    "feedback_mode", "feedback_title", "feedback_message", "feedback_hint",
    "feedback_explanation", "remediation_question", "expected_answer_points",
    "selected_intervention_id", "selected_intervention_type",
    "selected_intervention_difficulty", "intervention_validation_status",
}
STUDENT_VISIBLE_COLUMNS = [
    "session_id", "response_id", "question_id", "concept_id",
    "question_text", "feedback_title", "feedback_message", "feedback_hint",
    "feedback_explanation", "remediation_question", "session_state",
]
REVIEWER_COLUMNS = [
    "session_id", "response_id", "question_id", "concept_id",
    "pipeline_status", "correctness_label", "misconception_id",
    "selected_intervention_id", "selected_intervention_type",
    "selected_intervention_difficulty", "intervention_validation_status",
    "expected_answer_points", "expected_learning_outcome",
    "followup_answer", "reviewer_decision", "reviewer_notes",
]
STATUS_TO_SESSION = {
    "diagnosed": "awaiting_remediation_response",
    "abstained_by_diagnosis_gate": "awaiting_clarification_response",
    "abstained_by_misconception_confidence": "awaiting_clarification_response",
    "abstained_concept_mismatch": "awaiting_concept_clarification",
    "abstained_insufficient_evidence": "awaiting_elaboration_response",
    "no_misconception_for_correct_answer": "awaiting_transfer_response",
    "off_topic": "awaiting_rephrase_response",
    "safe_fallback": "awaiting_clarification_response",
}
ABSTAIN_STATUSES = {
    "abstained_by_diagnosis_gate", "abstained_by_misconception_confidence",
    "abstained_concept_mismatch", "abstained_insufficient_evidence", "off_topic",
    "safe_fallback",
}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def text(row: pd.Series, key: str, fallback: str = "") -> str:
    value = str(row.get(key, "") or "").strip()
    return value if value else fallback


def make_response_id(row: pd.Series, index: int) -> str:
    value = text(row, "response_id")
    if value:
        return value
    raw = "|".join([
        text(row, "question_id"), text(row, "concept_id"),
        text(row, "student_answer"), str(index),
    ])
    return "GEN_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16].upper()


def safe_session_id(response_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", response_id).strip("_")
    return "ATS_" + (cleaned or hashlib.sha256(response_id.encode()).hexdigest()[:12])


def validate_input(frame: pd.DataFrame) -> None:
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Feedback CSV is missing required columns: {missing}")
    if frame.empty:
        raise ValueError("Feedback CSV contains no rows")
    for col in ("question_id", "concept_id", "question_text", "student_answer", "pipeline_status"):
        if frame[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"Feedback CSV contains empty required values in {col}")
    unknown = sorted(set(frame["pipeline_status"].astype(str)) - set(STATUS_TO_SESSION))
    if unknown:
        raise ValueError(f"Unsupported pipeline_status values: {unknown}")
    diagnosed = frame["pipeline_status"].astype(str).eq("diagnosed")
    if frame.loc[diagnosed, "misconception_id"].astype(str).str.strip().eq("").any():
        raise ValueError("A diagnosed row is missing misconception_id")
    if frame.loc[diagnosed, "selected_intervention_id"].astype(str).str.strip().eq("").any():
        raise ValueError("A diagnosed row is missing selected_intervention_id")
    abstained = frame["pipeline_status"].astype(str).isin(ABSTAIN_STATUSES)
    if frame.loc[abstained, "misconception_id"].astype(str).str.strip().ne("").any():
        raise ValueError("An abstained row contains a specific misconception_id")
    for col in ("feedback_title", "feedback_message", "feedback_hint", "feedback_explanation", "remediation_question"):
        if frame[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"Feedback CSV contains empty student-facing field: {col}")


def build_outputs(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    student_rows: list[dict[str, Any]] = []
    reviewer_rows: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    for idx, row in frame.reset_index(drop=True).iterrows():
        response_id = make_response_id(row, idx)
        session_id = safe_session_id(response_id)
        if session_id in used_ids:
            session_id = f"{session_id}_{idx + 1:04d}"
        used_ids.add(session_id)
        pipeline_status = text(row, "pipeline_status")
        session_state = STATUS_TO_SESSION[pipeline_status]
        followup_status = "pending_student_response"
        evaluator_status = "not_assessed"
        next_action = {
            "diagnosed": "collect_remediation_answer_then_assess_with_a_validated_followup_rubric",
            "no_misconception_for_correct_answer": "collect_transfer_answer_then_assess_transfer",
            "off_topic": "collect_rephrased_answer_then_reassess",
            "abstained_insufficient_evidence": "collect_elaboration_then_reassess",
        }.get(pipeline_status, "collect_clarification_then_reassess_without_forcing_a_diagnosis")

        student_rows.append({
            "session_id": session_id,
            "response_id": response_id,
            "question_id": text(row, "question_id"),
            "concept_id": text(row, "concept_id"),
            "question_text": text(row, "question_text"),
            "feedback_title": text(row, "feedback_title"),
            "feedback_message": text(row, "feedback_message"),
            "feedback_hint": text(row, "feedback_hint"),
            "feedback_explanation": text(row, "feedback_explanation"),
            "remediation_question": text(row, "remediation_question"),
            "session_state": session_state,
        })
        reviewer_rows.append({
            "session_id": session_id,
            "response_id": response_id,
            "question_id": text(row, "question_id"),
            "concept_id": text(row, "concept_id"),
            "pipeline_status": pipeline_status,
            "correctness_label": text(row, "correctness_label"),
            "misconception_id": text(row, "misconception_id"),
            "selected_intervention_id": text(row, "selected_intervention_id"),
            "selected_intervention_type": text(row, "selected_intervention_type"),
            "selected_intervention_difficulty": text(row, "selected_intervention_difficulty"),
            "intervention_validation_status": text(row, "intervention_validation_status", "not_provided"),
            "expected_answer_points": text(row, "expected_answer_points"),
            "expected_learning_outcome": text(row, "expected_learning_outcome"),
            "followup_answer": "",
            "reviewer_decision": "pending",
            "reviewer_notes": "",
        })

        records.append({
            "session_id": session_id,
            "response_id": response_id,
            "question_id": text(row, "question_id"),
            "concept_id": text(row, "concept_id"),
            "pipeline_status": pipeline_status,
            "correctness_label": text(row, "correctness_label"),
            "misconception_id_internal": text(row, "misconception_id"),
            "selected_intervention_id": text(row, "selected_intervention_id"),
            "selected_intervention_type": text(row, "selected_intervention_type"),
            "session_state": session_state,
            "turn_index": 1,
            "remediation_attempt_count": 0,
            "max_remediation_attempts": 2,
            "followup_question": text(row, "remediation_question"),
            "followup_response": None,
            "followup_evaluation_status": followup_status,
            "mastery_status": evaluator_status,
            "next_action": next_action,
            "intervention_validation_status": text(row, "intervention_validation_status", "not_provided"),
            "created_at_local": datetime.now().astimezone().isoformat(),
        })

    student_df = pd.DataFrame(student_rows, columns=STUDENT_VISIBLE_COLUMNS)
    reviewer_df = pd.DataFrame(reviewer_rows, columns=REVIEWER_COLUMNS)
    statuses = Counter(r["session_state"] for r in records)
    counts = {
        "rows": len(frame),
        "unique_session_ids": len(used_ids),
        "student_queue_rows": len(student_df),
        "reviewer_queue_rows": len(reviewer_df),
        "session_state_counts": dict(statuses),
        "diagnosed_sessions": sum(r["pipeline_status"] == "diagnosed" for r in records),
        "sessions_waiting_for_student_response": len(records),
        "mastery_claims_made": 0,
        "followup_answers_scored_automatically": 0,
        "answer_key_exposed_in_student_queue": False,
    }
    return student_df, reviewer_df, records, counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare learner session queues from Adaptive Feedback v0.3.1 predictions.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--feedback-csv", type=Path, required=True, help="adaptive_feedback_predictions.csv from v0.3.1")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--record-user-approval-assumption", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    source = args.feedback_csv if args.feedback_csv.is_absolute() else root / args.feedback_csv
    if not source.is_file():
        raise FileNotFoundError(f"Feedback predictions CSV not found: {source}")
    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    validate_input(frame)
    student_df, reviewer_df, records, counts = build_outputs(frame)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or (Path("artifacts") / f"adaptive_learning_sessions_v0_3_2_{stamp}")
    out_dir = out_dir if out_dir.is_absolute() else root / out_dir
    out_dir.mkdir(parents=True, exist_ok=False)

    student_path = out_dir / "student_session_queue.csv"
    reviewer_path = out_dir / "reviewer_followup_assessment_queue.csv"
    records_path = out_dir / "session_records.jsonl"
    followup_template_path = out_dir / "followup_responses_template.csv"
    guide_path = out_dir / "SESSION_MANAGER_GUIDE_AR.md"
    report_path = out_dir / "session_manager_report.json"

    student_df.to_csv(student_path, index=False, encoding="utf-8-sig")
    reviewer_df.to_csv(reviewer_path, index=False, encoding="utf-8-sig")
    with records_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    pd.DataFrame({
        "session_id": student_df["session_id"],
        "response_id": student_df["response_id"],
        "followup_answer": [""] * len(student_df),
        "submitted_at": [""] * len(student_df),
    }).to_csv(followup_template_path, index=False, encoding="utf-8-sig")

    guide = (
        "# دليل جلسات Adaptive Tutor AI v0.3.2\n\n"
        "1. `student_session_queue.csv` هو المحتوى المسموح بعرضه للطالب. لا تعرض ملف المراجع للطالب.\n"
        "2. `reviewer_followup_assessment_queue.csv` يحتوي الإجابة المرجعية ومعرف التشخيص؛ احتفظ به للمراجع فقط.\n"
        "3. اجمع إجابة المتابعة في `followup_responses_template.csv` باستخدام `session_id` المطابق.\n"
        "4. لا تستخدم Correctness Baseline الحالي للحكم تلقائيًا على إجابة سؤال المتابعة؛ أسئلة التدخلات لم يُثبت بعد أن الموديل مدرّب/مُقيّم عليها.\n"
        "5. اترك `mastery_status=not_assessed` حتى تُقيّم إجابة المتابعة باستخدام Rubric مستقل ومراجَع.\n"
        "6. قيم `reviewer_decision` المقترحة للمراجع: `correct`, `partially_correct`, `incorrect`, `insufficient_evidence`, `needs_human_review`.\n\n"
        "هذه الحزمة تنظّم جلسة المتابعة ولا تقيس مكسب التعلم أو تثبت إتقان الطالب. محتوى التدخلات الحالي يحمل حالة `ai_revised_pending_instructor_review`.\n"
    )
    guide_path.write_text(guide, encoding="utf-8")

    report = {
        "status": "PASS",
        "task": "prepare_adaptive_learning_session_queue_v0_3_2",
        "created_at_local": datetime.now().astimezone().isoformat(),
        "source_feedback_csv": str(source),
        "output_dir": str(out_dir),
        "summary": counts,
        "outputs": {
            "student_session_queue": str(student_path),
            "reviewer_followup_assessment_queue": str(reviewer_path),
            "session_records": str(records_path),
            "followup_responses_template": str(followup_template_path),
            "guide": str(guide_path),
        },
        "controls": {
            "answer_key_separated_from_student_queue": True,
            "followup_answers_auto_scored": False,
            "mastery_automatically_awarded": False,
            "models_changed": False,
            "source_data_changed": False,
            "thresholds_changed": False,
            "intervention_validation_status_preserved": True,
            "intervention_status": "ai_revised_pending_instructor_review",
            "user_approval_assumption_recorded": bool(args.record_user_approval_assumption),
        },
        "limitations": [
            "This prepares session records and follow-up collection; it does not evaluate follow-up answers.",
            "The existing correctness model has not been validated on the revised remediation questions.",
            "No mastery or learning gain is claimed without a separately validated follow-up assessment rubric.",
        ],
    }
    write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
