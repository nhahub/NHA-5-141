#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Adaptive Learning Progression Engine v0.3.3.

Consumes the output of Follow-up Evaluation Engine v0.3.2 and creates
versioned, non-destructive recommendations for the next learning step.

Important boundaries:
- It does NOT infer semantic correctness from answer text. It routes the
  assessment decision already present in followup_evaluation_results.csv.
- In ai_draft mode, all student-facing next steps are HELD pending reviewer
  confirmation. No live session state is advanced.
- In human_reviewed mode, only decisions explicitly entered by a reviewer in
  Follow-up Evaluation Engine v0.3.2 are treated as reviewed.
- It never awards mastery from one follow-up response.
- It does not load/train models or modify source datasets/model artifacts.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

VALID_DECISIONS = {
    "correct", "partially_correct", "incorrect",
    "insufficient_evidence", "needs_human_review",
}
REQUIRED_RESULT_COLUMNS = {
    "session_id", "response_id", "concept_id", "followup_response",
    "assessment", "assessment_origin", "assessment_status",
    "proposed_next_session_state", "proposed_next_action",
    "suggested_followup", "mastery_status", "mastery_awarded",
}

ROUTES = {
    "correct": {
        "state": "awaiting_spaced_transfer_validation",
        "action": "present_a_new_transfer_question_without_claiming_mastery",
        "purpose": "Check whether the learner can apply the concept in a new context.",
        "student_message": "إجابتك على سؤال المتابعة صحيحة. جرّب الآن تطبيق الفكرة في موقف مختلف للتأكد من قدرتك على نقل الفهم.",
        "next_step_type": "spaced_transfer_question",
    },
    "partially_correct": {
        "state": "awaiting_targeted_retry",
        "action": "give_one_targeted_hint_then_present_a_new_example",
        "purpose": "Address the missing part while preserving the learner's correct reasoning.",
        "student_message": "في إجابتك جزء صحيح. سنركز على النقطة الناقصة ثم نجرب مثالًا جديدًا.",
        "next_step_type": "targeted_retry",
    },
    "incorrect": {
        "state": "awaiting_reteach_then_retry",
        "action": "reteach_using_an_alternative_micro_explanation_then_a_stepwise_example",
        "purpose": "Rebuild the concept using a different representation before another attempt.",
        "student_message": "لسه فيه نقطة أساسية محتاجة توضيح. هنشرحها بطريقة مختلفة، وبعدها نجرب سؤالًا متدرجًا.",
        "next_step_type": "reteach_and_retry",
    },
    "insufficient_evidence": {
        "state": "awaiting_elaboration_response",
        "action": "ask_for_one_specific_reason_or_missing_worked_step",
        "purpose": "Collect enough evidence before judging understanding.",
        "student_message": "محتاجين خطوة أو سبب إضافي عشان نقدر نفهم طريقة تفكيرك بدقة.",
        "next_step_type": "elaboration_prompt",
    },
    "needs_human_review": {
        "state": "awaiting_instructor_review",
        "action": "pause_automated_progression_and_request_instructor_review",
        "purpose": "Avoid making an unsupported instructional decision.",
        "student_message": "هنراجع الإجابة مع المدرّس قبل تحديد الخطوة التعليمية التالية.",
        "next_step_type": "human_review_hold",
    },
}


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        rows = [{k: (v or "").strip() for k, v in row.items()} for row in reader]
        return rows, list(reader.fieldnames)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON report not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSONL not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_no}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"JSONL line {line_no} must be an object")
            rows.append(item)
    if not rows:
        raise ValueError(f"JSONL is empty: {path}")
    return rows


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def unique_index(rows: list[dict[str, Any]], key: str, label: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        value = str(row.get(key, "")).strip()
        if not value:
            raise ValueError(f"{label}: empty {key}")
        if value in out:
            raise ValueError(f"{label}: duplicate {key}={value}")
        out[value] = row
    return out


def parse_score(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", value or "")
    if not match:
        raise ValueError(f"Invalid earned/possible score: {value!r}")
    earned, possible = int(match.group(1)), int(match.group(2))
    if possible <= 0 or earned < 0 or earned > possible:
        raise ValueError(f"Out-of-range score: {value!r}")
    return earned, possible


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create next-step recommendations from follow-up assessments without modifying live sessions."
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--session-dir", type=Path,
        default=Path("artifacts/adaptive_learning_sessions_v0_3_2_20261118_001002"),
    )
    parser.add_argument(
        "--evaluation-dir", type=Path,
        default=Path("artifacts/followup_evaluation_v0_3_2_20261118_004051"),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-remediation-attempts", type=int, default=2)
    parser.add_argument("--record-user-approval-assumption", action="store_true")
    args = parser.parse_args()

    if args.max_remediation_attempts < 1:
        raise ValueError("--max-remediation-attempts must be >= 1")
    root = args.root.resolve()
    session_dir = args.session_dir if args.session_dir.is_absolute() else root / args.session_dir
    evaluation_dir = args.evaluation_dir if args.evaluation_dir.is_absolute() else root / args.evaluation_dir

    eval_report_path = evaluation_dir / "followup_evaluation_report.json"
    result_csv_path = evaluation_dir / "followup_evaluation_results.csv"
    eval_draft_records_path = evaluation_dir / "session_records_updated_draft.jsonl"
    reviewer_queue_path = evaluation_dir / "reviewer_confirmation_queue.csv"
    source_records_path = session_dir / "session_records.jsonl"
    student_queue_path = session_dir / "student_session_queue.csv"

    eval_report = load_json(eval_report_path)
    if eval_report.get("task") != "followup_evaluation_and_session_routing_v0_3_2":
        raise ValueError("Evaluation report task does not match Follow-up Evaluation Engine v0.3.2")
    assessment_mode = str(eval_report.get("assessment_mode", ""))
    if assessment_mode not in {"ai_draft", "human_reviewed"}:
        raise ValueError(f"Unsupported assessment_mode in report: {assessment_mode!r}")

    results, result_fields = read_csv(result_csv_path)
    missing = sorted(REQUIRED_RESULT_COLUMNS - set(result_fields))
    if missing:
        raise ValueError(f"Follow-up results CSV is missing columns: {missing}")
    if not results:
        raise ValueError("No follow-up evaluation results found")
    result_by_session = unique_index(results, "session_id", "followup_evaluation_results.csv")

    source_records = load_jsonl(source_records_path)
    source_by_session = unique_index(source_records, "session_id", "source session_records.jsonl")
    student_rows, _ = read_csv(student_queue_path)
    student_by_session = unique_index(student_rows, "session_id", "student_session_queue.csv")
    eval_draft_records = load_jsonl(eval_draft_records_path)
    eval_draft_by_session = unique_index(eval_draft_records, "session_id", "session_records_updated_draft.jsonl")
    reviewer_rows, _ = read_csv(reviewer_queue_path)
    reviewer_by_session = unique_index(reviewer_rows, "session_id", "reviewer_confirmation_queue.csv")

    if args.max_remediation_attempts < 1:
        raise ValueError("Invalid retry limit")

    progression_rows: list[dict[str, Any]] = []
    student_next_rows: list[dict[str, Any]] = []
    reviewer_progression_rows: list[dict[str, Any]] = []
    progressed_records: list[dict[str, Any]] = []
    decision_counts = Counter()
    next_state_counts = Counter()
    hold_count = 0
    release_count = 0
    no_mastery_count = 0

    for session_id, result in result_by_session.items():
        for mapping, label in (
            (source_by_session, "source session records"),
            (student_by_session, "student session queue"),
            (eval_draft_by_session, "evaluation draft records"),
            (reviewer_by_session, "reviewer confirmation queue"),
        ):
            if session_id not in mapping:
                raise ValueError(f"Session {session_id} missing from {label}")

        source_record = source_by_session[session_id]
        student = student_by_session[session_id]
        eval_draft = eval_draft_by_session[session_id]
        reviewer = reviewer_by_session[session_id]
        response_id = str(result.get("response_id", "")).strip()
        concept_id = str(result.get("concept_id", "")).strip()
        if response_id != str(source_record.get("response_id", "")) or response_id != student.get("response_id"):
            raise ValueError(f"response_id mismatch for {session_id}")
        if concept_id != str(source_record.get("concept_id", "")) or concept_id != student.get("concept_id"):
            raise ValueError(f"concept_id mismatch for {session_id}")
        if response_id != str(eval_draft.get("response_id", "")):
            raise ValueError(f"Evaluation draft response_id mismatch for {session_id}")
        if response_id != reviewer.get("response_id"):
            raise ValueError(f"Reviewer queue response_id mismatch for {session_id}")

        decision = str(result.get("assessment", "")).strip()
        if decision not in VALID_DECISIONS:
            raise ValueError(f"Unsupported decision {decision!r} for {session_id}")
        if not str(result.get("followup_response", "")).strip():
            raise ValueError(f"Empty follow-up response for {session_id}")
        if str(result.get("mastery_awarded", "no")).lower() not in {"no", "false", "0", ""}:
            raise ValueError(f"Mastery must remain unawarded for {session_id}")
        if str(result.get("assessment_status", "")) == "pending_reviewer_confirmation":
            if assessment_mode != "ai_draft" or result.get("assessment_origin") != "ai_assisted_preliminary_review":
                raise ValueError(f"Inconsistent AI-draft review metadata for {session_id}")
            release_allowed = False
            review_status = "pending_reviewer_confirmation"
        elif str(result.get("assessment_status", "")) == "reviewer_entered":
            if assessment_mode != "human_reviewed" or result.get("assessment_origin") != "human_reviewer_entered":
                raise ValueError(f"Inconsistent human-review metadata for {session_id}")
            if not result.get("reviewer_id") or not result.get("reviewed_at"):
                raise ValueError(f"Human-reviewed decision lacks reviewer identity/timestamp for {session_id}")
            release_allowed = True
            review_status = "reviewer_confirmed"
        else:
            raise ValueError(f"Unknown assessment_status for {session_id}: {result.get('assessment_status')!r}")

        if str(source_record.get("session_state", "")) != str(student.get("session_state", "")):
            raise ValueError(f"Source/student session_state mismatch for {session_id}")
        if str(eval_draft.get("session_state", "")) != "awaiting_reviewer_confirmation" and assessment_mode == "ai_draft":
            raise ValueError(f"AI draft must not advance session state for {session_id}")

        route = dict(ROUTES[decision])
        current_attempts = int(source_record.get("remediation_attempt_count", 0) or 0)
        next_attempts = current_attempts + 1
        if decision == "incorrect" and next_attempts >= args.max_remediation_attempts:
            route = {
                "state": "awaiting_instructor_support",
                "action": "pause_repeated_automated_remediation_and_escalate_to_instructor",
                "purpose": "The retry limit is reached; an instructor should review the learner's difficulty.",
                "student_message": "المفهوم ما زال محتاج دعمًا إضافيًا. هنوقف تكرار نفس النوع من الأسئلة ونطلب مساعدة المدرّس.",
                "next_step_type": "instructor_support",
            }

        # The existing evaluator-supplied question is retained as a draft prompt;
        # this engine does not generate or semantically validate new content.
        suggested_followup = str(result.get("suggested_followup", "")).strip()
        if decision != "needs_human_review" and not suggested_followup:
            raise ValueError(f"Missing suggested_followup for actionable decision {decision} ({session_id})")

        proposed_state = route["state"]
        action = route["action"]
        release_status = "ready_for_release_reviewed" if release_allowed else "held_pending_reviewer_confirmation"
        next_attempt_count = next_attempts if decision in {"incorrect", "partially_correct"} else current_attempts
        decision_counts[decision] += 1
        next_state_counts[proposed_state] += 1
        hold_count += int(not release_allowed)
        release_count += int(release_allowed)
        no_mastery_count += 1

        row = {
            "session_id": session_id,
            "response_id": response_id,
            "concept_id": concept_id,
            "current_session_state": source_record.get("session_state", ""),
            "followup_assessment": decision,
            "assessment_origin": result.get("assessment_origin", ""),
            "assessment_status": result.get("assessment_status", ""),
            "review_status": review_status,
            "proposed_next_session_state": proposed_state,
            "proposed_next_action": action,
            "next_step_type": route["next_step_type"],
            "instructional_purpose": route["purpose"],
            "student_facing_transition_message": route["student_message"],
            "next_followup_question_draft": suggested_followup,
            "corrective_feedback_draft": result.get("corrective_feedback", ""),
            "strengths": result.get("strengths", ""),
            "gaps": result.get("gaps", ""),
            "assessment_score": result.get("assessment_score", ""),
            "score_fraction": result.get("score_fraction", ""),
            "current_remediation_attempt_count": current_attempts,
            "proposed_remediation_attempt_count": next_attempt_count,
            "max_remediation_attempts": args.max_remediation_attempts,
            "release_status": release_status,
            "reviewer_confirmation_required": not release_allowed,
            "reviewer_id": result.get("reviewer_id", ""),
            "reviewed_at": result.get("reviewed_at", ""),
            "mastery_status": "not_established",
            "mastery_awarded": "no",
        }
        progression_rows.append(row)

        # Student queue draft contains only student-facing text. In AI mode the
        # content remains held and must not be served to a learner yet.
        student_next_rows.append({
            "session_id": session_id,
            "response_id": response_id,
            "concept_id": concept_id,
            "release_status": release_status,
            "student_visible_now": "no" if not release_allowed else "yes_reviewer_confirmed",
            "transition_message": route["student_message"],
            "feedback_message": result.get("corrective_feedback", ""),
            "next_question": suggested_followup,
            "next_step_type": route["next_step_type"],
            "session_state_after_release": proposed_state,
            "mastery_status": "not_established",
        })

        reviewer_progression_rows.append({
            **row,
            "reviewer_decision": "" if not release_allowed else decision,
            "reviewer_id_confirmation": result.get("reviewer_id", ""),
            "reviewed_at_confirmation": result.get("reviewed_at", ""),
            "reviewer_notes": "",
            "confirm_or_override_progression": "pending" if not release_allowed else "reviewed_followup_assessment",
        })

        draft_record = dict(eval_draft)
        draft_record["progression_recommendation"] = {
            "next_session_state": proposed_state,
            "next_action": action,
            "next_step_type": route["next_step_type"],
            "release_status": release_status,
            "reviewer_confirmation_required": not release_allowed,
        }
        draft_record["mastery_status"] = "not_assessed"
        draft_record["mastery_awarded"] = "no"
        if not release_allowed:
            draft_record["session_state"] = "awaiting_reviewer_confirmation"
        else:
            draft_record["session_state"] = proposed_state
        if decision in {"incorrect", "partially_correct"}:
            draft_record["remediation_attempt_count"] = next_attempt_count
        progressed_records.append(draft_record)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or (Path("artifacts") / f"adaptive_learning_progression_v0_3_3_{stamp}")
    out_dir = out_dir if out_dir.is_absolute() else root / out_dir
    out_dir.mkdir(parents=True, exist_ok=False)

    progression_fields = list(progression_rows[0].keys())
    student_fields = list(student_next_rows[0].keys())
    reviewer_fields = list(reviewer_progression_rows[0].keys())
    write_csv(out_dir / "learning_progression_recommendations.csv", progression_rows, progression_fields)
    write_csv(out_dir / "student_next_step_queue_draft.csv", student_next_rows, student_fields)
    write_csv(out_dir / "reviewer_progression_confirmation_queue.csv", reviewer_progression_rows, reviewer_fields)
    with (out_dir / "progression_session_records_draft.jsonl").open("w", encoding="utf-8") as f:
        for item in progressed_records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    report = {
        "status": "PASS",
        "task": "adaptive_learning_progression_recommendation_v0_3_3",
        "assessment_mode_in_source": assessment_mode,
        "created_at_local": datetime.now().astimezone().isoformat(),
        "session_dir": str(session_dir),
        "evaluation_dir": str(evaluation_dir),
        "output_dir": str(out_dir),
        "summary": {
            "source_session_records": len(source_records),
            "evaluations_processed": len(progression_rows),
            "decision_counts": dict(decision_counts),
            "proposed_next_state_counts": dict(next_state_counts),
            "held_pending_reviewer_confirmation": hold_count,
            "ready_after_reviewer_confirmation": release_count,
            "mastery_awarded": 0,
            "mastery_all_not_established": all(r["mastery_status"] == "not_established" for r in progression_rows),
        },
        "controls": {
            "session_response_alignment_validated": True,
            "duplicate_session_ids": 0,
            "followup_assessment_semantics_inferred_from_raw_text": False,
            "existing_assessment_decisions_reused_without_rescoring": True,
            "student_answer_key_exposed": False,
            "ai_draft_recommendations_released_to_student": False if assessment_mode == "ai_draft" else None,
            "human_review_required_before_release": assessment_mode == "ai_draft",
            "live_source_session_records_changed": False,
            "source_queues_changed": False,
            "models_changed": False,
            "thresholds_changed": False,
            "source_data_changed": False,
            "mastery_automatically_awarded": False,
            "user_approval_assumption_recorded": bool(args.record_user_approval_assumption),
        },
        "limitations": [
            "This engine routes the assessment decision supplied by Follow-up Evaluation Engine v0.3.2; it does not semantically score raw student text.",
            "In ai_draft mode, proposed next steps are held pending reviewer confirmation and are not served to the student.",
            "A correct single follow-up answer triggers a transfer-check recommendation, not mastery.",
            "A retry limit can trigger instructor support; it does not label the learner as having failed the concept.",
            "The revised interventions remain ai_revised_pending_instructor_review; content approval is separate from routing success.",
        ],
        "outputs": {
            "learning_progression_recommendations": str(out_dir / "learning_progression_recommendations.csv"),
            "student_next_step_queue_draft": str(out_dir / "student_next_step_queue_draft.csv"),
            "reviewer_progression_confirmation_queue": str(out_dir / "reviewer_progression_confirmation_queue.csv"),
            "progression_session_records_draft": str(out_dir / "progression_session_records_draft.jsonl"),
        },
    }
    write_json(out_dir / "adaptive_learning_progression_report.json", report)
    guide = (
        "# Adaptive Learning Progression Engine v0.3.3\n\n"
        "## What it does\n"
        "Routes an existing follow-up assessment decision to a proposed next learning state. It does not score raw text or load a model.\n\n"
        "## AI draft mode\n"
        "All next-step proposals are held pending reviewer confirmation. Do not serve `student_next_step_queue_draft.csv` to a learner until reviewed.\n\n"
        "## Human-reviewed mode\n"
        "If the source evaluation was run with `--assessment-mode human_reviewed`, routes are marked ready after the recorded reviewer decision.\n\n"
        "## Safety rules\n"
        "No automatic mastery. One correct follow-up leads to a transfer check only. Original session records and model/data artifacts are never overwritten.\n"
    )
    (out_dir / "ADAPTIVE_LEARNING_PROGRESSION_GUIDE_AR.md").write_text(guide, encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
