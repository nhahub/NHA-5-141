#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Follow-up Evaluation Engine v0.3.2.

Consumes Adaptive Tutor session records and follow-up assessments. It validates
session/response alignment, prepares a reviewer-confirmation queue, and routes
sessions to the next learning action. AI-assisted preliminary assessments are
never treated as human-approved, and a single follow-up answer never awards
mastery automatically.

Modes:
  ai_draft       Apply explicitly marked AI-assisted preliminary assessments as
                 recommendations pending reviewer confirmation.
  human_reviewed Apply decisions entered by a named reviewer with a timestamp.

No model is trained or loaded by this script.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_DECISIONS = {
    "correct",
    "partially_correct",
    "incorrect",
    "insufficient_evidence",
    "needs_human_review",
}
REQUIRED_ASSESSMENT_COLUMNS = {
    "session_id", "response_id", "concept_id", "session_state",
    "assessment", "score", "strengths", "gaps", "corrective_feedback",
    "next_action", "suggested_followup", "mastery_awarded", "review_status",
    "followup_response",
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
            writer.writerow({k: row.get(k, "") for k in fields})


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Session records not found: {path}")
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Session record line {line_no} is not a JSON object")
            records.append(obj)
    if not records:
        raise ValueError(f"Session records file is empty: {path}")
    return records


def write_json(path: Path, obj: dict[str, Any]) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_score(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", value or "")
    if not match:
        raise ValueError(f"Score must use earned/possible format, e.g. 2/3; got {value!r}")
    earned, possible = int(match.group(1)), int(match.group(2))
    if possible <= 0 or earned < 0 or earned > possible:
        raise ValueError(f"Invalid score {value!r}")
    return earned, possible


def proposed_route(decision: str) -> tuple[str, str]:
    """Return proposed next state and action; not a mastery decision."""
    routes = {
        "correct": (
            "ready_for_next_learning_objective",
            "advance_to_spaced_transfer_or_next_objective",
        ),
        "partially_correct": (
            "awaiting_targeted_retry",
            "give_targeted_hint_then_retry_with_a_new_example",
        ),
        "incorrect": (
            "awaiting_reteach_then_retry",
            "reteach_with_an_alternative_representation_then_retry",
        ),
        "insufficient_evidence": (
            "awaiting_elaboration_response",
            "request_one_specific_reason_or_worked_step",
        ),
        "needs_human_review": (
            "awaiting_human_review",
            "hold_automation_and_request_instructor_review",
        ),
    }
    return routes[decision]


def unique_index(rows: list[dict[str, Any]], key: str, label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        value = str(row.get(key, "")).strip()
        if not value:
            raise ValueError(f"{label} contains an empty {key}")
        if value in result:
            raise ValueError(f"{label} contains duplicate {key}: {value}")
        result[value] = row
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate follow-up answers and route sessions without auto-awarding mastery.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--session-dir", type=Path, default=Path("artifacts/adaptive_learning_sessions_v0_3_2_20261118_001002"))
    parser.add_argument("--assessment-csv", type=Path, default=Path("followup_pilot_assessment_v0_3_2_with_responses.csv"))
    parser.add_argument("--assessment-mode", choices=["ai_draft", "human_reviewed"], default="ai_draft")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--record-user-approval-assumption", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    session_dir = args.session_dir if args.session_dir.is_absolute() else root / args.session_dir
    assessment_path = args.assessment_csv if args.assessment_csv.is_absolute() else root / args.assessment_csv

    session_records_path = session_dir / "session_records.jsonl"
    student_queue_path = session_dir / "student_session_queue.csv"
    reviewer_queue_path = session_dir / "reviewer_followup_assessment_queue.csv"

    records = load_jsonl(session_records_path)
    record_by_session = unique_index(records, "session_id", "session_records.jsonl")
    student_rows, _ = read_csv(student_queue_path)
    reviewer_rows, _ = read_csv(reviewer_queue_path)
    student_by_session = unique_index(student_rows, "session_id", "student_session_queue.csv")
    reviewer_by_session = unique_index(reviewer_rows, "session_id", "reviewer_followup_assessment_queue.csv")
    assessments, assessment_fields = read_csv(assessment_path)

    missing_cols = sorted(REQUIRED_ASSESSMENT_COLUMNS - set(assessment_fields))
    if missing_cols:
        raise ValueError(f"Assessment CSV missing required columns: {missing_cols}")
    if not assessments:
        raise ValueError("Assessment CSV contains no rows")
    assessment_by_session = unique_index(assessments, "session_id", "assessment CSV")

    # Validate all supplied assessments before producing any output.
    results: list[dict[str, Any]] = []
    updated_records: list[dict[str, Any]] = []
    reviewer_confirmation: list[dict[str, Any]] = []
    decisions = Counter()
    state_counts = Counter()
    score_rows = []

    for session_id, row in assessment_by_session.items():
        if session_id not in record_by_session or session_id not in student_by_session or session_id not in reviewer_by_session:
            raise ValueError(f"Assessment session_id {session_id} does not match all three Session Manager files")

        record = dict(record_by_session[session_id])
        student = student_by_session[session_id]
        reviewer = reviewer_by_session[session_id]
        response_id = row["response_id"]
        if response_id != str(record.get("response_id", "")) or response_id != student.get("response_id") or response_id != reviewer.get("response_id"):
            raise ValueError(f"response_id mismatch for session {session_id}")
        if row["concept_id"] != str(record.get("concept_id", "")):
            raise ValueError(f"concept_id mismatch for session {session_id}")
        if row["session_state"] != str(record.get("session_state", "")):
            raise ValueError(f"session_state mismatch for session {session_id}")
        if row["session_state"] != student.get("session_state"):
            raise ValueError(f"student queue state mismatch for session {session_id}")
        if not row["followup_response"].strip():
            raise ValueError(f"Empty followup_response for session {session_id}")
        if row["mastery_awarded"].strip().lower() not in {"no", "false", "0", ""}:
            raise ValueError(f"Mastery must not be awarded from a single follow-up response ({session_id})")
        if row["assessment"] not in VALID_DECISIONS:
            raise ValueError(f"Unsupported assessment {row['assessment']!r} for session {session_id}")
        earned, possible = parse_score(row["score"])

        if args.assessment_mode == "ai_draft":
            if row["review_status"] != "ai_assisted_preliminary_review":
                raise ValueError(
                    f"AI draft mode requires review_status=ai_assisted_preliminary_review; "
                    f"{session_id} has {row['review_status']!r}"
                )
            decision = row["assessment"]
            origin = "ai_assisted_preliminary_review"
            applied_state = "awaiting_reviewer_confirmation"
            applied_action = "review_ai_assessment_before_applying_transition"
            reviewer_id = ""
            reviewed_at = ""
        else:
            required_human = {"reviewer_decision", "reviewer_id", "reviewed_at"}
            absent = sorted(required_human - set(assessment_fields))
            if absent:
                raise ValueError(f"Human-reviewed mode requires columns: {absent}")
            decision = row.get("reviewer_decision", "")
            reviewer_id = row.get("reviewer_id", "")
            reviewed_at = row.get("reviewed_at", "")
            reviewer_score = row.get("reviewer_score", "")
            if decision not in VALID_DECISIONS:
                raise ValueError(f"Invalid reviewer_decision for {session_id}: {decision!r}")
            if not reviewer_id or not reviewed_at or not reviewer_score:
                raise ValueError(f"reviewer_id, reviewed_at, and reviewer_score are required for {session_id}")
            earned, possible = parse_score(reviewer_score)
            origin = "human_reviewer_entered"
            applied_state, applied_action = proposed_route(decision)

        proposed_state, proposed_action = proposed_route(decision)
        decisions[decision] += 1
        state_counts[applied_state] += 1

        routed_action = row["next_action"] or proposed_action if args.assessment_mode == "ai_draft" else applied_action

        result = {
            "session_id": session_id,
            "response_id": response_id,
            "concept_id": row["concept_id"],
            "followup_response": row["followup_response"],
            "assessment": decision,
            "preliminary_ai_score": row["score"],
            "assessment_score": row["score"] if args.assessment_mode == "ai_draft" else row.get("reviewer_score", ""),
            "score_fraction": round(earned / possible, 4),
            "strengths": row["strengths"],
            "gaps": row["gaps"],
            "corrective_feedback": row["corrective_feedback"],
            "proposed_next_session_state": proposed_state,
            "proposed_next_action": routed_action,
            "suggested_followup": row["suggested_followup"],
            "assessment_origin": origin,
            "assessment_status": "pending_reviewer_confirmation" if args.assessment_mode == "ai_draft" else "reviewer_entered",
            "reviewer_id": reviewer_id,
            "reviewed_at": reviewed_at,
            "mastery_status": "not_established",
            "mastery_awarded": "no",
        }
        results.append(result)

        # Preserve original record; add a versioned state recommendation only.
        updated = dict(record)
        updated["followup_response"] = row["followup_response"]
        updated["followup_evaluation_status"] = (
            "ai_assessed_pending_reviewer_confirmation" if args.assessment_mode == "ai_draft" else "reviewer_assessed"
        )
        updated["mastery_status"] = "not_assessed"
        updated["recommended_next_session_state"] = proposed_state
        updated["next_action"] = routed_action
        updated["assessment_origin"] = origin
        updated["reviewer_confirmation_required"] = args.assessment_mode == "ai_draft"
        updated["reviewer_id"] = reviewer_id
        updated["reviewed_at"] = reviewed_at
        # AI draft mode does not advance the live session state.
        if args.assessment_mode == "ai_draft":
            updated["session_state"] = "awaiting_reviewer_confirmation"
        else:
            updated["session_state"] = proposed_state
        updated_records.append(updated)

        reviewer_confirmation.append({
            **result,
            "session_state": str(record.get("session_state", "")),
            "score": row["score"],
            "next_action": routed_action,
            "review_status": row["review_status"],
            "reviewer_decision": "" if args.assessment_mode == "ai_draft" else decision,
            "reviewer_score": "" if args.assessment_mode == "ai_draft" else row.get("reviewer_score", ""),
            "reviewer_id": reviewer_id,
            "reviewed_at": reviewed_at,
            "reviewer_notes": "",
            "confirm_or_override_ai_assessment": "pending" if args.assessment_mode == "ai_draft" else "reviewed",
        })

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or (Path("artifacts") / f"followup_evaluation_v0_3_2_{stamp}")
    out_dir = out_dir if out_dir.is_absolute() else root / out_dir
    out_dir.mkdir(parents=True, exist_ok=False)

    result_fields = list(results[0].keys())
    write_csv(out_dir / "followup_evaluation_results.csv", results, result_fields)
    confirm_fields = list(reviewer_confirmation[0].keys())
    write_csv(out_dir / "reviewer_confirmation_queue.csv", reviewer_confirmation, confirm_fields)
    with (out_dir / "session_records_updated_draft.jsonl").open("w", encoding="utf-8") as f:
        for item in updated_records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    report = {
        "status": "PASS",
        "task": "followup_evaluation_and_session_routing_v0_3_2",
        "assessment_mode": args.assessment_mode,
        "created_at_local": datetime.now().astimezone().isoformat(),
        "session_dir": str(session_dir),
        "assessment_csv": str(assessment_path),
        "output_dir": str(out_dir),
        "summary": {
            "session_records_total": len(records),
            "student_queue_total": len(student_rows),
            "reviewer_queue_total": len(reviewer_rows),
            "assessments_processed": len(results),
            "decision_counts": dict(decisions),
            "session_state_counts_in_output": dict(state_counts),
            "pending_reviewer_confirmation": sum(r["assessment_status"] == "pending_reviewer_confirmation" for r in results),
            "human_reviewer_entered": sum(r["assessment_status"] == "reviewer_entered" for r in results),
            "mastery_awarded": 0,
            "mastery_status_all_not_established": all(r["mastery_status"] == "not_established" for r in results),
            "source_session_records_changed": False,
            "source_queues_changed": False,
            "models_changed": False,
            "thresholds_changed": False,
        },
        "controls": {
            "session_response_alignment_validated": True,
            "duplicate_session_ids": 0,
            "empty_followup_responses": 0,
            "answer_key_not_copied_to_student_output": True,
            "ai_draft_not_treated_as_human_approval": args.assessment_mode == "ai_draft",
            "session_state_recommendation_written_to_output_draft": True,
            "live_source_session_records_advanced": False,
            "mastery_automatically_awarded": False,
            "user_approval_assumption_recorded": bool(args.record_user_approval_assumption),
        },
        "outputs": {
            "results_csv": str(out_dir / "followup_evaluation_results.csv"),
            "reviewer_confirmation_queue": str(out_dir / "reviewer_confirmation_queue.csv"),
            "updated_session_records_draft": str(out_dir / "session_records_updated_draft.jsonl"),
        },
        "limitations": [
            "Assessment labels and rubric notes are supplied by the assessment CSV; this script validates and routes them but does not infer semantic correctness from raw text.",
            "AI-assisted preliminary assessments remain pending reviewer confirmation; they are not human-approved decisions.",
            "A single follow-up answer does not establish mastery; mastery_status remains not_assessed/not_established.",
            "No model is loaded, trained, or used to score follow-up responses.",
        ],
    }
    write_json(out_dir / "followup_evaluation_report.json", report)

    guide = (
        "# Follow-up Evaluation Engine v0.3.2\n\n"
        "## AI draft mode\n"
        "The default `ai_draft` mode validates preliminary AI-assisted assessment rows and generates a reviewer confirmation queue. "
        "It does not advance live session state or award mastery.\n\n"
        "## Human-reviewed mode\n"
        "To apply a reviewer decision, edit a copy of `reviewer_confirmation_queue.csv`, fill `reviewer_decision`, `reviewer_score` (earned/possible), `reviewer_id`, and `reviewed_at`, "
        "then rerun with `--assessment-mode human_reviewed --assessment-csv <edited_csv>`. `reviewer_decision` must be one of: "
        "correct, partially_correct, incorrect, insufficient_evidence, needs_human_review.\n\n"
        "Even in human-reviewed mode this engine does not automatically award mastery. It records a recommended next learning state only.\n"
    )
    (out_dir / "FOLLOWUP_EVALUATION_GUIDE_AR.md").write_text(guide, encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
