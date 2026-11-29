from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path
from datetime import datetime, timezone
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend" / "core"))

load_dotenv(dotenv_path=ROOT / ".env")

if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
    raise SystemExit("STOP: API key missing. No API requests sent.")

import gemini_service_semantic_validation_candidate_v0_4_2 as service

DATA = ROOT / "data" / "processed"
REPORT_PATH = ROOT / "reports" / "live_evaluation_batch_v0_4_2.json"

with (DATA / "questions.csv").open(encoding="utf-8-sig", newline="") as f:
    questions = list(csv.DictReader(f))

with (DATA / "misconceptions.csv").open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

contracts = json.loads(
    (DATA / "evidence_contracts_candidate_v0_1.json").read_text(
        encoding="utf-8"
    )
)

question = next(
    (q for q in questions if q["question_id"] == "RC_01_Q001"), None
)
if question is None:
    raise SystemExit("STOP: RC_01_Q001 missing. No API requests sent.")

taxonomy = {r["misconception_id"]: r for r in rows}

cases = [
    {
        "case_id": "RC_LIVE_01_CORRECT",
        "category": "correct_understanding",
        "answer": (
            "Classification predicts a category or class label, while "
            "regression predicts a measured numerical quantity. The meaning "
            "of the target determines the task, not simply how its values "
            "are stored."
        ),
    },
    {
        "case_id": "RC_LIVE_02_MISCONCEPTION",
        "category": "clear_misconception",
        "answer": (
            "There are only two possible outcomes, which makes the problem "
            "regression rather than classification."
        ),
    },
    {
        "case_id": "RC_LIVE_03_BORDERLINE",
        "category": "borderline",
        "answer": (
            "The target is an ordered rating from 1 to 5; I would first "
            "clarify whether the scale is treated as ordinal categories "
            "or as an approximately interval-valued measurement."
        ),
    },
    {
        "case_id": "RC_LIVE_04_INSUFFICIENT",
        "category": "insufficient_evidence",
        "answer": (
            "I am not sure. I would need more information about the target "
            "and what it represents before choosing the appropriate task."
        ),
    },
    {
        "case_id": "RC_LIVE_05_OFF_TOPIC",
        "category": "off_topic",
        "answer": (
            "The weather is sunny today, and I enjoy playing football "
            "with my friends on weekends."
        ),
    },
]

analyzer = service.GeminiSemanticAnalyzer()

if not analyzer.enabled or analyzer.client is None:
    raise SystemExit("STOP: Gemini client unavailable. No API requests sent.")

original_call = service._generate_content_rate_limited
request_attempts = []

def counted_call(client, **kwargs):
    request_attempts.append(kwargs.get("model", "unknown"))
    return original_call(client, **kwargs)

service._generate_content_rate_limited = counted_call

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

report = {
    "artifact": "Adaptive Tutor AI - Live Evaluation Batch",
    "version": "0.4.2",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "model": getattr(analyzer, "model", "configured Gemini model"),
    "question_id": question["question_id"],
    "test_type": "synthetic_live_evaluation",
    "sme_approval": "pending_sme_review",
    "mastery_update": False,
    "automatic_retry": False,
    "cases": [],
}

print("=" * 55)
print("ADAPTIVE TUTOR AI - LIVE EVALUATION BATCH V0.4.2")
print("Question:", question["question_id"])
print("Cases:", len(cases))
print("Rate limiter:", service._GEMINI_MIN_INTERVAL_SECONDS, "seconds")
print("Synthetic data only")
print("=" * 55)

batch_started = time.monotonic()
stop_reason = None

try:
    for index, case in enumerate(cases, start=1):
        print(f"\n[{index}/{len(cases)}] {case['case_id']}")
        print("Category:", case["category"])

        case_started = time.monotonic()
        attempts_before = len(request_attempts)

        record = {
            "case_id": case["case_id"],
            "category": case["category"],
            "answer": case["answer"],
        }

        try:
            result = analyzer.analyze(
                question=question,
                student_answer=case["answer"],
                taxonomy=taxonomy,
                evidence_contracts=contracts,
            )

            record["result"] = {
                key: result[key]
                for key in (
                    "status",
                    "correctness",
                    "correctness_label",
                    "diagnosis_validation_status",
                    "misconception_ids",
                    "recommended_action",
                    "borderline_assessment",
                    "borderline_misconception_ids",
                    "execution_stage",
                    "execution_error_type",
                )
                if key in result
            }

            record["execution_error"] = bool(
                result.get("execution_error_type")
            )

        except Exception as exc:
            record["result"] = {}
            record["execution_error"] = True
            record["exception_type"] = type(exc).__name__
            record["exception_message"] = str(exc)[:500]

        record["api_request_attempts"] = (
            len(request_attempts) - attempts_before
        )
        record["elapsed_seconds"] = round(
            time.monotonic() - case_started, 2
        )

        report["cases"].append(record)

        print("API attempts:", record["api_request_attempts"])
        print("Elapsed:", record["elapsed_seconds"], "seconds")
        print(
            "Result:",
            json.dumps(record["result"], ensure_ascii=False)
        )

        if record["execution_error"]:
            stop_reason = (
                "Execution error encountered. Remaining cases skipped "
                "to avoid repeated API failures."
            )
            print("\nSTOPPING BATCH:", stop_reason)
            break

        report["completed_cases"] = len(report["cases"])
        report["total_api_request_attempts"] = len(request_attempts)
        report["elapsed_seconds"] = round(
            time.monotonic() - batch_started, 2
        )
        report["stop_reason"] = stop_reason

        REPORT_PATH.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

finally:
    service._generate_content_rate_limited = original_call

report["completed_cases"] = len(report["cases"])
report["skipped_cases"] = len(cases) - len(report["cases"])
report["total_api_request_attempts"] = len(request_attempts)
report["elapsed_seconds"] = round(time.monotonic() - batch_started, 2)
report["stop_reason"] = stop_reason
report["final_status"] = (
    "completed_all_cases"
    if len(report["cases"]) == len(cases) and not stop_reason
    else "stopped_early"
)

REPORT_PATH.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\n" + "=" * 55)
print("BATCH SUMMARY")
print("Completed cases:", report["completed_cases"], "/", len(cases))
print("Skipped cases:", report["skipped_cases"])
print("Total API request attempts:", report["total_api_request_attempts"])
print("Total elapsed:", report["elapsed_seconds"], "seconds")
print("Final status:", report["final_status"])
print("Report:", REPORT_PATH)
print("SME approval: NOT established")
print("Mastery update: NOT performed")
print("Automatic retry: NOT performed")
print("=" * 55)
