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
    raise SystemExit("STOP: API key missing. No API request sent.")

import gemini_service_semantic_validation_candidate_v0_4_2 as service

DATA = ROOT / "data" / "processed"
REPORT = ROOT / "reports" / "live_correct_revised_v0_4_2.json"

with (DATA / "questions.csv").open(encoding="utf-8-sig", newline="") as f:
    questions = list(csv.DictReader(f))

with (DATA / "misconceptions.csv").open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

contracts = json.loads(
    (DATA / "evidence_contracts_candidate_v0_1.json").read_text(encoding="utf-8")
)

question = next(
    (q for q in questions if q["question_id"] == "RC_01_Q001"), None
)
if question is None:
    raise SystemExit("STOP: Question missing. No API request sent.")

taxonomy = {r["misconception_id"]: r for r in rows}

answer = (
    "Classification predicts a category or class, while regression predicts "
    "a measured numerical quantity. Numeric values such as 0 and 1 may "
    "represent category labels and do not automatically make the target "
    "continuous. Logistic Regression is commonly used for classification. "
    "It estimates the probability of a class rather than predicting a "
    "continuous target measurement. A classification threshold converts "
    "this probability into a predicted class. Changing the threshold can "
    "change the predicted labels without changing the underlying "
    "probability scores. The threshold should be justified according to "
    "the task requirements and the relative costs of false positives "
    "and false negatives."
)

analyzer = service.GeminiSemanticAnalyzer()
if not analyzer.enabled or analyzer.client is None:
    raise SystemExit("STOP: Gemini client unavailable. No API request sent.")

original_call = service._generate_content_rate_limited
attempts = []

def counted_call(client, **kwargs):
    attempts.append(kwargs.get("model", "unknown"))
    return original_call(client, **kwargs)

service._generate_content_rate_limited = counted_call

print("LIVE CORRECT REVISED TEST V0.4.2")
print("Question: RC_01_Q001")
print("Case: RC_LIVE_01_CORRECT_REVISED")
print("Model:", getattr(analyzer, "model", "configured model"))
print("Starting one live evaluation...")

started = time.monotonic()

try:
    result = analyzer.analyze(
        question=question,
        student_answer=answer,
        taxonomy=taxonomy,
        evidence_contracts=contracts,
    )
finally:
    service._generate_content_rate_limited = original_call

elapsed = round(time.monotonic() - started, 2)

record = {
    "case_id": "RC_LIVE_01_CORRECT_REVISED",
    "category": "correct_understanding",
    "answer": answer,
    "result": result,
    "api_request_attempts": len(attempts),
    "elapsed_seconds": elapsed,
    "sme_approval": "pending_sme_review",
    "mastery_update": False,
}

REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text(
    json.dumps({
        "artifact": "Adaptive Tutor AI - Revised Correct Answer Test",
        "version": "0.4.2",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_type": "synthetic_live_evaluation",
        "case": record,
    }, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\nRESULT")
print("Elapsed seconds:", elapsed)
print("API request attempts:", len(attempts))

for key in (
    "status",
    "correctness",
    "key_points",
    "feedback",
    "diagnosis_validation_status",
    "misconception_ids",
    "recommended_action",
    "execution_stage",
    "execution_error_type",
):
    if key in result:
        print(f"{key}:")
        print(json.dumps(result[key], ensure_ascii=False, indent=2)
              if isinstance(result[key], (dict, list))
              else result[key])

print("\nREPORT:", REPORT)
print("SME approval: NOT established")
print("Mastery update: NOT performed")
print("Automatic retry: NOT performed")
