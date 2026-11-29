from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend" / "core"))

load_dotenv(dotenv_path=ROOT / ".env")

if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
    raise SystemExit("STOP: API key missing. No API request sent.")

import gemini_service_semantic_validation_candidate_v0_4_2 as service

DATA = ROOT / "data" / "processed"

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
    raise SystemExit("STOP: Test question missing. No API request sent.")

taxonomy = {r["misconception_id"]: r for r in rows}

answer = (
    "The target is an ordered rating from 1 to 5; "
    "I would first clarify whether the scale is treated as ordinal "
    "categories or as an approximately interval-valued measurement."
)

analyzer = service.GeminiSemanticAnalyzer()

if not analyzer.enabled or analyzer.client is None:
    raise SystemExit("STOP: Gemini client unavailable. No API request sent.")

original_call = service._generate_content_rate_limited
request_attempts = []

def counted_call(client, **kwargs):
    request_attempts.append(kwargs.get("model", "unknown"))
    return original_call(client, **kwargs)

service._generate_content_rate_limited = counted_call

print("LIVE BORDERLINE TEST V0.4.2")
print("Model: gemini-3.1-flash-lite")
print("Question:", question["question_id"])
print("Test case: RC_01 ordinal rating borderline example")
print("Rate limiter interval:", service._GEMINI_MIN_INTERVAL_SECONDS)
print("Starting live test...")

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

print("\nRESULT")
print("Elapsed seconds:", round(time.monotonic() - started, 2))
print("API request attempts:", len(request_attempts))

for key in (
    "status",
    "diagnosis_validation_status",
    "misconception_ids",
    "borderline_assessment",
    "borderline_misconception_ids",
    "recommended_action",
    "execution_stage",
    "execution_error_type",
):
    if key in result:
        print(f"{key}:")
        print(json.dumps(result[key], ensure_ascii=False, indent=2)
              if isinstance(result[key], (dict, list))
              else result[key])

print("\nINTERPRETATION")
if result.get("execution_error_type"):
    print("EXECUTION ERROR: API/service issue; not a model decision.")
elif (
    result.get("diagnosis_validation_status") == "abstained_borderline"
    or (
        isinstance(result.get("borderline_assessment"), dict)
        and result["borderline_assessment"].get("status") == "abstained_borderline"
    )
):
    print("BORDERLINE ABSTENTION: PASSED")
elif result.get("diagnosis_validation_status") == "supported_pending_sme_review":
    print("A candidate was supported; inspect whether borderline review was applied.")
else:
    print("REVIEW REQUIRED: inspect the returned decision; do not infer a pass.")

print("SME approval: NOT established")
print("Mastery update: NOT performed")
print("Automatic retry: NOT performed")
