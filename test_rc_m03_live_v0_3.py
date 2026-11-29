"""Live Gemini v0.3 pilot for RC_M03.

Run from the project root:
    .\.venv\Scripts\python.exe .\test_rc_m03_live_v0_3.py

Uses the real Gemini API through the project's existing .env configuration.
"""

import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
sys.path.insert(0, str(ROOT / "backend" / "core"))

from gemini_service_semantic_validation_candidate_v0_3 import (  # noqa: E402
    GeminiSemanticAnalyzer,
)

QUESTION_ID = "RC_01_Q001"
MISCONCEPTION_ID = "RC_M03_FIXED_THRESHOLD_ALWAYS_OPTIMAL"


def load_sources():
    with (DATA / "questions.csv").open(encoding="utf-8-sig", newline="") as f:
        questions = list(csv.DictReader(f))
    with (DATA / "misconceptions.csv").open(encoding="utf-8-sig", newline="") as f:
        taxonomy_rows = list(csv.DictReader(f))

    taxonomy = {
        row["misconception_id"]: row
        for row in taxonomy_rows
        if row.get("misconception_id")
    }

    contracts = json.loads(
        (DATA / "evidence_contracts_candidate_v0_1.json").read_text(encoding="utf-8")
    )
    test_data = json.loads(
        (DATA / "evidence_contract_test_cases_candidate_v0_1.json").read_text(encoding="utf-8")
    )
    cases = test_data.get("cases", []) if isinstance(test_data, dict) else test_data

    question = next(
        (q for q in questions if q.get("question_id") == QUESTION_ID),
        None,
    )
    if question is None:
        raise RuntimeError(f"Question not found: {QUESTION_ID}")

    return question, taxonomy, contracts, cases


def normalize_result(result: Any) -> dict:
    if hasattr(result, "model_dump"):
        return result.model_dump()
    if isinstance(result, dict):
        return result
    if hasattr(result, "__dict__"):
        return vars(result)
    return {"raw_result": str(result)}


def main():
    question, taxonomy, contracts, all_cases = load_sources()
    selected_cases = [
        case for case in all_cases
        if case.get("misconception_id") == MISCONCEPTION_ID
    ]

    print("=" * 65)
    print("RC_M03 - GEMINI V0.3 LIVE PILOT")
    print("=" * 65)
    print("Question:", QUESTION_ID)
    print("Misconception:", MISCONCEPTION_ID)
    print("Cases:", len(selected_cases))
    print("Taxonomy type:", type(taxonomy).__name__)
    print("Taxonomy entries:", len(taxonomy))

    if len(selected_cases) != 5:
        raise RuntimeError(f"Expected 5 cases, found {len(selected_cases)}")
    if MISCONCEPTION_ID not in taxonomy:
        raise RuntimeError(f"Missing taxonomy ID: {MISCONCEPTION_ID}")

    analyzer = GeminiSemanticAnalyzer()

    for index, case in enumerate(selected_cases, start=1):
        print("\n" + "-" * 65)
        print(f"CASE {index}: {case.get('case_id')}")
        print("Expected:", case.get("expected_outcome"))
        print("Type:", case.get("case_type"))
        print("Answer:", case.get("student_answer"))

        try:
            result = normalize_result(analyzer.analyze(
                question=question,
                student_answer=case["student_answer"],
                taxonomy=taxonomy,
                evidence_contracts=contracts,
            ))
            print("\n--- GEMINI RESULT ---")
            for key in (
                "status",
                "diagnosis_validation_status",
                "recommended_action",
                "misconception_ids",
                "borderline_misconception_ids",
                "borderline_evidence",
                "borderline_assessment",
                "reason",
                "feedback",
                "confidence",
            ):
                if key in result:
                    print(f"{key}: {result[key]}")
        except Exception as error:
            print("\nAPI / EXECUTION ERROR:", repr(error))
            print("This case is NOT counted as a model decision.")

    print("\n" + "=" * 65)
    print("RC_M03 V0.3 PILOT FINISHED")
    print("=" * 65)


if __name__ == "__main__":
    main()
