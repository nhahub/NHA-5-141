"""Live Gemini v0.2 pilot for RC_M03.

Run from the project root with:
    .\.venv\Scripts\python.exe .\test_rc_m03_live_v0_2.py

This script uses the real Gemini API through the existing project configuration.
It does not modify the original service, taxonomy, contracts, or question files.
"""

import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"

# Import the candidate service without changing the project package structure.
sys.path.insert(0, str(ROOT / "backend" / "core"))

from gemini_service_semantic_validation_candidate_v0_2 import (  # noqa: E402
    GeminiSemanticAnalyzer,
)

QUESTION_ID = "RC_01_Q001"
MISCONCEPTION_ID = "RC_M03_FIXED_THRESHOLD_ALWAYS_OPTIMAL"


def load_sources():
    questions_path = DATA / "questions.csv"
    taxonomy_path = DATA / "misconceptions.csv"
    contracts_path = DATA / "evidence_contracts_candidate_v0_1.json"
    cases_path = DATA / "evidence_contract_test_cases_candidate_v0_1.json"

    for path in (questions_path, taxonomy_path, contracts_path, cases_path):
        if not path.exists():
            raise FileNotFoundError(f"Required project file not found: {path}")

    with questions_path.open(encoding="utf-8-sig", newline="") as f:
        questions = list(csv.DictReader(f))

    with taxonomy_path.open(encoding="utf-8-sig", newline="") as f:
        taxonomy_rows = list(csv.DictReader(f))

    # The candidate service expects taxonomy as:
    # {misconception_id: taxonomy_record}
    taxonomy = {
        row["misconception_id"]: row
        for row in taxonomy_rows
        if row.get("misconception_id")
    }

    # Keep the full contract artifact structure. The service's _contract_map()
    # helper is responsible for normalizing it.
    contracts = json.loads(contracts_path.read_text(encoding="utf-8"))

    test_data = json.loads(cases_path.read_text(encoding="utf-8"))
    cases = test_data.get("cases", []) if isinstance(test_data, dict) else test_data

    question = next(
        (q for q in questions if q.get("question_id") == QUESTION_ID),
        None,
    )
    if question is None:
        raise RuntimeError(
            f"{QUESTION_ID} is missing from {questions_path}"
        )

    return question, taxonomy, contracts, cases


def normalize_result(result: Any) -> dict:
    if hasattr(result, "model_dump"):
        return result.model_dump()
    if isinstance(result, dict):
        return result
    if hasattr(result, "__dict__"):
        return vars(result)
    return {"raw_result": str(result)}


def main() -> None:
    question, taxonomy, contracts, all_cases = load_sources()

    selected_cases = [
        case
        for case in all_cases
        if case.get("misconception_id") == MISCONCEPTION_ID
    ]

    print("=" * 65)
    print("RC_M03 - GEMINI V0.2 LIVE PILOT")
    print("=" * 65)
    print("Question:", QUESTION_ID)
    print("Misconception:", MISCONCEPTION_ID)
    print("Cases:", len(selected_cases))
    print("Taxonomy type:", type(taxonomy).__name__)
    print("Taxonomy entries:", len(taxonomy))

    if len(selected_cases) != 5:
        raise RuntimeError(
            f"Expected exactly 5 RC_M03 cases, found {len(selected_cases)}"
        )

    if MISCONCEPTION_ID not in taxonomy:
        raise RuntimeError(
            f"{MISCONCEPTION_ID} is missing from misconceptions.csv"
        )

    print("\nInitializing Gemini analyzer...")
    analyzer = GeminiSemanticAnalyzer()

    for index, case in enumerate(selected_cases, start=1):
        print("\n" + "-" * 65)
        print(f"CASE {index}: {case.get('case_id')}")
        print("Expected:", case.get("expected_outcome"))
        print("Type:", case.get("case_type"))
        print("Answer:", case.get("student_answer"))

        try:
            result = analyzer.analyze(
                question=question,
                student_answer=case["student_answer"],
                taxonomy=taxonomy,
                evidence_contracts=contracts,
            )
            result = normalize_result(result)

            print("\n--- GEMINI RESULT ---")
            for key in (
                "status",
                "diagnosis_validation_status",
                "recommended_action",
                "misconception_ids",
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
    print("RC_M03 PILOT FINISHED")
    print("=" * 65)


if __name__ == "__main__":
    main()
