"""Full RC_01 (RC_M01..RC_M03) live regression pilot for Gemini v0.3.

Run from project root:
    .\\.venv\\Scripts\\python.exe .\\test_rc01_full_live_v0_3.py

Uses the real Gemini API via the existing project .env. No production files are modified.
"""
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
sys.path.insert(0, str(ROOT / "backend" / "core"))

from gemini_service_semantic_validation_candidate_v0_3 import GeminiSemanticAnalyzer  # noqa: E402

QUESTION_ID = "RC_01_Q001"
TARGET_IDS = {
    "RC_M01_TARGET_TYPE_REVERSAL",
    "RC_M02_LOGISTIC_NAME_CONFUSION",
    "RC_M03_FIXED_THRESHOLD_ALWAYS_OPTIMAL",
}


def load_sources():
    with (DATA / "questions.csv").open(encoding="utf-8-sig", newline="") as f:
        questions = list(csv.DictReader(f))
    with (DATA / "misconceptions.csv").open(encoding="utf-8-sig", newline="") as f:
        taxonomy_rows = list(csv.DictReader(f))
    taxonomy = {r["misconception_id"]: r for r in taxonomy_rows if r.get("misconception_id")}
    contracts = json.loads((DATA / "evidence_contracts_candidate_v0_1.json").read_text(encoding="utf-8"))
    fixture_data = json.loads((DATA / "evidence_contract_test_cases_candidate_v0_1.json").read_text(encoding="utf-8"))
    cases = fixture_data.get("cases", []) if isinstance(fixture_data, dict) else fixture_data
    question = next((q for q in questions if q.get("question_id") == QUESTION_ID), None)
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


def expected_status(outcome: str) -> str:
    return {
        "accept_candidate": "supported_pending_sme_review",
        "reject_candidate": "no_candidate",
        "abstain": "abstained_borderline",
    }.get(outcome, "UNKNOWN_EXPECTATION")


def main():
    question, taxonomy, contracts, all_cases = load_sources()
    selected = [c for c in all_cases if c.get("misconception_id") in TARGET_IDS]
    selected.sort(key=lambda c: (c.get("misconception_id", ""), c.get("case_id", "")))

    print("=" * 72)
    print("RC_01 - GEMINI V0.3 FULL LIVE REGRESSION PILOT")
    print("=" * 72)
    print(f"Question: {QUESTION_ID}")
    print(f"Cases: {len(selected)} (expected 15; 5 per misconception)")
    print(f"Taxonomy entries: {len(taxonomy)}")
    print("Target IDs:", ", ".join(sorted(TARGET_IDS)))

    if len(selected) != 15:
        raise RuntimeError(f"Expected 15 RC_01 cases, found {len(selected)}")
    missing = TARGET_IDS - set(taxonomy)
    if missing:
        raise RuntimeError(f"Missing taxonomy IDs: {sorted(missing)}")

    analyzer = GeminiSemanticAnalyzer()
    results = []
    for i, case in enumerate(selected, 1):
        print("\n" + "-" * 72)
        print(f"CASE {i}/15: {case.get('case_id')}")
        print(f"Expected: {case.get('expected_outcome')} | Type: {case.get('case_type')}")
        print("Answer:", case.get("student_answer"))
        try:
            result = normalize_result(analyzer.analyze(
                question=question,
                student_answer=case["student_answer"],
                taxonomy=taxonomy,
                evidence_contracts=contracts,
            ))
            actual = result.get("diagnosis_validation_status", "MISSING_STATUS")
            expected = expected_status(case.get("expected_outcome", ""))
            ids = result.get("misconception_ids", []) or []
            borderline_ids = result.get("borderline_misconception_ids", []) or []
            # For abstention, v0.3 stores the matched ID separately from diagnosis candidates.
            if expected == "abstained_borderline":
                id_match = case.get("misconception_id") in borderline_ids
            elif expected == "supported_pending_sme_review":
                id_match = case.get("misconception_id") in ids
            else:
                id_match = case.get("misconception_id") not in ids and case.get("misconception_id") not in borderline_ids
            status_match = actual == expected
            passed = status_match and id_match
            results.append({"case_id": case.get("case_id"), "expected": expected,
                            "actual": actual, "status_match": status_match,
                            "id_match": id_match, "passed": passed, "error": None})
            print("Actual status:", actual)
            print("Recommended action:", result.get("recommended_action"))
            print("Misconception IDs:", ids)
            if borderline_ids:
                print("Borderline IDs:", borderline_ids)
                print("Borderline evidence:", result.get("borderline_evidence", []))
            print("Feedback:", result.get("feedback", ""))
            print(f"CASE RESULT: {'PASS' if passed else 'MISMATCH'} (status={status_match}, ID={id_match})")
        except Exception as e:
            results.append({"case_id": case.get("case_id"), "expected": expected_status(case.get("expected_outcome", "")),
                            "actual": "API_OR_EXECUTION_ERROR", "status_match": False,
                            "id_match": False, "passed": False, "error": repr(e)})
            print("API / EXECUTION ERROR:", repr(e))
            print("This case is NOT counted as a model decision.")

    print("\n" + "=" * 72)
    print("RC_01 V0.3 REGRESSION SUMMARY")
    print("=" * 72)
    for mid in sorted(TARGET_IDS):
        subset = [r for r in results if r["case_id"].startswith(mid)]
        valid = [r for r in subset if r["actual"] != "API_OR_EXECUTION_ERROR"]
        print(f"{mid}: {sum(r['passed'] for r in subset)}/{len(subset)} pass; {len(valid)} valid model decisions; {len(subset)-len(valid)} errors")
    print(f"OVERALL: {sum(r['passed'] for r in results)}/{len(results)} cases pass")
    print("Note: synthetic pilot only; passing does not establish general model accuracy or SME approval.")
    print("All accepted results remain pending_sme_review; no mastery update is performed.")
    print("=" * 72)

    report_path = ROOT / "rc01_v0_3_regression_report.json"
    report_path.write_text(json.dumps({"question_id": QUESTION_ID, "results": results}, indent=2), encoding="utf-8")
    print("Machine-readable report:", report_path.name)


if __name__ == "__main__":
    main()
