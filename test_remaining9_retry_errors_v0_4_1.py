"""Full RC_01 (RC_M01..RC_M03) live regression pilot for Gemini v0.4 observability.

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

from gemini_service_semantic_validation_candidate_v0_4_1 import GeminiSemanticAnalyzer  # noqa: E402

EXCLUDED_IDS = {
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
    questions_by_concept = {q.get("concept_id"): q for q in questions if q.get("question_id") == f"{q.get('concept_id')}_Q001"}
    return questions_by_concept, taxonomy, contracts, cases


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



def classify_execution_failure(result: dict) -> str | None:
    """Use explicit v0.4 observability metadata; never count execution failures as decisions."""
    stage = result.get("execution_stage")
    error_type = result.get("execution_error_type")
    if error_type:
        return f"{stage or 'unknown'}:{error_type}"
    if result.get("available") is False:
        return str(result.get("status") or "service_unavailable")
    status = str(result.get("diagnosis_validation_status", "")).strip()
    service_status = str(result.get("status", "")).strip().lower()
    if status in {"", "not_run", "missing_status"}:
        return status or "missing_status"
    if service_status in {"api_error", "disabled", "invalid_input",
                          "missing_or_invalid_evidence_contracts",
                          "empty_response"}:
        return service_status
    return None


def candidate_decisions(result: dict) -> dict[str, str]:
    """Collect second-pass decisions without treating candidates as approved diagnoses."""
    found = {}
    candidates = result.get("misconception_candidates", []) or []
    if isinstance(candidates, list):
        for item in candidates:
            if not isinstance(item, dict):
                continue
            mid = str(item.get("misconception_id", "")).strip()
            decision = str(item.get("semantic_validation", "")).strip()
            if mid and decision:
                found[mid] = decision
    return found


def main():
    questions_by_concept, taxonomy, contracts, all_cases = load_sources()
    target_ids = set(taxonomy) - EXCLUDED_IDS
    original_report = ROOT / "remaining9_v0_4_1_regression_report.json"
    if not original_report.exists():
        raise FileNotFoundError(f"Missing original report: {original_report}")

    previous = json.loads(original_report.read_text(encoding="utf-8"))
    failed_ids = {
        r.get("case_id")
        for r in previous.get("results", [])
        if r.get("classification") == "execution_error"
    }

    if len(failed_ids) != 23:
        raise RuntimeError(
            f"Expected 23 execution-error cases; found {len(failed_ids)}"
        )

    selected = [
        c for c in all_cases
        if c.get("misconception_id") in target_ids
        and c.get("case_id") in failed_ids
    ]
    selected.sort(key=lambda c: (c.get("concept_id", ""), c.get("misconception_id", ""), c.get("case_id", "")))

    print("=" * 72)
    print("REMAINING 9 MISCONCEPTIONS - V0.4.1 FAILED-CASE RETRY")
    print("=" * 72)
    print(f"Cases: {len(selected)} (retrying previous execution errors only)")
    print(f"Taxonomy entries: {len(taxonomy)}")
    print(f"Remaining misconception IDs: {len(target_ids)}")
    print("Target IDs:", ", ".join(sorted(target_ids)))

    if len(target_ids) != 9 or len(selected) != 23:
        raise RuntimeError(
            f"Expected 9 remaining IDs / 23 retry cases; found {len(target_ids)} IDs / {len(selected)} cases"
        )
    missing_concepts = sorted(
        {c.get("concept_id", "") for c in selected} - set(questions_by_concept)
    )
    if missing_concepts:
        raise RuntimeError(f"Missing Q001 question for concepts: {missing_concepts}")

    analyzer = GeminiSemanticAnalyzer()
    results = []

    for i, case in enumerate(selected, 1):
        mid = case.get("misconception_id", "")
        expected_outcome = case.get("expected_outcome", "")
        expected = expected_status(expected_outcome)

        print("\n" + "-" * 72)
        question = questions_by_concept.get(case.get("concept_id", ""))
        if question is None:
            raise RuntimeError(f"No Q001 question for concept {case.get('concept_id')}")
        print(f"CASE {i}/{len(selected)}: {case.get('case_id')}")
        print(f"Question: {question.get('question_id')} | Concept: {case.get('concept_id')}")
        print(f"Expected: {expected_outcome} | Type: {case.get('case_type')}")
        print("Answer:", case.get("student_answer"))

        try:
            result = normalize_result(analyzer.analyze(
                question=question,
                student_answer=case["student_answer"],
                taxonomy=taxonomy,
                evidence_contracts=contracts,
            ))

            execution_error = classify_execution_failure(result)
            if execution_error:
                record = {
                    "case_id": case.get("case_id"),
                    "misconception_id": mid,
                    "expected": expected,
                    "actual": result.get("diagnosis_validation_status", "MISSING_STATUS"),
                    "result_status": result.get("status"),
                    "classification": "execution_error",
                    "execution_error": execution_error,
                    "execution_http_status": result.get("execution_http_status"),
                    "execution_retryability": result.get("execution_retryability", "unknown"),
                    "execution_error_message": result.get("execution_error_message"),
                    "status_match": False,
                    "id_match": False,
                    "passed": False,
                }
                results.append(record)
                print("Actual status:", record["actual"])
                print("SERVICE / EXECUTION FAILURE:", execution_error)
                print("HTTP status:", result.get("execution_http_status"))
                print("Retryability:", result.get("execution_retryability", "unknown"))
                print("Sanitized message:", result.get("execution_error_message"))
                print("This case is NOT counted as a model decision.")
                continue

            actual = result.get("diagnosis_validation_status", "MISSING_STATUS")
            ids = result.get("misconception_ids", []) or []
            borderline_ids = result.get("borderline_misconception_ids", []) or []
            decisions = candidate_decisions(result)

            if expected == "abstained_borderline":
                # v0.3 can expose a borderline ID either in the dedicated
                # no-candidate fields or as a second-pass candidate decision.
                id_match = (
                    mid in borderline_ids
                    or decisions.get(mid) == "abstain_borderline"
                )
            elif expected == "supported_pending_sme_review":
                id_match = (
                    mid in ids
                    or decisions.get(mid) == "supported_pending_sme_review"
                )
            elif expected == "no_candidate":
                id_match = (
                    mid not in ids
                    and mid not in borderline_ids
                    and decisions.get(mid) not in {
                        "supported_pending_sme_review", "abstain_borderline"
                    }
                )
            else:
                id_match = False

            status_match = actual == expected
            passed = status_match and id_match
            record = {
                "case_id": case.get("case_id"),
                "misconception_id": mid,
                "expected": expected,
                "actual": actual,
                "result_status": result.get("status"),
                "classification": "valid_model_decision",
                "status_match": status_match,
                "id_match": id_match,
                "candidate_semantic_decision": decisions.get(mid),
                "passed": passed,
                "execution_error": None,
            }
            results.append(record)

            print("Actual status:", actual)
            print("Recommended action:", result.get("recommended_action"))
            print("Misconception IDs:", ids)
            if borderline_ids:
                print("Borderline IDs:", borderline_ids)
            if mid in decisions:
                print("Candidate semantic decision:", decisions[mid])
            print("Feedback:", result.get("feedback", ""))
            print(f"CASE RESULT: {'PASS' if passed else 'MISMATCH'} "
                  f"(status={status_match}, ID={id_match})")

        except Exception as exc:
            record = {
                "case_id": case.get("case_id"),
                "misconception_id": mid,
                "expected": expected,
                "actual": "API_OR_EXECUTION_ERROR",
                "classification": "execution_error",
                "status_match": False,
                "id_match": False,
                "passed": False,
                "execution_error": repr(exc),
            }
            results.append(record)
            print("API / EXECUTION ERROR:", repr(exc))
            print("This case is NOT counted as a model decision.")

    print("\n" + "=" * 72)
    print("REMAINING 9 MISCONCEPTIONS V0.4.1 REGRESSION SUMMARY")
    print("=" * 72)

    for mid in sorted(target_ids):
        subset = [r for r in results if r["misconception_id"] == mid]
        valid = [r for r in subset if r["classification"] == "valid_model_decision"]
        errors = [r for r in subset if r["classification"] == "execution_error"]
        passed = sum(r["passed"] for r in valid)
        mismatches = sum(not r["passed"] for r in valid)
        print(
            f"{mid}: {passed}/{len(subset)} pass; "
            f"{len(valid)} valid model decisions; "
            f"{mismatches} decision mismatches; {len(errors)} execution errors"
        )

    valid_all = [r for r in results if r["classification"] == "valid_model_decision"]
    error_all = [r for r in results if r["classification"] == "execution_error"]
    pass_all = sum(r["passed"] for r in valid_all)
    print(f"OVERALL: {pass_all}/{len(results)} total cases pass")
    print(f"VALID MODEL DECISIONS: {len(valid_all)}")
    print(f"EXECUTION ERRORS: {len(error_all)}")
    print(f"DECISION MISMATCHES: {sum(not r['passed'] for r in valid_all)}")
    print("Note: synthetic pilot only; passing does not establish general model accuracy or SME approval.")
    print("All accepted results remain pending_sme_review; no mastery update is performed.")
    print("=" * 72)

    report_path = ROOT / "remaining9_v0_4_1_retry_report.json"
    report = {
        "question_ids_by_concept": {cid: q.get("question_id") for cid, q in questions_by_concept.items()},
        "test_harness_version": "v0.4.1-remaining9",
        "summary": {
            "total_cases": len(results),
            "valid_model_decisions": len(valid_all),
            "execution_errors": len(error_all),
            "passed_cases": pass_all,
            "decision_mismatches": sum(not r["passed"] for r in valid_all),
        },
        "results": results,
        "limitations": [
            "Synthetic pilot only; does not establish general model accuracy.",
            "Passing does not establish SME approval.",
            "No learner mastery update is performed.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Machine-readable report:", report_path.name)


if __name__ == "__main__":
    main()
