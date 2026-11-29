"""Offline regression checks for the Gemini semantic-validation candidate.

Uses a fake Gemini client. No network/API calls are made and no .env key is needed.
Run from the project root with the project's venv Python.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend" / "core"))

from gemini_service_semantic_validation_candidate_v0_2 import GeminiSemanticAnalyzer

DATA = ROOT / "data" / "processed"
MID = "RC_M01_TARGET_TYPE_REVERSAL"


class _Response:
    def __init__(self, payload: dict[str, Any]):
        self.text = json.dumps(payload, ensure_ascii=False)


class _FakeModels:
    def __init__(self, payloads: list[dict[str, Any]]):
        self.payloads = list(payloads)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> _Response:
        self.calls.append(kwargs)
        if not self.payloads:
            raise AssertionError("Unexpected extra model call")
        return _Response(self.payloads.pop(0))


class _FakeClient:
    def __init__(self, payloads: list[dict[str, Any]]):
        self.models = _FakeModels(payloads)


def _load_sources() -> tuple[dict[str, str], dict[str, dict[str, str]], dict[str, Any]]:
    with (DATA / "questions.csv").open(encoding="utf-8-sig", newline="") as f:
        questions = list(csv.DictReader(f))
    with (DATA / "misconceptions.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    contracts = json.loads(
        (DATA / "evidence_contracts_candidate_v0_1.json").read_text(encoding="utf-8")
    )
    question = next((q for q in questions if q["question_id"] == "RC_01_Q001"), None)
    if question is None:
        raise RuntimeError("RC_01_Q001 is missing from data/processed/questions.csv")
    taxonomy = {row["misconception_id"]: row for row in rows}
    return question, taxonomy, contracts


def _primary(answer: str, correctness: str = "incorrect") -> dict[str, Any]:
    return {
        "correctness": correctness,
        "key_points": [],
        "misconception_candidates": [{
            "misconception_id": MID,
            "evidence_quote": answer,
            "evidence_rationale": "Candidate rationale for offline regression test.",
        }],
        "confidence": 0.9,
        "feedback": "Offline test feedback.",
    }


def main() -> None:
    question, taxonomy, contracts = _load_sources()

    # A taxonomy negative_example is an incorrect student belief and can support diagnosis.
    negative_example = (
        "There are only two possible outcomes, which makes the problem "
        "regression rather than classification."
    )
    supported = {
        "reviews": [{
            "misconception_id": MID,
            "decision": "supported_pending_sme_review",
            "reason": "Explicitly reverses classification and regression.",
        }]
    }
    analyzer = GeminiSemanticAnalyzer()
    analyzer.client = _FakeClient([_primary(negative_example), supported])
    result = analyzer.analyze(
        question=question,
        student_answer=negative_example,
        taxonomy=taxonomy,
        evidence_contracts=contracts,
    )
    assert result["misconception_ids"] == [MID], result
    assert result["diagnosis_validation_status"] == "supported_pending_sme_review", result
    review_prompt = json.loads(analyzer.client.models.calls[1]["contents"])
    labels = review_prompt["taxonomy_example_label_semantics"]
    assert "Incorrect-answer examples" in labels["negative_examples"]
    assert "Correct-understanding examples" in labels["positive_examples"]
    assert "Ambiguous or context-dependent" in labels["borderline_cases"]
    assert review_prompt["candidate_reviews"][0]["evidence_contract"]["misconception_id"] == MID

    # A borderline case must be abstained, not accepted.
    borderline = (
        "The target is an ordered rating from 1 to 5; I would first clarify "
        "whether the scale is treated as ordinal categories or as an "
        "approximately interval-valued measurement."
    )
    abstain = {
        "reviews": [{
            "misconception_id": MID,
            "decision": "abstain_borderline",
            "reason": "This matches the taxonomy borderline case.",
        }]
    }
    analyzer2 = GeminiSemanticAnalyzer()
    analyzer2.client = _FakeClient([_primary(borderline, "insufficient_evidence"), abstain])
    result2 = analyzer2.analyze(
        question=question,
        student_answer=borderline,
        taxonomy=taxonomy,
        evidence_contracts=contracts,
    )
    assert result2["misconception_ids"] == [], result2
    assert result2["diagnosis_validation_status"] == "abstained_borderline", result2
    assert result2["recommended_action"] == "ask_for_clarification", result2

    # Missing contracts must fail closed before any model call.
    analyzer3 = GeminiSemanticAnalyzer()
    analyzer3.client = _FakeClient([])
    result3 = analyzer3.analyze(
        question=question,
        student_answer="test",
        taxonomy=taxonomy,
        evidence_contracts=None,
    )
    assert result3["status"] == "missing_or_invalid_evidence_contracts", result3
    assert analyzer3.client.models.calls == []

    print("OFFLINE REGRESSION TESTS PASSED")
    print("- negative_examples can support a misconception candidate")
    print("- borderline case returns abstained_borderline")
    print("- missing Evidence Contracts fail closed before model calls")
    print("- fake Gemini client only; no API/network calls made")


if __name__ == "__main__":
    main()
