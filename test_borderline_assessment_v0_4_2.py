"""Offline tests for the standalone borderline assessment in v0.4.2."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend" / "core"))

import gemini_service_semantic_validation_candidate_v0_4_2 as service

service._GEMINI_MIN_INTERVAL_SECONDS = 0.0

DATA = ROOT / "data" / "processed"
MID = "RC_M01_TARGET_TYPE_REVERSAL"


class FakeResponse:
    def __init__(self, payload: dict[str, Any]):
        self.text = json.dumps(payload, ensure_ascii=False)


class FakeModels:
    def __init__(self, payloads: list[dict[str, Any]]):
        self.payloads = list(payloads)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if not self.payloads:
            raise AssertionError("Unexpected extra model call")
        return FakeResponse(self.payloads.pop(0))


class FakeClient:
    def __init__(self, payloads):
        self.models = FakeModels(payloads)


def load_data():
    with (DATA / "misconceptions.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    artifact = json.loads(
        (DATA / "evidence_contracts_candidate_v0_1.json").read_text(
            encoding="utf-8"
        )
    )

    taxonomy_all = {row["misconception_id"]: row for row in rows}
    contracts_all = {
        item["misconception_id"]: item
        for item in artifact["contracts"]
    }

    assert MID in taxonomy_all
    assert MID in contracts_all

    return {MID: taxonomy_all[MID]}, {MID: contracts_all[MID]}


def run():
    taxonomy, contracts = load_data()
    answer = (
        "The target is an ordered rating from 1 to 5; "
        "I would first clarify the scale."
    )
    exact_quote = "ordered rating from 1 to 5"

    # 1. Exact evidence supports a borderline abstention.
    analyzer1 = service.GeminiSemanticAnalyzer()
    analyzer1.client = FakeClient([{
        "reviews": [{
            "misconception_id": MID,
            "decision": "abstain_borderline",
            "evidence_quote": exact_quote,
            "reason": "The answer matches the supplied ordinal-scale boundary.",
        }]
    }])

    result1 = analyzer1._assess_borderline_cases(
        taxonomy=taxonomy,
        student_answer=answer,
        contracts=contracts,
    )
    assert result1["status"] == "abstained_borderline", result1
    assert result1["misconception_ids"] == [MID], result1
    assert result1["evidence"] == [exact_quote], result1
    assert len(analyzer1.client.models.calls) == 1

    # 2. No supported borderline condition.
    analyzer2 = service.GeminiSemanticAnalyzer()
    analyzer2.client = FakeClient([{
        "reviews": [{
            "misconception_id": MID,
            "decision": "no_borderline_match",
            "evidence_quote": "",
            "reason": "No supplied borderline condition is present.",
        }]
    }])

    result2 = analyzer2._assess_borderline_cases(
        taxonomy=taxonomy,
        student_answer="Classification predicts categories.",
        contracts=contracts,
    )
    assert result2["status"] == "no_borderline_match", result2
    assert result2["misconception_ids"] == [], result2
    assert len(analyzer2.client.models.calls) == 1

    # 3. Explicit uncertainty must remain uncertainty.
    analyzer3 = service.GeminiSemanticAnalyzer()
    analyzer3.client = FakeClient([{
        "reviews": [{
            "misconception_id": MID,
            "decision": "uncertain",
            "evidence_quote": "",
            "reason": "The context is insufficient.",
        }]
    }])

    result3 = analyzer3._assess_borderline_cases(
        taxonomy=taxonomy,
        student_answer=answer,
        contracts=contracts,
    )
    assert result3["status"] == "uncertain", result3
    assert result3["misconception_ids"] == [], result3
    assert len(analyzer3.client.models.calls) == 1

    # 4. Missing ID decision must fail closed.
    analyzer4 = service.GeminiSemanticAnalyzer()
    analyzer4.client = FakeClient([{"reviews": []}])

    result4 = analyzer4._assess_borderline_cases(
        taxonomy=taxonomy,
        student_answer=answer,
        contracts=contracts,
    )
    assert result4["status"] == "uncertain", result4
    assert result4["misconception_ids"] == [], result4
    assert analyzer4._last_execution_error is not None
    assert len(analyzer4.client.models.calls) == 1

    # 5. Empty taxonomy returns safely without a model call.
    analyzer5 = service.GeminiSemanticAnalyzer()
    analyzer5.client = FakeClient([])

    result5 = analyzer5._assess_borderline_cases(
        taxonomy={},
        student_answer=answer,
        contracts={},
    )
    assert result5["status"] == "no_borderline_match", result5
    assert analyzer5.client.models.calls == []

    print("STANDALONE BORDERLINE TESTS V0.4.2 PASSED")
    print("- Exact quote produces abstained_borderline")
    print("- Unsupported borderline returns no_borderline_match")
    print("- Unresolved review remains uncertain")
    print("- Missing ID decision fails closed")
    print("- Empty taxonomy makes no model call")
    print("- Fake Gemini only; no API/network calls")


if __name__ == "__main__":
    run()
