import copy
import json
from pathlib import Path

import pytest

import backend.main_gemini_v042_candidate as candidate


class FakeGemini:
    enabled = True

    def __init__(self):
        pass


@pytest.mark.parametrize(
    "mutation, expected_error",
    [
        ("missing", "Expected exactly 12"),
        ("duplicate", "duplicate misconception_id"),
        ("wrong_concept", "Contract taxonomy mismatch"),
    ],
)
def test_invalid_evidence_contracts_disable_gemini_but_keep_local_ml(
    tmp_path, monkeypatch, mutation, expected_error
):
    source = (
        candidate.PROJECT_ROOT
        / "data"
        / "processed"
        / "evidence_contracts_candidate_v0_1.json"
    )
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload = copy.deepcopy(payload)

    if mutation == "missing":
        payload["contracts"].pop()

    elif mutation == "duplicate":
        payload["contracts"][-1]["misconception_id"] = (
            payload["contracts"][0]["misconception_id"]
        )

    elif mutation == "wrong_concept":
        payload["contracts"][0]["concept_id"] = "INVALID_CONCEPT"

    test_file = tmp_path / "contracts.json"
    test_file.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )

    monkeypatch.setattr(candidate, "EVIDENCE_CONTRACTS_PATH", test_file)
    monkeypatch.setattr(candidate, "GeminiSemanticAnalyzer", FakeGemini)
    monkeypatch.setattr(candidate, "init_db", lambda: None)
    monkeypatch.setenv("GEMINI_SHADOW_MODE", "true")
    monkeypatch.setenv("GEMINI_SYNTHETIC_DATA_ONLY", "true")

    services = candidate.Services()
    services.load()

    assert services.engine is not None, "Local ML must remain loaded"
    assert services.questions is not None
    assert len(services.questions) == 160
    assert services.gemini is None
    assert services.gemini_shadow_enabled is False
    assert services.evidence_contracts == {}


