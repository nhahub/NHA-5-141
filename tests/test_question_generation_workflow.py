import json

import pandas as pd
import pytest

from generated_question_store import GeneratedQuestionStore
from question_bank import QuestionBank
from question_generation import QuestionGenerationService, approve_candidate


class FakeProvider:
    def __init__(self, *, semantic=None, mutate=None):
        self.semantic = semantic or {
            "concept_aligned": True,
            "unambiguous": True,
            "answer_supported": True,
            "difficulty_appropriate": True,
            "reasons": [],
        }
        self.mutate = mutate

    def generate(self, candidate_id, concept, question_type, difficulty, references):
        payload = {
            "question_id": candidate_id,
            "concept": concept,
            "question": "How does pooling reduce spatial dimensions in a CNN?",
            "correct_answer": "It reduces spatial dimensions by selecting the maximum activation in each local window.",
            "rubric": "Award credit for reducing spatial dimensions and selecting the maximum activation in each local window.",
            "question_type": question_type,
            "answer_options": [],
            "correct_option": None,
            "difficulty": difficulty,
            "key_points": ["spatial dimensions", "maximum activation"],
            "source_reference": references[0],
        }
        if self.mutate:
            payload.update(self.mutate)
        return payload

    def semantic_review(self, candidate, reference_items):
        return self.semantic


def bank():
    return QuestionBank([{
        "question_id": "cnn-ref", "concept": "CNN", "question": "What does pooling do?",
        "correct_answer": "It reduces spatial dimensions by selecting the maximum activation in each local window.",
        "rubric": "Pooling reduces the spatial dimensions.", "difficulty": None,
        "difficulty_reviewed": False, "activity_type": "practice",
    }])


def test_generation_validation_storage_and_teacher_approval_are_end_to_end(tmp_path):
    store = GeneratedQuestionStore(tmp_path / "generated.db")
    service = QuestionGenerationService(FakeProvider(), store, bank())
    result = service.generate("CNN", "written", 2)
    assert result["saved"] is True
    assert result["validation"]["approval_status"] == "pending_teacher_review"
    assert result["validation"]["validation_status"] == "checks_passed_human_review_required"
    candidate_id = result["candidate_id"]
    assert len(store.list_by_status()) == 1

    dataset = tmp_path / "misconceptions.csv"
    pd.DataFrame([{
        "question_id": "cnn-ref", "concept": "CNN", "question": "What does pooling do?",
        "correct_answer": "It reduces spatial dimensions by selecting the maximum activation in each local window.",
        "label": "correct",
    }]).to_csv(dataset, index=False)
    metadata = tmp_path / "question_bank_reviewed.csv"
    approve_candidate(store, candidate_id, "Teacher A", bank(), metadata, "Verified key points and clarity.")
    reviewed = store.get(candidate_id)
    assert reviewed["status"] == "approved"
    assert reviewed["reviewer_id"] == "Teacher A"

    loaded = QuestionBank.from_dataset(path=dataset, reviewed_path=metadata)
    approved_question = loaded.get(result["payload"]["question_id"])
    assert approved_question is not None
    assert approved_question["difficulty_reviewed"] is True
    assert approved_question["reviewer"] == "Teacher A"


def test_invalid_structure_is_not_saved_to_teacher_queue(tmp_path):
    store = GeneratedQuestionStore(tmp_path / "generated.db")
    provider = FakeProvider(mutate={"concept": "Unknown concept"})
    service = QuestionGenerationService(provider, store, bank())
    result = service.generate("CNN", "written", 2)
    assert result["saved"] is False
    assert result["phase"] == "structural"
    assert store.list_by_status() == []


def test_mcq_generation_and_approval_preserve_answer_key(tmp_path):
    reference = bank().get("cnn-ref")["correct_answer"]
    provider = FakeProvider(mutate={
        "question": "Which statement describes pooling in a CNN feature map?",
        "question_type": "mcq",
        "answer_options": [reference, "It increases spatial dimensions.", "It learns convolution filters."],
        "correct_option": "A",
    })
    store = GeneratedQuestionStore(tmp_path / "generated.db")
    service = QuestionGenerationService(provider, store, bank())
    result = service.generate("CNN", "mcq", 3)
    assert result["saved"] is True

    dataset = tmp_path / "misconceptions.csv"
    pd.DataFrame([{
        "question_id": "cnn-ref", "concept": "CNN", "question": "What does pooling do?",
        "correct_answer": reference, "label": "correct",
    }]).to_csv(dataset, index=False)
    metadata = tmp_path / "question_bank_reviewed.csv"
    approve_candidate(store, result["candidate_id"], "Teacher A", bank(), metadata)
    loaded = QuestionBank.from_dataset(path=dataset, reviewed_path=metadata)
    mcq = loaded.get(result["payload"]["question_id"])
    assert mcq["question_type"] == "mcq"
    assert mcq["correct_option"] == "A"
    assert mcq["answer_options"][0] == reference


def test_semantic_warning_stays_pending_until_teacher_decision(tmp_path):
    store = GeneratedQuestionStore(tmp_path / "generated.db")
    provider = FakeProvider(semantic={
        "concept_aligned": False, "unambiguous": True,
        "answer_supported": True, "difficulty_appropriate": True,
        "reasons": ["Prompt may ask about the wrong layer."],
    })
    service = QuestionGenerationService(provider, store, bank())
    result = service.generate("CNN", "written", 2)
    assert result["saved"] is True
    assert result["validation"]["validation_status"] == "flagged_human_review_required"
    assert len(store.list_by_status("pending_teacher_review")) == 1
    with pytest.raises(ValueError, match="required"):
        store.resolve(result["candidate_id"], "approved", "")


def test_semantic_provider_failure_keeps_valid_draft_pending_for_teacher(tmp_path):
    class SemanticFailureProvider(FakeProvider):
        def semantic_review(self, candidate, reference_items):
            raise RuntimeError("semantic provider unavailable")

    store = GeneratedQuestionStore(tmp_path / "generated.db")
    service = QuestionGenerationService(SemanticFailureProvider(), store, bank())

    result = service.generate("CNN", "written", 2)

    assert result["saved"] is True
    assert result["validation"]["validation_status"] == "semantic_check_unavailable_human_review_required"
    assert result["validation"]["approval_status"] == "pending_teacher_review"
    assert len(store.list_by_status("pending_teacher_review")) == 1
    assert result["payload"]["question_id"] not in {item["question_id"] for item in bank().questions()}


def test_generation_provider_failure_does_not_save_a_candidate(tmp_path):
    class GenerationFailureProvider(FakeProvider):
        def generate(self, *args, **kwargs):
            raise RuntimeError("generation provider unavailable")

    store = GeneratedQuestionStore(tmp_path / "generated.db")
    service = QuestionGenerationService(GenerationFailureProvider(), store, bank())

    with pytest.raises(RuntimeError, match="generation provider unavailable"):
        service.generate("CNN", "written", 2)

    assert store.list_by_status() == []


def test_candidate_cannot_be_approved_without_reviewer_or_after_resolution(tmp_path):
    store = GeneratedQuestionStore(tmp_path / "generated.db")
    service = QuestionGenerationService(FakeProvider(), store, bank())
    result = service.generate("CNN", "written", 2)
    with pytest.raises(ValueError, match="required"):
        approve_candidate(store, result["candidate_id"], "", bank(), tmp_path / "reviewed.csv")
    store.resolve(result["candidate_id"], "rejected", "Teacher B")
    with pytest.raises(ValueError, match="no longer pending"):
        approve_candidate(store, result["candidate_id"], "Teacher B", bank(), tmp_path / "reviewed.csv")


def test_bedrock_provider_parses_json_and_rejects_unexpected_shape():
    from question_generation import BedrockQuestionProvider, parse_json_object

    assert parse_json_object('```json\n{"ok": true}\n```') == {"ok": True}
    with pytest.raises(ValueError, match="JSON"):
        parse_json_object("not json")

    class Client:
        def converse(self, **kwargs):
            return {"output": {"message": {"content": [{"text": '{"concept_aligned": true}'}]}}}

    provider = BedrockQuestionProvider(Client(), "test-model")
    with pytest.raises(ValueError, match="boolean"):
        provider.semantic_review({}, [])
