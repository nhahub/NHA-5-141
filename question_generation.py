"""Opt-in Bedrock draft generation with deterministic gates and teacher approval."""
from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from generated_question_store import GeneratedQuestionStore
from question_validation import validate_generated_payload


def _response_text(response):
    try:
        return "".join(
            block.get("text", "")
            for block in response["output"]["message"]["content"]
            if isinstance(block, dict)
        ).strip()
    except (KeyError, TypeError) as exc:
        raise ValueError("Bedrock returned an unexpected response shape") from exc


def parse_json_object(value):
    text = str(value or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Bedrock output is not valid JSON: {exc.msg}") from exc
    if not isinstance(decoded, dict):
        raise ValueError("Bedrock output must be one JSON question object")
    return decoded


class BedrockQuestionProvider:
    """Bedrock Converse adapter. Its output is never trusted or auto-approved."""

    def __init__(self, client, model_id):
        self.client = client
        self.model_id = model_id

    def generate(self, candidate_id, concept, question_type, difficulty, references):
        prompt = {
            "task": "Draft one educational question for a teacher to review.",
            "rules": [
                "Return exactly one JSON object, no markdown.",
                "Use the supplied concept exactly.",
                "Use exactly one supplied reference answer as source_reference; do not introduce unsupported key points.",
                "The correct_answer must be supported by source_reference and every key_point must occur in source_reference.",
                "For written questions include a rubric that explicitly covers all key_points.",
                "For MCQ include 2-6 distinct options, exactly one correct_option letter, and matching correct_answer text.",
                "Use a clear, specific question ending with a question mark; avoid placeholders and ambiguous pronouns.",
                "This is a draft. A teacher must verify concept alignment, ambiguity, difficulty, answer key, and rubric.",
            ],
            "required_schema": [
                "question_id", "concept", "question", "correct_answer", "rubric", "question_type",
                "answer_options", "correct_option", "difficulty", "key_points", "source_reference",
            ],
            "candidate_id": candidate_id,
            "concept": concept,
            "question_type": question_type,
            "difficulty": difficulty,
            "available_reference_answers": references,
        }
        response = self.client.converse(
            modelId=self.model_id,
            messages=[{"role": "user", "content": [{"text": json.dumps(prompt, ensure_ascii=False)}]}],
            inferenceConfig={"maxTokens": 900, "temperature": 0.2},
        )
        return parse_json_object(_response_text(response))

    def semantic_review(self, candidate, reference_items):
        request = {
            "task": "Independently inspect this draft. Return JSON booleans and concise reasons only.",
            "checks": [
                "concept_aligned: question tests the named concept",
                "unambiguous: a knowledgeable student can infer one clear task",
                "answer_supported: answer and rubric are supported by the selected source reference",
                "difficulty_appropriate: stated difficulty is plausible for the prompt",
            ],
            "candidate": candidate,
            "reference_items": reference_items,
            "schema": {"concept_aligned": "boolean", "unambiguous": "boolean",
                       "answer_supported": "boolean", "difficulty_appropriate": "boolean", "reasons": ["string"]},
        }
        response = self.client.converse(
            modelId=self.model_id,
            messages=[{"role": "user", "content": [{"text": json.dumps(request, ensure_ascii=False)}]}],
            inferenceConfig={"maxTokens": 500, "temperature": 0},
        )
        result = parse_json_object(_response_text(response))
        flags = ("concept_aligned", "unambiguous", "answer_supported", "difficulty_appropriate")
        if any(not isinstance(result.get(flag), bool) for flag in flags):
            raise ValueError("Bedrock semantic check omitted a required boolean result")
        return result


class QuestionGenerationService:
    def __init__(self, provider, store: GeneratedQuestionStore, question_bank):
        self.provider = provider
        self.store = store
        self.question_bank = question_bank
        self.known_concepts = {item["concept"] for item in question_bank.questions()}
        self.references = {}
        for item in question_bank.questions():
            self.references.setdefault(item["concept"], []).append({
                "question_id": item["question_id"], "question": item["question"],
                "reference_answer": item["correct_answer"], "rubric": item.get("rubric", ""),
            })

    def generate(self, concept, question_type="written", difficulty=2):
        if concept not in self.known_concepts:
            raise ValueError("Choose a concept from the active question bank")
        if question_type not in {"written", "mcq"}:
            raise ValueError("question_type must be written or mcq")
        if isinstance(difficulty, bool) or not isinstance(difficulty, int) or difficulty not in range(1, 6):
            raise ValueError("difficulty must be an integer from 1 to 5")
        candidate_id = f"generated-{uuid.uuid4().hex}"
        reference_items = self.references[concept]
        reference_answers = list(dict.fromkeys(item["reference_answer"] for item in reference_items if item["reference_answer"]))
        payload = self.provider.generate(candidate_id, concept, question_type, difficulty, reference_answers)
        existing = self.question_bank.questions()
        structural = validate_generated_payload(
            payload, existing, known_concepts=self.known_concepts,
            reference_answers={c: [item["reference_answer"] for item in rows] for c, rows in self.references.items()},
        )
        if not structural["valid"]:
            return {"saved": False, "phase": "structural", "validation": structural, "payload": payload}
        if payload.get("question_id") != candidate_id:
            structural["valid"] = False
            structural["validation_status"] = "rejected_regenerate_or_review"
            structural["errors"].append("question_id must equal the server-issued candidate_id")
            return {"saved": False, "phase": "structural", "validation": structural, "payload": payload}
        # The key points must be evidenced in the selected bank reference, not merely in the model's explanation.
        from question_validation import normalize_text
        source = normalize_text(payload.get("source_reference"))
        if any(normalize_text(point) not in source for point in payload.get("key_points", [])):
            structural["valid"] = False
            structural["validation_status"] = "rejected_regenerate_or_review"
            structural["errors"].append("every key_point must be supported by the selected source_reference")
            return {"saved": False, "phase": "structural", "validation": structural, "payload": payload}
        try:
            semantic = self.provider.semantic_review(payload, reference_items)
            flags = [semantic[name] for name in (
                "concept_aligned", "unambiguous", "answer_supported", "difficulty_appropriate"
            )]
            semantic_status = "checks_passed_human_review_required" if all(flags) else "flagged_human_review_required"
        except Exception as exc:
            semantic = {"error": f"{type(exc).__name__}: {str(exc)[:220]}", "reviewed": False}
            semantic_status = "semantic_check_unavailable_human_review_required"
        structural.update({
            "validation_status": semantic_status,
            "semantic_review": semantic,
            "approval_status": "pending_teacher_review",
            "requires_human_review": True,
        })
        self.store.add_pending(candidate_id, payload, structural)
        return {"saved": True, "candidate_id": candidate_id, "payload": payload, "validation": structural}


def approve_candidate(store, candidate_id, reviewer, question_bank, metadata_path, notes=""):
    """Revalidate, persist reviewer-approved metadata, then resolve the pending queue record."""
    candidate = store.get(candidate_id)
    if not candidate or candidate["status"] != "pending_teacher_review":
        raise ValueError("Candidate is missing or no longer pending teacher review")
    payload = candidate["payload"]
    concepts = {item["concept"] for item in question_bank.questions()}
    refs = {}
    for item in question_bank.questions():
        refs.setdefault(item["concept"], []).append(item["correct_answer"])
    result = validate_generated_payload(
        payload, question_bank.questions(), known_concepts=concepts, reference_answers=refs
    )
    from question_validation import normalize_text
    reference_text = normalize_text(payload.get("source_reference"))
    if any(normalize_text(point) not in reference_text for point in payload.get("key_points", [])):
        result["valid"] = False
        result["errors"].append("every key_point must be supported by the selected source_reference")
    if not result["valid"]:
        raise ValueError("Candidate failed revalidation: " + "; ".join(result["errors"]))
    reviewer = str(reviewer or "").strip()
    if not reviewer:
        raise ValueError("Teacher name is required to approve a generated question")
    path = Path(metadata_path)
    columns = [
        "question_id", "concept", "question", "question_type", "answer_options", "correct_option",
        "correct_answer", "rubric", "difficulty", "difficulty_reviewed", "activity_type", "source",
        "reviewer", "reviewed_at",
    ]
    if path.exists():
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        if set(frame.columns) != set(columns):
            raise ValueError("Reviewed question metadata has an unexpected schema; refusing to append")
        frame = frame[columns]
    else:
        frame = pd.DataFrame(columns=columns)
    if payload["question_id"] in set(frame.question_id.astype(str)):
        raise ValueError("question_id already exists in reviewed question metadata")
    options = payload["answer_options"]
    row = {
        "question_id": payload["question_id"], "concept": payload["concept"], "question": payload["question"],
        "question_type": payload["question_type"], "answer_options": json.dumps(options, ensure_ascii=False) if options else "",
        "correct_option": payload.get("correct_option") or "", "correct_answer": payload["correct_answer"],
        "rubric": payload["rubric"], "difficulty": payload["difficulty"], "difficulty_reviewed": "true",
        "activity_type": "practice", "source": "generated_bedrock", "reviewer": reviewer,
        "reviewed_at": datetime.now(timezone.utc).date().isoformat(),
    }
    updated = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)[columns]
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f"{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        updated.to_csv(temp_name, index=False, encoding="utf-8")
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    store.resolve(candidate_id, "approved", reviewer, notes or "Teacher approved and checked the question content.")
    return row


def build_question_generation_service(question_bank, store):
    enabled = os.environ.get("ADAPTIVE_TUTOR_ENABLE_BEDROCK_QUESTION_GENERATION", "false").strip().lower()
    if enabled not in {"1", "true", "yes"}:
        return None
    model_id = os.environ.get("ADAPTIVE_TUTOR_BEDROCK_MODEL_ID", "").strip()
    if not model_id:
        raise ValueError("Set ADAPTIVE_TUTOR_BEDROCK_MODEL_ID to enable draft generation")
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    import boto3

    client = boto3.client("bedrock-runtime", region_name=region) if region else boto3.client("bedrock-runtime")
    return QuestionGenerationService(BedrockQuestionProvider(client, model_id), store, question_bank)
