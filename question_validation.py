"""Deterministic quality gates for candidate and reviewed question-bank content.

These checks validate structure and internal consistency; they do not prove
pedagogical correctness. New/generated content still requires human approval.
"""
import json
import math
import re
from difflib import SequenceMatcher


def normalize_text(value):
    if value is None or value.__class__.__name__ in {"NAType", "NaTType"}:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return " ".join(re.findall(r"\w+", str(value).casefold(), flags=re.UNICODE))


def validate_question(
    item,
    existing_questions=None,
    *,
    known_concepts=None,
    require_difficulty=False,
    require_rubric=False,
    reference_answers=None,
    generated=False,
):
    """Return actionable validation errors for one question-bank record."""
    if not isinstance(item, dict):
        return ["question must be an object"]
    errors = []
    question_id = str(item.get("question_id", "")).strip()
    concept = str(item.get("concept", "")).strip()
    prompt = " ".join(str(item.get("question", "")).split())
    answer = " ".join(str(item.get("correct_answer", "")).split())
    rubric = " ".join(str(item.get("rubric", "")).split())
    question_type = str(item.get("question_type", "written")).strip().casefold()
    options = item.get("answer_options") or []
    correct_option = str(item.get("correct_option") or "").strip().upper()

    if not question_id:
        errors.append("question_id is required")
    if not concept:
        errors.append("concept is required")
    elif known_concepts is not None and concept not in set(known_concepts):
        errors.append(f"concept must match a known concept identifier: {concept}")
    if not prompt:
        errors.append("question text is required")
    if not answer:
        errors.append("correct_answer is required")
    content_to_scan = " ".join([prompt, answer, rubric, " ".join(map(str, options))])
    if content_to_scan and re.search(
        r"\[(?:insert|add|placeholder|topic|concept)[^\]]*\]|\b(?:TODO|TBD|insert here|replace me)\b",
        content_to_scan, re.I,
    ):
        errors.append("question content contains an unresolved placeholder")
    if question_type not in {"written", "mcq"}:
        errors.append("question_type must be written or mcq")

    if question_type == "mcq":
        if not isinstance(options, list) or not 2 <= len(options) <= 6:
            errors.append("MCQ must contain between 2 and 6 options")
            options = []
        cleaned = [" ".join(str(option).split()) for option in options]
        if any(not option for option in cleaned):
            errors.append("MCQ options must not be empty")
        normalized = [normalize_text(option) for option in cleaned]
        if len(set(normalized)) != len(normalized):
            errors.append("MCQ options must be distinct after normalization")
        keys = [chr(ord("A") + index) for index in range(len(cleaned))]
        if correct_option not in keys:
            errors.append(f"correct_option must be one of {keys}")
        elif normalize_text(answer) != normalize_text(cleaned[keys.index(correct_option)]):
            errors.append("correct_answer must match the selected correct_option text")
        if item.get("correct_options") is not None:
            declared = item.get("correct_options")
            if not isinstance(declared, list) or declared != [correct_option]:
                errors.append("MCQ must declare exactly one intended correct option")
    elif question_type == "written":
        if options or correct_option:
            errors.append("written questions must not contain MCQ options or a correct_option")
        if require_rubric and not rubric:
            errors.append("written question requires a complete grading rubric")
        key_points = item.get("key_points", [])
        if require_rubric:
            if not isinstance(key_points, list) or len(key_points) < 2 or any(not str(x).strip() for x in key_points):
                errors.append("written question requires at least two explicit key_points")
            elif any(normalize_text(point) not in normalize_text(rubric) for point in key_points):
                errors.append("written rubric must cover every required key_point")

    if require_difficulty:
        difficulty = item.get("difficulty")
        if isinstance(difficulty, bool) or not isinstance(difficulty, int) or difficulty not in range(1, 6):
            errors.append("difficulty must be an integer from 1 to 5")
    elif item.get("difficulty") not in (None, ""):
        difficulty = item.get("difficulty")
        if isinstance(difficulty, bool) or not isinstance(difficulty, int) or difficulty not in range(1, 6):
            errors.append("difficulty must be an integer from 1 to 5")

    if reference_answers is not None:
        reference = " ".join(str(item.get("source_reference", "")).split())
        allowed = reference_answers.get(concept, [])
        if not reference or normalize_text(reference) not in {normalize_text(x) for x in allowed}:
            errors.append("source_reference must match an existing reference answer for the selected concept")
        elif normalize_text(answer) != normalize_text(reference):
            errors.append("correct_answer must match the selected source_reference; unsupported paraphrases are not accepted")

    if generated:
        if not prompt.endswith("?"):
            errors.append("generated question must contain a clear interrogative prompt ending in '?'")
        content_words = [word for word in normalize_text(prompt).split() if len(word) > 2]
        if len(content_words) < 3:
            errors.append("generated question is underspecified; add enough context to identify one task")
        if question_type == "written" and len(normalize_text(answer).split()) < 4:
            errors.append("written expected answer is too short to define a supported target response")
        if question_type == "written" and require_rubric and len(normalize_text(rubric).split()) < 8:
            errors.append("written grading rubric is too brief to cover the expected concepts")
        if re.search(r"\b(?:it|this|that|they)\b", prompt.casefold()) and len(content_words) < 5:
            errors.append("generated question may be ambiguous; resolve pronouns or add their context")

    if existing_questions:
        current = normalize_text(prompt)
        for other in existing_questions:
            if str(other.get("question_id", "")) == question_id:
                continue
            if current and current == normalize_text(other.get("question", "")):
                errors.append(
                    f"question duplicates prompt for question_id {other.get('question_id', 'unknown')}"
                )
                break
            if current and SequenceMatcher(None, current, normalize_text(other.get("question", ""))).ratio() >= 0.94:
                errors.append(
                    f"question is near-duplicate of question_id {other.get('question_id', 'unknown')}"
                )
                break

    return errors


def validate_generated_payload(
    payload,
    existing_questions=None,
    *,
    known_concepts=None,
    reference_answers=None,
):
    """Validate a generated question or a list of questions before teacher review."""
    if isinstance(payload, str):
        raw = payload.strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I)
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            return {"valid": False, "errors": [f"generated payload is not valid JSON: {exc.msg}"]}
    if isinstance(payload, dict):
        items = [payload]
    elif isinstance(payload, list):
        items = payload
    else:
        return {"valid": False, "errors": ["generated payload must be an object or list of objects"]}

    if not items or not all(isinstance(item, dict) for item in items):
        return {"valid": False, "errors": ["generated payload must contain question objects"]}

    errors = []
    seen_ids, seen_prompts = set(), set()
    for index, item in enumerate(items):
        prefix = f"item {index + 1}: "
        required = {
            "question_id", "concept", "question", "correct_answer", "rubric",
            "question_type", "answer_options", "correct_option", "difficulty",
            "key_points", "source_reference",
        }
        missing = required - set(item)
        extra = set(item) - required
        errors.extend(prefix + f"missing required field {field}" for field in sorted(missing))
        errors.extend(prefix + f"unsupported field {field}" for field in sorted(extra))
        string_fields = ("question_id", "concept", "question", "correct_answer", "rubric", "question_type", "source_reference")
        for field in string_fields:
            if field in item and not isinstance(item[field], str):
                errors.append(prefix + f"{field} must be a string")
        if "answer_options" in item and (
            not isinstance(item["answer_options"], list)
            or any(not isinstance(option, str) for option in item["answer_options"])
        ):
            errors.append(prefix + "answer_options must be a list of strings")
        if "key_points" in item and (
            not isinstance(item["key_points"], list)
            or any(not isinstance(point, str) for point in item["key_points"])
        ):
            errors.append(prefix + "key_points must be a list of strings")
        if item.get("correct_option") is not None and not isinstance(item.get("correct_option"), str):
            errors.append(prefix + "correct_option must be a string or null")
        errors.extend(prefix + error for error in validate_question(
            item,
            existing_questions,
            known_concepts=known_concepts,
            require_difficulty=True,
            require_rubric=True,
            reference_answers=reference_answers,
            generated=True,
        ))
        qid_value = item.get("question_id", "")
        qid = str(qid_value).strip() if isinstance(qid_value, str) else ""
        prompt = normalize_text(item.get("question", ""))
        if qid and qid in seen_ids:
            errors.append(prefix + f"duplicate question_id {qid}")
        if prompt and prompt in seen_prompts:
            errors.append(prefix + "duplicate prompt within generated batch")
        if qid:
            seen_ids.add(qid)
        if prompt:
            seen_prompts.add(prompt)

    return {
        "valid": not errors,
        "errors": errors,
        "validation_status": "valid_pending_teacher_review" if not errors else "rejected_regenerate_or_review",
        "requires_human_review": True,
        "approval_status": "pending_teacher_review",
    }
