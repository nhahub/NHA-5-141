import json
import re
from typing import Any


STOP_WORDS = {
    "the", "a", "an", "and", "or", "but", "for", "to", "of", "in",
    "on", "at", "by", "with", "from", "as", "is", "are", "was",
    "were", "be", "been", "being", "it", "this", "that", "these",
    "those", "should", "would", "could", "can", "will", "not",
    "than", "then", "them", "their", "they", "its", "into", "while",
    "using", "how", "what", "when", "which", "both", "each",
    "one", "two", "more", "less", "same", "other", "such",
    "student", "answer", "explanation", "explain"
}

MIN_ANSWER_TOKENS = 5
POINT_COVERAGE_THRESHOLD = 0.50
MIN_MATCHED_TERMS = 2


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9_]*", str(text).lower())
    return {
        word for word in words
        if len(word) >= 3 and word not in STOP_WORDS
    }


def _parse_key_points(raw: Any) -> list[str]:
    if isinstance(raw, list):
        points = raw
    elif isinstance(raw, str):
        points = json.loads(raw)
    else:
        raise ValueError("expected_key_points must be a JSON list or list value")

    if not isinstance(points, list):
        raise ValueError("expected_key_points must contain a list")

    cleaned = [str(point).strip() for point in points if str(point).strip()]
    if not cleaned:
        raise ValueError("No usable expected key points were found")

    return cleaned


def _measure_answer(answer: str, key_points: list[str]) -> dict[str, Any]:
    answer_terms = _tokens(answer)
    point_results = []
    supported_count = 0

    for index, point in enumerate(key_points):
        point_terms = _tokens(point)
        matched = sorted(point_terms.intersection(answer_terms))

        if not point_terms:
            coverage = 0.0
            supported = False
        else:
            coverage = len(matched) / len(point_terms)
            required_matches = min(MIN_MATCHED_TERMS, len(point_terms))
            supported = (
                coverage >= POINT_COVERAGE_THRESHOLD
                and len(matched) >= required_matches
            )

        if supported:
            supported_count += 1

        point_results.append({
            "point_index": index,
            "matched_terms": matched,
            "matched_term_count": len(matched),
            "total_content_terms": len(point_terms),
            "surface_coverage": round(coverage, 4),
            "surface_evidence_detected": supported,
        })

    return {
        "answer_token_count": len(answer_terms),
        "supported_key_points": supported_count,
        "total_key_points": len(key_points),
        "surface_coverage_ratio": round(
            supported_count / len(key_points), 4
        ),
        "point_results": point_results,
    }


def assess_follow_up(
    question_record: dict[str, Any],
    initial_answer: str,
    follow_up_answer: str,
) -> dict[str, Any]:
    """
    Conservative lexical comparison of two student answers.

    This measures surface overlap with expected key-point terminology.
    It does not establish semantic correctness, learning, or mastery.
    """
    try:
        key_points = _parse_key_points(
            question_record.get("expected_key_points", "")
        )
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        return {
            "assessment_status": "inconclusive",
            "reason": f"invalid_key_points: {exc}",
            "assessment_method": "lexical_key_point_overlap",
            "mastery_status": "not_established",
            "semantic_understanding": "not_assessed",
        }

    initial_answer = str(initial_answer or "").strip()
    follow_up_answer = str(follow_up_answer or "").strip()

    if (
        len(_tokens(initial_answer)) < MIN_ANSWER_TOKENS
        or len(_tokens(follow_up_answer)) < MIN_ANSWER_TOKENS
    ):
        return {
            "assessment_status": "inconclusive",
            "reason": "one_or_both_answers_have_insufficient_text",
            "assessment_method": "lexical_key_point_overlap",
            "mastery_status": "not_established",
            "semantic_understanding": "not_assessed",
        }

    initial = _measure_answer(initial_answer, key_points)
    follow_up = _measure_answer(follow_up_answer, key_points)

    delta = (
        follow_up["supported_key_points"]
        - initial["supported_key_points"]
    )

    if delta > 0:
        comparison = "improved_surface_coverage"
    elif delta < 0:
        comparison = "reduced_surface_coverage"
    else:
        comparison = "no_measurable_surface_change"

    return {
        "assessment_status": "completed_surface_only",
        "assessment_method": "lexical_key_point_overlap",
        "comparison": comparison,
        "supported_key_points_delta": delta,
        "initial_assessment": initial,
        "follow_up_assessment": follow_up,
        "limitations": [
            "Lexical overlap is not semantic understanding.",
            "Synonyms and valid alternative explanations may be missed.",
            "Keyword repetition may increase coverage without proving understanding.",
            "Human instructor review is still required."
        ],
        "semantic_understanding": "not_assessed",
        "mastery_status": "not_established",
        "review_status": "pending_human_review",
    }
