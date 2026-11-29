import json
import re

STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are",
    "was", "were", "has", "have", "had", "its", "into", "their",
    "they", "them", "then", "than", "when", "what", "which",
    "about", "because", "while", "where", "how", "can", "could",
    "would", "should", "will", "also", "not", "but"
}

ALIASES = {
    "gradient descent": [
        "iteratively updates parameters",
        "updates weights",
        "adjusts weights",
        "minimizes the loss",
        "reduces the loss"
    ],
    "learning rate": [
        "step size",
        "size of each update",
        "update step"
    ],
    "overfitting": [
        "memorizes the training data",
        "memorizes training examples",
        "poor generalization",
        "performs poorly on unseen data"
    ],
    "underfitting": [
        "fails to learn the pattern",
        "model is too simple",
        "poor performance on training data"
    ],
    "training set": [
        "used to train the model",
        "used for learning",
        "data used during training"
    ],
    "validation set": [
        "used to tune hyperparameters",
        "used for model selection",
        "used to validate the model"
    ],
    "test set": [
        "evaluates final performance",
        "used for final evaluation",
        "unseen data for evaluation"
    ],
    "regression": [
        "predicts continuous values",
        "predicts numerical values"
    ],
    "classification": [
        "predicts categories",
        "predicts class labels",
        "assigns a class"
    ]
}

def _tokens(value):
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9_]*", str(value).lower())
    return {w for w in words if len(w) > 2 and w not in STOP_WORDS}

def _parse_key_points(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except Exception:
            return []
    if not isinstance(value, (list, tuple)):
        return []
    result = []
    for item in value:
        if isinstance(item, str) and item.strip():
            result.append(item.strip())
        elif isinstance(item, dict):
            text = item.get("text") or item.get("key_point") or item.get("description")
            if isinstance(text, str) and text.strip():
                result.append(text.strip())
    return result

def _aliases_for(point):
    point_lower = point.lower()
    extra = []
    for key, phrases in ALIASES.items():
        if key in point_lower:
            extra.extend(phrases)
    return extra

def _measure_answer(answer, key_points):
    answer_text = str(answer or "").strip().lower()
    answer_tokens = _tokens(answer_text)
    point_results = []
    supported = 0

    for index, point in enumerate(key_points):
        point_tokens = _tokens(point)
        matched = sorted(point_tokens & answer_tokens)
        alias_matches = [
            phrase for phrase in _aliases_for(point)
            if phrase.lower() in answer_text
        ]

        denominator = max(1, len(point_tokens))
        lexical_ratio = len(matched) / denominator
        is_supported = lexical_ratio >= 0.5 or bool(alias_matches)

        status = "supported" if is_supported else (
            "partial" if matched else "not_detected"
        )
        if is_supported:
            supported += 1

        point_results.append({
            "point_index": index,
            "key_point": point,
            "status": status,
            "matched_terms": matched,
            "matched_alias_phrases": alias_matches,
            "surface_evidence_detected": is_supported
        })

    total = len(key_points)
    ratio = supported / total if total else 0.0
    return {
        "answer_token_count": len(answer_tokens),
        "supported_key_points": supported,
        "total_key_points": total,
        "surface_coverage_ratio": round(ratio, 4),
        "point_results": point_results
    }

def assess_follow_up(question_record, initial_answer, follow_up_answer):
    raw_points = question_record.get("expected_key_points", [])
    key_points = _parse_key_points(raw_points)

    if not key_points:
        return {
            "assessment_status": "inconclusive",
            "assessment_method": "lexical_rule_based_evidence_v0_2",
            "reason": "missing_or_invalid_key_points",
            "mastery_status": "not_established",
            "review_status": "pending_human_review"
        }

    initial = _measure_answer(initial_answer, key_points)
    follow_up = _measure_answer(follow_up_answer, key_points)

    if initial["answer_token_count"] < 5 or follow_up["answer_token_count"] < 5:
        return {
            "assessment_status": "inconclusive",
            "assessment_method": "lexical_rule_based_evidence_v0_2",
            "reason": "insufficient_answer_text",
            "initial_assessment": initial,
            "follow_up_assessment": follow_up,
            "mastery_status": "not_established",
            "review_status": "pending_human_review"
        }

    delta = (
        follow_up["supported_key_points"]
        - initial["supported_key_points"]
    )

    comparison = (
        "improved_surface_coverage" if delta > 0 else
        "reduced_surface_coverage" if delta < 0 else
        "no_measurable_surface_change"
    )

    return {
        "assessment_status": "completed_surface_only",
        "assessment_method": "lexical_rule_based_evidence_v0_2",
        "initial_assessment": initial,
        "follow_up_assessment": follow_up,
        "supported_key_points_delta": delta,
        "comparison": comparison,
        "surface_coverage_ratio": follow_up["surface_coverage_ratio"],
        "limitations": [
            "Lexical and phrase matching does not establish semantic understanding.",
            "Valid synonyms and alternative explanations may be missed.",
            "Repeating keywords may increase coverage without proving understanding.",
            "Human instructor review is required."
        ],
        "semantic_understanding": "not_assessed",
        "mastery_status": "not_established",
        "review_status": "pending_human_review"
    }
