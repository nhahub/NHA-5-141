
from __future__ import annotations

from typing import Any


def resolve_assessments(
    local_prediction: dict[str, Any],
    gemini_result: dict[str, Any],
) -> dict[str, Any]:
    """
    Shadow-mode comparison between Local ML and Gemini.

    This function never changes the Local ML prediction
    and never establishes learner mastery.
    """

    local_status = str(
        local_prediction.get("pipeline_status", "")
    )

    local_correctness = str(
        local_prediction.get("correctness_label", "")
    )

    local_misconception = str(
        local_prediction.get("misconception_id", "")
    )

    gemini_available = (
        gemini_result.get("available") is True
        and gemini_result.get("status") == "completed"
    )

    gemini_correctness = str(
        gemini_result.get("correctness", "")
    )

    gemini_ids = gemini_result.get(
        "misconception_ids", []
    )

    if not isinstance(gemini_ids, list):
        gemini_ids = []

    gemini_ids = [
        str(item)
        for item in gemini_ids
        if isinstance(item, str) and item.strip()
    ]

    evidence = gemini_result.get("evidence", [])

    if not isinstance(evidence, list):
        evidence = []

    confidence = gemini_result.get("confidence", 0.0)

    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.0

    confidence = max(0.0, min(1.0, confidence))

    if not gemini_available:
        comparison_status = "gemini_unavailable"
        agreement = "not_comparable"
        reason = "Gemini was unavailable. Local ML remains authoritative."

    elif local_misconception and gemini_ids:
        if local_misconception in gemini_ids:
            comparison_status = "misconception_agreement"
            agreement = "agreement"
            reason = (
                "Local ML and Gemini identified the same "
                "misconception candidate."
            )
        else:
            comparison_status = "misconception_conflict"
            agreement = "disagreement"
            reason = (
                "Local ML and Gemini returned different "
                "misconception candidates."
            )

    elif local_misconception and not gemini_ids:
        comparison_status = "local_only_diagnosis"
        agreement = "incomplete"
        reason = (
            "Local ML diagnosed a misconception, but Gemini "
            "did not confirm a specific misconception."
        )

    elif not local_misconception and gemini_ids:
        comparison_status = "gemini_only_candidate"
        agreement = "disagreement"
        reason = (
            "Gemini suggested a misconception that Local ML "
            "did not diagnose. It is not accepted."
        )

    else:
        comparison_status = "no_specific_diagnosis"
        agreement = "no_diagnosis"
        reason = (
            "Neither system returned a specific misconception."
        )

    if gemini_available and local_correctness:
        correctness_agreement = (
            "agreement"
            if local_correctness == gemini_correctness
            else "disagreement"
        )
    else:
        correctness_agreement = "not_comparable"

    return {
        "mode": "shadow",
        "comparison_status": comparison_status,
        "agreement": agreement,
        "correctness_agreement": correctness_agreement,
        "local_pipeline_status": local_status,
        "local_correctness": local_correctness,
        "local_misconception_id": local_misconception,
        "gemini_available": gemini_available,
        "gemini_correctness": gemini_correctness,
        "gemini_misconception_ids": gemini_ids,
        "gemini_evidence": evidence,
        "gemini_confidence": confidence,
        "gemini_recommended_action": str(
            gemini_result.get("recommended_action", "")
        ),
        "fusion_decision": "local_ml_unchanged",
        "fusion_reason": reason,
        "mastery_status": "not_established",
    }
