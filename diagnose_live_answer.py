#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Read-only stage-by-stage diagnosis for one live Adaptive Tutor answer.

Loads the project's existing model bundles and reports the exact score/decision
at each pipeline stage. Does not modify bundles, thresholds, datasets, or API DB.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

DEFAULT_ANSWER = (
    "Reducing the learning rate decreases the number of training epochs, while "
    "reducing epochs makes each gradient descent step smaller and prevents "
    "overshooting the minimum."
)


def rank_scores(classes: Any, scores: Any, top_n: int = 5) -> list[dict[str, Any]]:
    values = np.asarray(scores, dtype=float).reshape(-1)
    labels = [str(x) for x in classes]
    order = np.argsort(values)[::-1][:top_n]
    return [
        {"label": labels[int(i)], "score": float(values[int(i)])}
        for i in order
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--question-id", default="GD_01_Q019")
    parser.add_argument("--answer", default=DEFAULT_ANSWER)
    parser.add_argument("--question-text", default="", help="Override if question_id is not present in questions.csv")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    root = args.root.resolve()
    backend_core = root / "backend" / "core"
    if not backend_core.is_dir():
        raise SystemExit(f"Backend core folder not found: {backend_core}")
    sys.path.insert(0, str(backend_core))

    try:
        import integrated_inference_candidate as base
        import adaptive_feedback_engine_candidate_v0_3_1 as feedback_core
    except Exception as exc:
        raise SystemExit(f"Could not import the project's inference modules: {type(exc).__name__}: {exc}")

    if sklearn.__version__ != base.EXPECTED_SKLEARN_VERSION:
        raise SystemExit(
            f"scikit-learn version mismatch: runtime={sklearn.__version__}, "
            f"expected={base.EXPECTED_SKLEARN_VERSION}. Activate the project's .venv."
        )

    paths = {
        "correctness": root / "artifacts/baseline_v0_3_0_20261117_171517/correctness_baseline.joblib",
        "misconception": root / "artifacts/baseline_v0_3_0_20261117_171517/misconception_baseline.joblib",
        "diagnosis_gate": root / "artifacts/diagnosis_gate_candidate_v0_3_0_20261117_190356/diagnosis_gate_candidate.joblib",
        "open_set_report": root / "artifacts/misconception_open_set_abstention_v0_3_0_20261117_213856/misconception_open_set_abstention_report.json",
        "questions": root / "data/processed/questions.csv",
    }
    missing = [f"{name}: {path}" for name, path in paths.items() if not path.is_file()]
    if missing:
        raise SystemExit("Missing required project files:\n" + "\n".join(missing))

    question_text = args.question_text.strip()
    questions = pd.read_csv(paths["questions"], dtype=str, keep_default_na=False)
    matched = questions[questions["question_id"].astype(str).eq(args.question_id)]
    if not question_text:
        if len(matched) != 1:
            raise SystemExit(
                f"Expected exactly one row for {args.question_id} in questions.csv, found {len(matched)}. "
                "Pass --question-text with the exact question displayed in React."
            )
        question_text = str(matched.iloc[0]["question_text"]).strip()
        concept_id = str(matched.iloc[0]["concept_id"]).strip()
    else:
        concept_id = str(matched.iloc[0]["concept_id"]).strip() if len(matched) == 1 else "GD_01"

    answer = args.answer.strip()
    if not question_text or not answer:
        raise SystemExit("Question text and answer must be non-empty")

    cb = base.load_bundle(paths["correctness"], "correctness bundle")
    mb = base.load_bundle(paths["misconception"], "misconception bundle")
    gb = base.load_bundle(paths["diagnosis_gate"], "Diagnosis Gate bundle")
    engine = base.AdaptiveTutorInference(cb, mb, gb)
    open_threshold, _ = feedback_core.read_open_set_threshold(paths["open_set_report"], paths["misconception"])

    # Stage 1: correctness model.
    c_probs = np.asarray(engine.correctness_model.predict_proba([answer]), dtype=float)[0]
    correctness_top = rank_scores(engine.correctness_classes, c_probs, args.top_k)
    correctness_label = correctness_top[0]["label"]
    correctness_eligible = correctness_label in base.ELIGIBLE_CORRECTNESS

    report: dict[str, Any] = {
        "status": "PASS",
        "task": "read_only_live_answer_stage_diagnostic",
        "runtime": {"python": sys.version.split()[0], "scikit_learn": sklearn.__version__},
        "question": {
            "question_id": args.question_id,
            "concept_id": concept_id,
            "question_text": question_text,
        },
        "student_answer": answer,
        "thresholds": {
            "diagnosis_gate": float(engine.threshold),
            "misconception_open_set": float(open_threshold),
            "misconception_score_note": "Raw row-normalized predict_proba ranking score; not independently calibrated.",
        },
        "stage_1_correctness": {
            "top_predictions": correctness_top,
            "predicted_label": correctness_label,
            "eligible_for_diagnosis_gate": bool(correctness_eligible),
        },
    }

    if not correctness_eligible:
        report["stage_2_diagnosis_gate"] = {"decision": "not_run", "reason": f"correctness router stopped at {correctness_label}"}
        report["stage_3_misconception"] = {"decision": "not_run"}
        report["final_pipeline_status"] = {
            "correct": "no_misconception_for_correct_answer",
            "insufficient_evidence": "abstained_insufficient_evidence",
            "off_topic": "off_topic",
        }.get(correctness_label, "not_run")
    else:
        gate_text = f"Question: {question_text}\nStudent answer: {answer}"
        g_probs = np.asarray(engine.gate_model.predict_proba([gate_text]), dtype=float)[0]
        gate_scores = rank_scores(engine.gate_classes, g_probs, len(engine.gate_classes))
        positive_idx = engine.gate_classes.index(engine.positive_label)
        gate_score = float(g_probs[positive_idx])
        gate_accepted = gate_score >= engine.threshold
        report["stage_2_diagnosis_gate"] = {
            "scores": gate_scores,
            "diagnosed_single_score": gate_score,
            "threshold": float(engine.threshold),
            "decision": "accept" if gate_accepted else "abstain",
            "margin_above_threshold": float(gate_score - engine.threshold),
        }

        # Diagnostic only: score the 12-way model even if the Gate abstains.
        # This counterfactual score is never used to change the actual decision.
        m_probs = np.asarray(engine.misconception_model.predict_proba([answer]), dtype=float)[0]
        row_sum = float(m_probs.sum())
        if not np.isfinite(row_sum) or row_sum <= 0:
            raise ValueError("Misconception model returned invalid scores")
        m_probs = m_probs / row_sum
        m_top = rank_scores(engine.misconception_classes, m_probs, args.top_k)
        m_score = float(m_top[0]["score"])
        m_candidate = str(m_top[0]["label"])
        m_above_threshold = m_score >= open_threshold
        expected_prefix = base.CONCEPT_PREFIX.get(concept_id, "")
        prefix_match = bool(expected_prefix and m_candidate.startswith(expected_prefix))
        report["stage_3_misconception"] = {
            "top_predictions_counterfactual_even_if_gate_abstains": m_top,
            "top_candidate": m_candidate,
            "top_score": m_score,
            "open_set_threshold": float(open_threshold),
            "above_open_set_threshold": bool(m_above_threshold),
            "concept_prefix_match": prefix_match,
            "note": "Counterfactual diagnostic only when Gate abstains; it is not an approved diagnosis.",
        }

        if not gate_accepted:
            final_status = "abstained_by_diagnosis_gate"
        elif not m_above_threshold:
            final_status = "abstained_by_misconception_confidence"
        elif not prefix_match:
            final_status = "abstained_concept_mismatch"
        else:
            final_status = "diagnosed"
        report["final_pipeline_status"] = final_status

    report["interpretation"] = {
        "likely_expected_taxonomy_for_this_answer": "GD_M03_LR_EPOCHS_CONFUSION",
        "why": "The answer reverses the roles of learning rate and number of epochs: learning rate controls update step size, while epochs count passes over the training data.",
        "this_is_a_human_conceptual_reading_not_the_model_prediction": True,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
