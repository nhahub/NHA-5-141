#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate the Adaptive Tutor pipeline with BOTH abstention stages.

Read-only: uses the existing correctness model, calibrated Diagnosis Gate,
12-class misconception model, and a threshold selected previously on the
open-set VALIDATION split. This script does not train models or select a
threshold. Labels are attached only after inference for scoring.

The existing test split has already been inspected in prior analyses, so all
reported test metrics remain exploratory, not a fresh blind final evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

EXPECTED_SKLEARN_VERSION = "1.9.1"
TEST_SPLIT = "test_unseen_questions"
ELIGIBLE_CORRECTNESS = {"incorrect", "partially_correct"}
DIAGNOSED = "diagnosed_single"
UNCLASSIFIED = "unclassified_error"
ABSTAIN_PREDICTION = "__ABSTAIN__"
EXPECTED_CORRECTNESS_CLASSES = [
    "correct",
    "partially_correct",
    "incorrect",
    "insufficient_evidence",
    "off_topic",
]
EXPECTED_MISCONCEPTION_CLASSES = [
    "GD_M01_HIGH_LR_ALWAYS_BETTER",
    "GD_M02_GRADIENT_DIRECTION_CONFUSION",
    "GD_M03_LR_EPOCHS_CONFUSION",
    "OG_M01_TRAIN_SCORE_GUARANTEES_GENERALIZATION",
    "OG_M02_COMPLEXITY_ALWAYS_BETTER",
    "OG_M03_OVERFIT_UNDERFIT_REVERSED",
    "RC_M01_TARGET_TYPE_REVERSAL",
    "RC_M02_LOGISTIC_NAME_CONFUSION",
    "RC_M03_FIXED_THRESHOLD_ALWAYS_OPTIMAL",
    "TV_M01_VALIDATION_FITS_WEIGHTS",
    "TV_M02_TEST_SET_TUNING",
    "TV_M03_SPLITS_INTERCHANGEABLE",
]
REQUIRED_MASTER = {
    "response_id", "question_id", "concept_id", "student_answer",
    "correctness_label", "primary_misconception_id", "split",
    "response_origin", "review_status",
}
REQUIRED_QUESTIONS = {"question_id", "concept_id", "question_text"}
REQUIRED_DIAGNOSIS = {
    "response_id", "question_id", "concept_id", "student_answer",
    "correctness_label", "diagnosis_status", "primary_misconception_id", "split",
}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")


def read_csv(path: Path, label: str) -> pd.DataFrame:
    require_file(path, label)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if frame.empty:
        raise ValueError(f"{label} is empty: {path}")
    return frame


def require_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{label} missing required columns: {sorted(missing)}")


def metric_block(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict[str, Any]:
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("Metric inputs must have equal, non-zero lengths")
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0,
        ),
        "confusion_matrix_labels": labels,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def make_prediction_input(test: pd.DataFrame) -> pd.DataFrame:
    # Deliberately pass no target, provenance, split, or annotation fields.
    return test[[
        "response_id", "question_id", "concept_id", "question_text", "student_answer",
    ]].copy()


def load_and_validate_data(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    proc = root / "data" / "processed"
    master = read_csv(proc / "responses_master.csv", "responses_master.csv")
    questions = read_csv(proc / "questions.csv", "questions.csv")
    diagnosis = read_csv(proc / "misconception_diagnosis.csv", "misconception_diagnosis.csv")

    require_columns(master, REQUIRED_MASTER, "responses_master.csv")
    require_columns(questions, REQUIRED_QUESTIONS, "questions.csv")
    require_columns(diagnosis, REQUIRED_DIAGNOSIS, "misconception_diagnosis.csv")

    for frame, label, id_col in [
        (master, "responses_master.csv", "response_id"),
        (questions, "questions.csv", "question_id"),
        (diagnosis, "misconception_diagnosis.csv", "response_id"),
    ]:
        if frame[id_col].astype(str).str.strip().eq("").any():
            raise ValueError(f"{label} contains blank {id_col}")
        if frame[id_col].duplicated().any():
            raise ValueError(f"{label} contains duplicate {id_col}")

    if set(master["response_origin"]) != {"synthetic_procedural"}:
        raise ValueError("Unexpected response_origin values in responses_master.csv")
    review_status_counts = {str(k): int(v) for k, v in master["review_status"].value_counts().items()}

    question_map = questions[["question_id", "concept_id", "question_text"]].copy()
    merged = master.merge(
        question_map,
        on="question_id",
        how="left",
        suffixes=("", "_question"),
        validate="many_to_one",
    )
    if merged["question_text"].eq("").any() or merged["question_text"].isna().any():
        raise ValueError("Some response rows have missing question_text")
    if not (merged["concept_id"].astype(str) == merged["concept_id_question"].astype(str)).all():
        raise ValueError("responses_master concept_id does not match questions.csv")
    merged = merged.drop(columns=["concept_id_question"])

    # The diagnosis table is an independently stored target table for the
    # 2-class Gate and contains only incorrect/partially-correct responses.
    master_ids = set(master["response_id"].astype(str))
    unknown_diag_ids = set(diagnosis["response_id"].astype(str)) - master_ids
    if unknown_diag_ids:
        raise ValueError(f"Diagnosis table contains {len(unknown_diag_ids)} IDs absent from master")
    meta = master.set_index("response_id")
    diag_meta = diagnosis.set_index("response_id")
    aligned = diag_meta.index.to_series().map(meta["split"])
    if not (aligned.astype(str).to_numpy() == diag_meta["split"].astype(str).to_numpy()).all():
        raise ValueError("Diagnosis split assignments do not match responses_master.csv")
    for col in ["question_id", "concept_id", "student_answer", "correctness_label", "primary_misconception_id"]:
        left = diag_meta[col].astype(str)
        right = meta.loc[diag_meta.index, col].astype(str)
        if not (left.to_numpy() == right.to_numpy()).all():
            raise ValueError(f"Diagnosis table {col} does not align with responses_master.csv")
    # If the master file carries a copy of diagnosis_status, verify it agrees
    # with the dedicated diagnosis table before using the latter as truth.
    if "diagnosis_status" in meta.columns:
        left = diag_meta["diagnosis_status"].astype(str)
        right = meta.loc[diag_meta.index, "diagnosis_status"].astype(str)
        if not (left.to_numpy() == right.to_numpy()).all():
            raise ValueError("Diagnosis table diagnosis_status does not align with responses_master.csv")

    allowed_statuses = {DIAGNOSED, UNCLASSIFIED}
    if set(diagnosis["diagnosis_status"]) != allowed_statuses:
        raise ValueError(f"Unexpected diagnosis_status values: {sorted(set(diagnosis['diagnosis_status']))}")
    if set(diagnosis["correctness_label"]) - ELIGIBLE_CORRECTNESS:
        raise ValueError("Diagnosis table contains rows outside incorrect/partially_correct")
    diagnosed_mask = diagnosis["diagnosis_status"].eq(DIAGNOSED)
    unclassified_mask = diagnosis["diagnosis_status"].eq(UNCLASSIFIED)
    if diagnosis.loc[diagnosed_mask, "primary_misconception_id"].eq("").any():
        raise ValueError("diagnosed_single rows have empty primary_misconception_id")
    if diagnosis.loc[unclassified_mask, "primary_misconception_id"].ne("").any():
        raise ValueError("unclassified_error rows have non-empty primary_misconception_id")

    test = merged.loc[merged["split"].eq(TEST_SPLIT)].copy()
    diagnosis_test = diagnosis.loc[diagnosis["split"].eq(TEST_SPLIT)].copy()
    if test.empty or diagnosis_test.empty:
        raise ValueError(f"No rows found for required test split {TEST_SPLIT}")
    if test["response_id"].duplicated().any() or diagnosis_test["response_id"].duplicated().any():
        raise ValueError("Duplicate response IDs in test split")
    if not set(diagnosis_test["response_id"]) <= set(test["response_id"]):
        raise ValueError("Some diagnosis test records are absent from the master test split")
    if set(test["correctness_label"]) != set(EXPECTED_CORRECTNESS_CLASSES):
        raise ValueError("The test split does not contain all five correctness classes")

    # Ensure the expected 0.3.0 test layout without relying on a guessed row count.
    if len(test) != 990:
        raise ValueError(f"Expected 990 correctness test rows for dataset v0.3.0; found {len(test)}")
    if len(diagnosis_test) != 720:
        raise ValueError(f"Expected 720 Diagnosis Gate test rows; found {len(diagnosis_test)}")
    if int(diagnosis_test["diagnosis_status"].eq(DIAGNOSED).sum()) != 540:
        raise ValueError("Expected 540 diagnosed_single test rows")
    if int(diagnosis_test["diagnosis_status"].eq(UNCLASSIFIED).sum()) != 180:
        raise ValueError("Expected 180 unclassified_error test rows")

    # Attach diagnosis targets only after the feature table is complete.
    # Some project builds also carry diagnosis_status in responses_master.csv.
    # Drop any pre-existing target columns here so the authoritative values
    # from misconception_diagnosis.csv retain their canonical names instead
    # of becoming diagnosis_status_x / diagnosis_status_y after the merge.
    diag_targets = diagnosis_test[["response_id", "diagnosis_status", "primary_misconception_id"]].copy()
    scored_base = test.drop(
        columns=[c for c in ["diagnosis_status", "primary_misconception_id"] if c in test.columns]
    ).copy()
    scored = scored_base.merge(
        diag_targets, on="response_id", how="left", validate="one_to_one"
    )
    scored["diagnosis_status"] = scored["diagnosis_status"].fillna("not_applicable")
    scored["true_primary_misconception_id"] = scored["primary_misconception_id"].fillna("")
    scored = scored.drop(columns=["primary_misconception_id"])

    counts = {
        "master_total_rows": int(len(master)),
        "test_rows": int(len(test)),
        "gate_test_rows": int(len(diagnosis_test)),
        "diagnosed_single_test_rows": int(diagnosis_test["diagnosis_status"].eq(DIAGNOSED).sum()),
        "unclassified_error_test_rows": int(diagnosis_test["diagnosis_status"].eq(UNCLASSIFIED).sum()),
        "test_correctness_distribution": {str(k): int(v) for k, v in test["correctness_label"].value_counts().items()},
        "test_gate_status_distribution": {str(k): int(v) for k, v in diagnosis_test["diagnosis_status"].value_counts().items()},
        "source_review_status_distribution": review_status_counts,
        "response_origin_distribution": {str(k): int(v) for k, v in master["response_origin"].value_counts().items()},
    }
    return test, diagnosis_test, {"counts": counts, "scored_test": scored}


def normalize_probability_rows(values: Any, label: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2 or not np.isfinite(arr).all() or (arr < -1e-10).any():
        raise ValueError(f"{label}: invalid probability matrix")
    sums = arr.sum(axis=1, keepdims=True)
    if (sums <= 0).any():
        raise ValueError(f"{label}: probability row has non-positive sum")
    return arr / sums


def read_open_set_threshold(path: Path, expected_model_path: Path) -> tuple[float, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing open-set calibration report: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "PASS" or payload.get("task") != "misconception_open_set_confidence_abstention":
        raise ValueError("Open-set report is not a successful misconception open-set threshold report")
    threshold = payload.get("selected_threshold")
    if threshold is None:
        raise ValueError("Open-set report has no selected_threshold")
    threshold = float(threshold)
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"Invalid misconception confidence threshold: {threshold}")
    score_contract = payload.get("evaluation_design", {}).get("threshold_score", "")
    if "maximum row-normalized raw predict_proba" not in score_contract:
        raise ValueError("Open-set report threshold score contract does not match row-normalized max predict_proba")
    recorded_model = payload.get("model_path")
    if recorded_model:
        # Compare final path components and allow the report to have been
        # generated from the project's default relative/absolute path.
        if Path(str(recorded_model)).name != expected_model_path.name:
            raise ValueError("Open-set threshold report references a different misconception model artifact")
    return threshold, payload


def selective_known_metrics(
    true_labels: list[str], predicted_labels: list[str], accepted: np.ndarray,
) -> dict[str, Any]:
    if len(true_labels) != len(predicted_labels) or len(true_labels) != len(accepted):
        raise ValueError("Selective metric inputs have different lengths")
    n = len(true_labels)
    correct_accepted = int(sum(bool(a) and t == p for t, p, a in zip(true_labels, predicted_labels, accepted)))
    accepted_count = int(accepted.sum())
    wrong_accepted = accepted_count - correct_accepted
    abstained = n - accepted_count
    y_scored = [p if bool(a) else ABSTAIN_PREDICTION for t, p, a in zip(true_labels, predicted_labels, accepted)]
    return {
        "rows": n,
        "accepted_rows": accepted_count,
        "abstained_rows": abstained,
        "correct_accepted_diagnoses": correct_accepted,
        "incorrect_accepted_diagnoses": wrong_accepted,
        "coverage": float(accepted_count / n) if n else 0.0,
        "selective_accuracy": float(correct_accepted / accepted_count) if accepted_count else None,
        "exact_correct_diagnosis_rate_over_all_rows": float(correct_accepted / n) if n else 0.0,
        "macro_f1_with_abstentions_as_misses": float(
            f1_score(true_labels, y_scored, labels=EXPECTED_MISCONCEPTION_CLASSES,
                     average="macro", zero_division=0)
        ) if n else 0.0,
    }


def open_set_metrics(
    frame: pd.DataFrame, predicted_labels: list[str], max_scores: np.ndarray,
    threshold: float,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    status = frame["diagnosis_status"].astype(str).to_numpy(dtype=object)
    true_known_labels = frame["primary_misconception_id"].astype(str).to_numpy(dtype=object)
    predicted = np.asarray(predicted_labels, dtype=object)
    accepted = np.asarray(max_scores, dtype=float) >= float(threshold)
    known = status == DIAGNOSED
    unknown = status == UNCLASSIFIED
    if not known.any() or not unknown.any():
        raise ValueError("Open-set evaluation requires both diagnosed_single and unclassified_error rows")
    correct_known = accepted & known & (predicted == true_known_labels)
    wrong_known = accepted & known & (predicted != true_known_labels)
    false_unknown = accepted & unknown
    accepted_count = int(accepted.sum())
    correct_count = int(correct_known.sum())
    known_accepted = int((accepted & known).sum())
    unknown_count = int(unknown.sum())
    unknown_rejected = int((~accepted & unknown).sum())
    metrics = {
        "rows": int(len(frame)),
        "threshold": float(threshold),
        "accepted_rows": accepted_count,
        "abstained_rows": int((~accepted).sum()),
        "accepted_correct_known": correct_count,
        "accepted_wrong_known": int(wrong_known.sum()),
        "false_specific_diagnoses_on_unclassified": int(false_unknown.sum()),
        "diagnosis_precision_all_accepted": float(correct_count / accepted_count) if accepted_count else None,
        "known_selective_accuracy": float(correct_count / known_accepted) if known_accepted else None,
        "known_exact_diagnosis_coverage": float(correct_count / int(known.sum())),
        "unclassified_error_rejection_recall": float(unknown_rejected / unknown_count),
        "false_specific_diagnosis_rate_on_unclassified": float(false_unknown.sum() / unknown_count),
        "known_support": int(known.sum()),
        "unclassified_support": unknown_count,
    }
    system_outputs = np.where(accepted, predicted, ABSTAIN_PREDICTION)
    out = frame[["response_id", "question_id", "concept_id", "correctness_label",
                 "diagnosis_status", "primary_misconception_id", "split"]].copy()
    out["predicted_misconception"] = predicted
    out["max_class_score_row_normalized"] = np.asarray(max_scores, dtype=float)
    out["confidence_threshold"] = float(threshold)
    out["accepted_specific_diagnosis"] = accepted
    out["system_output"] = system_outputs
    out["correct_known_diagnosis"] = correct_known
    out["false_specific_diagnosis_on_unclassified"] = false_unknown
    known_frame = frame.loc[known].copy()
    known_metrics = selective_known_metrics(
        true_known_labels[known].astype(str).tolist(),
        predicted[known].astype(str).tolist(),
        accepted[known],
    )
    return metrics, out, known_metrics


def apply_misconception_confidence_policy(
    predictions: pd.DataFrame,
    engine: Any,
    input_frame: pd.DataFrame,
    threshold: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply the open-set threshold only after the Diagnosis Gate accepts."""
    out = predictions.copy()
    out["misconception_confidence_threshold"] = float(threshold)
    out["misconception_confidence_score"] = np.nan
    out["misconception_confidence_decision"] = "not_run"

    accepted_gate = out["diagnosis_gate_decision"].astype(str).eq(DIAGNOSED)
    row_positions = np.flatnonzero(accepted_gate.to_numpy())
    if row_positions.size == 0:
        return out, {"gate_accepted_rows": 0, "confidence_abstained_rows": 0, "confidence_accepted_rows": 0}

    answers = input_frame.iloc[row_positions]["student_answer"].astype(str).tolist()
    raw = np.asarray(engine.misconception_model.predict_proba(answers), dtype=float)
    if raw.shape != (len(row_positions), len(engine.misconception_classes)):
        raise ValueError(f"Unexpected misconception score shape: {raw.shape}")
    probs = normalize_probability_rows(raw, "integrated_misconception_confidence")
    argmax = probs.argmax(axis=1)
    labels = [engine.misconception_classes[int(i)] for i in argmax]
    max_scores = probs.max(axis=1)

    confidence_abstained = 0
    confidence_accepted = 0
    for local_i, global_pos in enumerate(row_positions):
        candidate = str(labels[local_i])
        score = float(max_scores[local_i])
        predicted_existing = str(out.iloc[global_pos]["misconception_candidate"])
        if predicted_existing and predicted_existing != candidate:
            raise ValueError("Normalized probability argmax differs from the original misconception candidate")
        out.at[out.index[global_pos], "misconception_candidate"] = candidate
        out.at[out.index[global_pos], "misconception_model_probability"] = score
        out.at[out.index[global_pos], "misconception_confidence_score"] = score
        out.at[out.index[global_pos], "misconception_confidence_decision"] = (
            "accepted" if score >= threshold else "abstained_below_threshold"
        )
        order = np.argsort(probs[local_i])[::-1][:2]
        top2 = [
            {"label": engine.misconception_classes[int(j)], "score": float(probs[local_i, int(j)])}
            for j in order
        ]
        out.at[out.index[global_pos], "misconception_top2"] = json.dumps(top2, ensure_ascii=False)
        if score < threshold:
            out.at[out.index[global_pos], "misconception_id"] = ""
            out.at[out.index[global_pos], "pipeline_status"] = "abstained_by_misconception_confidence"
            out.at[out.index[global_pos], "decision_trace"] = (
                "correctness -> diagnosis_gate -> misconception -> confidence_abstain"
            )
            confidence_abstained += 1
        else:
            confidence_accepted += 1
            # Keep the candidate only if it passed the existing concept guard.
            expected_prefix = integration_prefix_for_concept(str(input_frame.iloc[global_pos]["concept_id"]))
            if candidate.startswith(expected_prefix):
                out.at[out.index[global_pos], "misconception_id"] = candidate
                out.at[out.index[global_pos], "pipeline_status"] = "diagnosed"
            else:
                out.at[out.index[global_pos], "misconception_id"] = ""
                out.at[out.index[global_pos], "pipeline_status"] = "abstained_concept_mismatch"
                out.at[out.index[global_pos], "decision_trace"] = (
                    "correctness -> diagnosis_gate -> misconception -> concept_mismatch_abstain"
                )

    return out, {
        "gate_accepted_rows": int(row_positions.size),
        "confidence_accepted_rows": int(confidence_accepted),
        "confidence_abstained_rows": int(confidence_abstained),
    }


def integration_prefix_for_concept(concept_id: str) -> str:
    mapping = {"GD_01": "GD_", "OG_01": "OG_", "RC_01": "RC_", "TV_01": "TV_"}
    if concept_id not in mapping:
        raise ValueError(f"Unsupported concept_id for misconception prefix check: {concept_id}")
    return mapping[concept_id]

def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only integrated evaluation with Diagnosis Gate and misconception open-set abstention.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--correctness-bundle", type=Path,
                        default=Path("artifacts/baseline_v0_3_0_20261117_171517/correctness_baseline.joblib"))
    parser.add_argument("--misconception-bundle", type=Path,
                        default=Path("artifacts/baseline_v0_3_0_20261117_171517/misconception_baseline.joblib"))
    parser.add_argument("--gate-bundle", type=Path,
                        default=Path("artifacts/diagnosis_gate_candidate_v0_3_0_20261117_190356/diagnosis_gate_candidate.joblib"))
    parser.add_argument("--open-set-report", type=Path,
                        default=Path("artifacts/misconception_open_set_abstention_v0_3_0_20261117_213856/misconception_open_set_abstention_report.json"),
                        help="Previously generated Validation-selected open-set threshold report")
    parser.add_argument("--expected-sklearn-version", default=EXPECTED_SKLEARN_VERSION)
    parser.add_argument("--acknowledge-synthetic-data", action="store_true", required=True)
    parser.add_argument("--record-user-approval-assumption", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    actual_sklearn = sklearn.__version__
    if args.expected_sklearn_version and actual_sklearn != args.expected_sklearn_version:
        raise RuntimeError(
            f"scikit-learn version mismatch: runtime={actual_sklearn}, expected={args.expected_sklearn_version}. "
            "Use the project's .venv matching the artifact version."
        )

    # Import from the sibling integration script after resolving the user's project root.
    sys.path.insert(0, str(root))
    try:
        import integrated_inference_candidate as integration
    except Exception as exc:
        raise RuntimeError(
            "Could not import integrated_inference_candidate.py. Keep this evaluator beside that script."
        ) from exc

    def resolve(path: Path) -> Path:
        return path if path.is_absolute() else root / path

    correctness_bundle = integration.load_bundle(resolve(args.correctness_bundle), "correctness bundle")
    misconception_bundle = integration.load_bundle(resolve(args.misconception_bundle), "misconception bundle")
    gate_bundle = integration.load_bundle(resolve(args.gate_bundle), "Diagnosis Gate candidate bundle")
    engine = integration.AdaptiveTutorInference(correctness_bundle, misconception_bundle, gate_bundle)
    misconception_threshold, open_set_report = read_open_set_threshold(
        resolve(args.open_set_report), resolve(args.misconception_bundle)
    )

    test, diagnosis_test, data_payload = load_and_validate_data(root)
    scored_test = data_payload["scored_test"]

    # Inference receives only the approved feature columns. Labels are kept
    # aside and attached only after the output has been generated.
    inference_input = make_prediction_input(test)
    predictions = integration.run_inference(engine, inference_input)
    if len(predictions) != len(test) or predictions["response_id"].duplicated().any():
        raise ValueError("Integrated inference output row alignment/uniqueness check failed")
    if predictions["response_id"].tolist() != test["response_id"].tolist():
        raise ValueError("Integrated inference changed response row order or IDs")

    predictions, confidence_application = apply_misconception_confidence_policy(
        predictions, engine, inference_input, misconception_threshold
    )

    # Stage 1: five-class correctness quality.
    true_correctness = test["correctness_label"].astype(str).tolist()
    pred_correctness = predictions["correctness_label"].astype(str).tolist()
    correctness_metrics = metric_block(true_correctness, pred_correctness, EXPECTED_CORRECTNESS_CLASSES)

    # Stage 2a: standalone Gate quality on the true 720 eligible cases.
    # This isolates Gate quality from upstream correctness-routing errors.
    gate_eval = diagnosis_test.merge(
        test[["response_id", "question_text"]], on="response_id", how="left", validate="one_to_one"
    )
    gate_text = [
        f"Question: {q}\nStudent answer: {a}"
        for q, a in zip(gate_eval["question_text"].astype(str), gate_eval["student_answer"].astype(str))
    ]
    gate_probs = np.asarray(engine.gate_model.predict_proba(gate_text), dtype=float)
    gate_probs = integration.validate_probability_matrix(
        gate_probs, len(gate_eval), len(engine.gate_classes), "standalone_diagnosis_gate"
    )
    gate_class_index = engine.gate_classes.index(engine.positive_label)
    gate_scores = gate_probs[:, gate_class_index]
    gate_pred = np.where(gate_scores >= engine.threshold, engine.positive_label, engine.abstain_label).tolist()
    gate_true = gate_eval["diagnosis_status"].astype(str).tolist()
    gate_metrics = metric_block(gate_true, gate_pred, [DIAGNOSED, UNCLASSIFIED])
    gate_eval_output = pd.DataFrame({
        "response_id": gate_eval["response_id"],
        "true_diagnosis_status": gate_true,
        "diagnosed_single_probability": gate_scores,
        "threshold": engine.threshold,
        "predicted_diagnosis_status": gate_pred,
    })

    # Stage 2b: standalone open-set misconception evaluation on all 720
    # true eligible rows (both diagnosed_single and unclassified_error).
    open_set_raw = np.asarray(
        engine.misconception_model.predict_proba(diagnosis_test["student_answer"].astype(str).tolist()),
        dtype=float,
    )
    if open_set_raw.shape != (len(diagnosis_test), len(engine.misconception_classes)):
        raise ValueError(f"Misconception open-set predict_proba returned unexpected shape: {open_set_raw.shape}")
    open_set_probs = normalize_probability_rows(open_set_raw, "standalone_open_set_test")
    open_set_idx = open_set_probs.argmax(axis=1)
    open_set_labels = [engine.misconception_classes[int(i)] for i in open_set_idx]
    open_set_scores = open_set_probs.max(axis=1)
    open_set_metrics_result, open_set_predictions, known_selective_metrics = open_set_metrics(
        diagnosis_test, open_set_labels, open_set_scores, misconception_threshold
    )

    # Additional conditional metric on the true diagnosed subset, with
    # abstentions counted as misses rather than silently removed.
    diagnosed_eval = diagnosis_test.loc[diagnosis_test["diagnosis_status"].eq(DIAGNOSED)].copy()
    diagnosed_positions = np.flatnonzero(diagnosis_test["diagnosis_status"].eq(DIAGNOSED).to_numpy())
    known_true = diagnosed_eval["primary_misconception_id"].astype(str).tolist()
    known_pred = [open_set_labels[int(i)] for i in diagnosed_positions]
    known_accepted = open_set_scores[diagnosed_positions] >= misconception_threshold
    misconception_standalone_metrics = selective_known_metrics(known_true, known_pred, known_accepted)
    misconception_standalone_metrics["unthresholded_top1_accuracy_for_reference"] = float(
        accuracy_score(known_true, known_pred)
    )
    if set(known_true) != set(EXPECTED_MISCONCEPTION_CLASSES):
        raise ValueError("Diagnosed test subset does not contain all expected 12 misconception classes")

    # Stage 3: end-to-end diagnosis, including upstream routing and abstentions.
    prediction_by_id = predictions.set_index("response_id")
    diagnosed_ids = diagnosed_eval["response_id"].astype(str).tolist()
    e2e_rows = diagnosed_eval.copy()
    e2e_rows["pipeline_misconception_id"] = [
        str(prediction_by_id.loc[rid, "misconception_id"] or ABSTAIN_PREDICTION)
        for rid in diagnosed_ids
    ]
    e2e_true = e2e_rows["primary_misconception_id"].astype(str).tolist()
    e2e_pred = e2e_rows["pipeline_misconception_id"].astype(str).tolist()
    e2e_covered = [p != ABSTAIN_PREDICTION for p in e2e_pred]
    correct_when_covered = sum(t == p for t, p in zip(e2e_true, e2e_pred) if p != ABSTAIN_PREDICTION)
    end_to_end_diagnosis_metrics = {
        "n_true_diagnosed_rows": len(e2e_rows),
        "diagnosis_coverage": float(sum(e2e_covered) / len(e2e_covered)),
        "covered_rows": int(sum(e2e_covered)),
        "abstained_rows": int(len(e2e_covered) - sum(e2e_covered)),
        "accuracy_among_covered": float(correct_when_covered / sum(e2e_covered)) if sum(e2e_covered) else 0.0,
        "exact_correct_diagnoses_all_true_diagnosed": int(sum(t == p for t, p in zip(e2e_true, e2e_pred))),
        "end_to_end_exact_diagnosis_rate": float(accuracy_score(e2e_true, e2e_pred)),
        "taxonomy_macro_f1_with_abstentions_as_misses": float(
            f1_score(e2e_true, e2e_pred, labels=EXPECTED_MISCONCEPTION_CLASSES, average="macro", zero_division=0)
        ),
        "taxonomy_classification_report": classification_report(
            e2e_true, e2e_pred, labels=EXPECTED_MISCONCEPTION_CLASSES,
            output_dict=True, zero_division=0,
        ),
        "taxonomy_confusion_matrix_labels": EXPECTED_MISCONCEPTION_CLASSES,
        "taxonomy_confusion_matrix": confusion_matrix(
            e2e_true, e2e_pred, labels=EXPECTED_MISCONCEPTION_CLASSES,
        ).tolist(),
    }

    # False specific diagnoses on true unclassified_error rows are a critical
    # safety-oriented integration metric.
    unclassified_eval = diagnosis_test.loc[diagnosis_test["diagnosis_status"].eq(UNCLASSIFIED)].copy()
    unclassified_pred = prediction_by_id.loc[unclassified_eval["response_id"].astype(str)]
    false_specific_diagnoses = int(unclassified_pred["misconception_id"].astype(str).str.strip().ne("").sum())
    not_specific = len(unclassified_eval) - false_specific_diagnoses

    # How often the upstream correctness router prevents the Gate from running
    # on a truly eligible answer.
    eligible_prediction = prediction_by_id.loc[diagnosis_test["response_id"].astype(str)]
    gate_not_run = int(eligible_prediction["diagnosis_gate_decision"].eq("not_run").sum())
    gate_ran = int(len(eligible_prediction) - gate_not_run)
    gate_accepted = int(eligible_prediction["diagnosis_gate_decision"].eq(DIAGNOSED).sum())
    gate_abstained = int(eligible_prediction["diagnosis_gate_decision"].eq(UNCLASSIFIED).sum())
    # response_id is the index here because prediction_by_id was created with
    # set_index("response_id"). Do not request it as a dataframe column.
    not_routed_mask = eligible_prediction["diagnosis_gate_decision"].eq("not_run")
    not_routed_ids = set(eligible_prediction.index[not_routed_mask].astype(str))
    not_routed_true_diagnosed = int(diagnosis_test.loc[
        diagnosis_test["response_id"].astype(str).isin(not_routed_ids), "diagnosis_status"
    ].eq(DIAGNOSED).sum())
    not_routed_true_unclassified = int(diagnosis_test.loc[
        diagnosis_test["response_id"].astype(str).isin(not_routed_ids), "diagnosis_status"
    ].eq(UNCLASSIFIED).sum())

    # Full test predictions with truth attached only after inference.
    final_predictions = test[[
        "response_id", "question_id", "concept_id", "correctness_label", "student_answer",
    ]].copy()
    final_predictions = final_predictions.rename(columns={"correctness_label": "true_correctness_label"})
    final_predictions = final_predictions.merge(
        predictions,
        on=["response_id", "question_id", "concept_id"],
        how="left",
        validate="one_to_one",
        suffixes=("_true", "_pred"),
    )
    final_predictions = final_predictions.merge(
        scored_test[["response_id", "diagnosis_status", "true_primary_misconception_id"]],
        on="response_id", how="left", validate="one_to_one",
    )
    final_predictions["diagnosis_status"] = final_predictions["diagnosis_status"].fillna("not_applicable")
    final_predictions["true_primary_misconception_id"] = final_predictions["true_primary_misconception_id"].fillna("")

    # Grouped concept-level diagnostics.
    by_concept_rows: list[dict[str, Any]] = []
    for concept_id, group in final_predictions.groupby("concept_id", sort=True):
        by_concept_rows.append({
            "concept_id": str(concept_id),
            "rows": int(len(group)),
            "correctness_accuracy": float(accuracy_score(
                group["true_correctness_label"].astype(str), group["correctness_label"].astype(str)
            )),
            "pipeline_diagnosed_rows": int(group["misconception_id"].astype(str).str.strip().ne("").sum()),
            "pipeline_abstained_by_gate_rows": int(group["pipeline_status"].eq("abstained_by_diagnosis_gate").sum()),
            "pipeline_abstained_by_misconception_confidence_rows": int(group["pipeline_status"].eq("abstained_by_misconception_confidence").sum()),
            "true_diagnosed_rows": int(group["diagnosis_status"].eq(DIAGNOSED).sum()),
            "true_unclassified_rows": int(group["diagnosis_status"].eq(UNCLASSIFIED).sum()),
        })
    by_concept = pd.DataFrame(by_concept_rows)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = root / "artifacts" / f"integrated_pipeline_evaluation_v0_3_0_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    predictions_path = out_dir / "integrated_test_predictions.csv"
    final_predictions.to_csv(predictions_path, index=False, encoding="utf-8-sig")
    gate_preds_path = out_dir / "gate_standalone_test_predictions.csv"
    gate_eval_output.to_csv(gate_preds_path, index=False, encoding="utf-8-sig")
    open_set_preds_path = out_dir / "misconception_open_set_standalone_test_predictions.csv"
    open_set_predictions.to_csv(open_set_preds_path, index=False, encoding="utf-8-sig")
    concept_path = out_dir / "integrated_metrics_by_concept.csv"
    by_concept.to_csv(concept_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(correctness_metrics["confusion_matrix"], index=EXPECTED_CORRECTNESS_CLASSES,
                 columns=EXPECTED_CORRECTNESS_CLASSES).to_csv(out_dir / "correctness_confusion_matrix.csv", encoding="utf-8-sig")
    pd.DataFrame(gate_metrics["confusion_matrix"], index=[DIAGNOSED, UNCLASSIFIED],
                 columns=[DIAGNOSED, UNCLASSIFIED]).to_csv(out_dir / "gate_confusion_matrix.csv", encoding="utf-8-sig")

    report = {
        "status": "PASS",
        "task": "read_only_integrated_adaptive_tutor_open_set_test_evaluation",
        "created_at_local": datetime.now().astimezone().isoformat(),
        "evaluation_scope": "existing_test_unseen_questions_split_only",
        "test_set_status": "exploratory_reused_test_not_fresh_blind_final_test",
        "runtime": {
            "python": sys.version.split()[0],
            "scikit_learn": actual_sklearn,
        },
        "input_artifacts": {
            "correctness_bundle": str(resolve(args.correctness_bundle)),
            "misconception_bundle": str(resolve(args.misconception_bundle)),
            "diagnosis_gate_bundle": str(resolve(args.gate_bundle)),
            "misconception_open_set_threshold_report": str(resolve(args.open_set_report)),
        },
        "misconception_confidence_policy": {
            "threshold": float(misconception_threshold),
            "score": "maximum row-normalized raw predict_proba across 12 classes",
            "selected_on": "validation split in the referenced open-set report",
            "test_used_for_selection": False,
            "probability_is_independently_calibrated": False,
            "application_after_gate_only": True,
            "application_summary": confidence_application,
            "threshold_source_report_selected_validation_operating_point": open_set_report.get("selected_validation_operating_point"),
        },
        "dataset_summary": data_payload["counts"],
        "pipeline_status_distribution": {
            str(k): int(v) for k, v in predictions["pipeline_status"].value_counts().items()
        },
        "stage_metrics": {
            "correctness_classifier_all_test_rows": correctness_metrics,
            "diagnosis_gate_standalone_on_true_eligible_rows": gate_metrics,
            "misconception_classifier_open_set_on_all_true_eligible_rows": open_set_metrics_result,
            "misconception_classifier_on_true_diagnosed_rows_with_abstention": misconception_standalone_metrics,
            "end_to_end_misconception_diagnosis": end_to_end_diagnosis_metrics,
        },
        "integrated_routing_analysis": {
            "true_eligible_rows": int(len(diagnosis_test)),
            "gate_was_run": gate_ran,
            "gate_not_run_due_to_correctness_router": gate_not_run,
            "gate_accepted_diagnosis": gate_accepted,
            "gate_abstained": gate_abstained,
            "misconception_confidence_abstained_after_gate": int((predictions["pipeline_status"] == "abstained_by_misconception_confidence").sum()),
            "final_specific_diagnoses_after_both_gates": int(predictions["misconception_id"].astype(str).str.strip().ne("").sum()),
            "not_routed_true_diagnosed_rows": not_routed_true_diagnosed,
            "not_routed_true_unclassified_rows": not_routed_true_unclassified,
            "true_unclassified_rows": int(len(unclassified_eval)),
            "false_specific_diagnoses_on_unclassified_rows": false_specific_diagnoses,
            "unclassified_rows_without_specific_diagnosis": not_specific,
            "false_specific_diagnosis_rate_on_unclassified": float(false_specific_diagnoses / len(unclassified_eval)),
        },
        "grouped_diagnostics": {
            "by_concept_csv": str(concept_path),
        },
        "output_files": {
            "integrated_test_predictions": str(predictions_path),
            "gate_standalone_test_predictions": str(gate_preds_path),
            "correctness_confusion_matrix": str(out_dir / "correctness_confusion_matrix.csv"),
            "gate_confusion_matrix": str(out_dir / "gate_confusion_matrix.csv"),
            "integrated_metrics_by_concept": str(concept_path),
            "misconception_open_set_standalone_test_predictions": str(open_set_preds_path),
        },
        "controls": {
            "inference_features_only": ["question_id", "concept_id", "question_text", "student_answer"],
            "labels_used_only_after_predictions_for_scoring": True,
            "models_retrained": False,
            "threshold_reselected": False,
            "test_used_for_model_or_threshold_selection": False,
            "source_data_changed": False,
            "model_artifacts_changed": False,
            "candidate_production_approved": False,
            "user_approval_assumption_recorded": bool(args.record_user_approval_assumption),
            "source_review_status_preserved": data_payload["counts"]["source_review_status_distribution"],
        },
        "limitations": [
            "This is an integrated evaluation on the existing test_unseen_questions split; the same split has already been inspected in prior analyses, so it is exploratory rather than a fresh blind final test.",
            "The standalone Gate metrics isolate the Gate by running it on the true incorrect/partially_correct subset; integrated routing metrics separately account for correctness-router decisions.",
            "The 0.967542 Diagnosis Gate threshold and the misconception open-set threshold are separate policies applied at different stages.",
            "The 0.650867 misconception threshold was selected on the validation split in the referenced open-set report and is reused unchanged here; this script does not tune it.",
            "Raw LogisticRegression predict_proba maxima are ranking scores, not independently calibrated probabilities of a correct diagnosis.",
            "All source responses remain synthetic_procedural; this does not establish generalization to real student responses.",
        ],
    }
    report_path = out_dir / "integrated_evaluation_report.json"
    write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nAdditional outputs written to: {out_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
