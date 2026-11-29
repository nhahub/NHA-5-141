#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate the integrated Adaptive Tutor AI pipeline on the existing test split.

Read-only evaluation: loads the existing correctness, misconception, and
calibrated Diagnosis Gate bundles; uses only feature columns for inference;
uses labels only after predictions for scoring. It does not fit models,
select thresholds, edit source data, or overwrite model artifacts.

This v2 revision fixes response_id lookup after indexing predictions by ID.

The source test split has already been inspected in prior project analyses.
This is an integrated exploratory evaluation, not a fresh blind final test.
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only end-to-end evaluation of the integrated Adaptive Tutor pipeline.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--correctness-bundle", type=Path,
                        default=Path("artifacts/baseline_v0_3_0_20261117_171517/correctness_baseline.joblib"))
    parser.add_argument("--misconception-bundle", type=Path,
                        default=Path("artifacts/baseline_v0_3_0_20261117_171517/misconception_baseline.joblib"))
    parser.add_argument("--gate-bundle", type=Path,
                        default=Path("artifacts/diagnosis_gate_candidate_v0_3_0_20261117_190356/diagnosis_gate_candidate.joblib"))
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

    # Stage 2b: how well the 12-class model works when given the true diagnosed
    # subset. This is conditional/intrinsic classifier performance.
    diagnosed_eval = diagnosis_test.loc[diagnosis_test["diagnosis_status"].eq(DIAGNOSED)].copy()
    m_probs = np.asarray(
        engine.misconception_model.predict_proba(diagnosed_eval["student_answer"].astype(str).tolist()),
        dtype=float,
    )
    if m_probs.shape != (len(diagnosed_eval), len(engine.misconception_classes)):
        raise ValueError(f"Misconception predict_proba returned unexpected shape: {m_probs.shape}")
    m_idx = np.argmax(m_probs, axis=1)
    m_pred = [engine.misconception_classes[int(i)] for i in m_idx]
    m_true = diagnosed_eval["primary_misconception_id"].astype(str).tolist()
    if set(m_true) != set(EXPECTED_MISCONCEPTION_CLASSES):
        raise ValueError("Diagnosed test subset does not contain all expected 12 misconception classes")
    misconception_standalone_metrics = metric_block(m_true, m_pred, EXPECTED_MISCONCEPTION_CLASSES)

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
    concept_path = out_dir / "integrated_metrics_by_concept.csv"
    by_concept.to_csv(concept_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(correctness_metrics["confusion_matrix"], index=EXPECTED_CORRECTNESS_CLASSES,
                 columns=EXPECTED_CORRECTNESS_CLASSES).to_csv(out_dir / "correctness_confusion_matrix.csv", encoding="utf-8-sig")
    pd.DataFrame(gate_metrics["confusion_matrix"], index=[DIAGNOSED, UNCLASSIFIED],
                 columns=[DIAGNOSED, UNCLASSIFIED]).to_csv(out_dir / "gate_confusion_matrix.csv", encoding="utf-8-sig")

    report = {
        "status": "PASS",
        "task": "read_only_integrated_adaptive_tutor_test_evaluation",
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
        },
        "dataset_summary": data_payload["counts"],
        "pipeline_status_distribution": {
            str(k): int(v) for k, v in predictions["pipeline_status"].value_counts().items()
        },
        "stage_metrics": {
            "correctness_classifier_all_test_rows": correctness_metrics,
            "diagnosis_gate_standalone_on_true_eligible_rows": gate_metrics,
            "misconception_classifier_standalone_on_true_diagnosed_rows": misconception_standalone_metrics,
            "end_to_end_misconception_diagnosis": end_to_end_diagnosis_metrics,
        },
        "integrated_routing_analysis": {
            "true_eligible_rows": int(len(diagnosis_test)),
            "gate_was_run": gate_ran,
            "gate_not_run_due_to_correctness_router": gate_not_run,
            "gate_accepted_diagnosis": gate_accepted,
            "gate_abstained": gate_abstained,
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
            "The standalone misconception metrics are conditional on true diagnosed_single records; end-to-end metrics include upstream routing and abstention failures.",
            "All source responses remain synthetic_procedural; this does not establish generalization to real student responses.",
            "The 0.967542 threshold was selected in prior validation work and is reused unchanged here; this script does not tune it.",
            "The current misconception classifier has no separate confidence-based abstention threshold; only the Gate and concept-prefix consistency check can abstain before returning a taxonomy label.",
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
