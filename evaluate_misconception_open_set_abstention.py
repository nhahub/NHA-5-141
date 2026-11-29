#!/usr/bin/env python3
"""Evaluate 12-class misconception diagnosis with explicit open-set abstention.

Unlike the earlier confidence-only experiment, this evaluator scores BOTH:
  * diagnosed_single rows, which should receive one of the 12 taxonomy labels;
  * unclassified_error rows, which should be rejected/abstained.

The saved classifier is read-only. A single maximum-score threshold is selected
using the validation split only, subject to configurable safety/coverage
constraints, and then applied once to the existing test split. Raw
LogisticRegression predict_proba scores are not treated as calibrated
probabilities.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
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

LABELS = [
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
STATUS_DIAGNOSED = "diagnosed_single"
STATUS_UNKNOWN = "unclassified_error"
ABSTAIN = "unclassified_error"
EXPECTED_SPLITS = {"train": 3360, "validation": 720, "test_unseen_questions": 720}
EXPECTED_STATUS_BY_SPLIT = {
    "train": {STATUS_DIAGNOSED: 2520, STATUS_UNKNOWN: 840},
    "validation": {STATUS_DIAGNOSED: 540, STATUS_UNKNOWN: 180},
    "test_unseen_questions": {STATUS_DIAGNOSED: 540, STATUS_UNKNOWN: 180},
}
PREFIX_TO_CONCEPT = {"GD": "GD_01", "OG": "OG_01", "RC": "RC_01", "TV": "TV_01"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path, required: set[str], name: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name}: {path}")
    df = pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")
    return df


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def normalize_probability_rows(probs: np.ndarray, name: str) -> tuple[np.ndarray, dict[str, float]]:
    probs = np.asarray(probs, dtype=float)
    if probs.ndim != 2 or not np.isfinite(probs).all() or (probs < -1e-10).any():
        raise ValueError(f"Invalid probability matrix for {name}.")
    sums = probs.sum(axis=1, keepdims=True)
    if not np.isfinite(sums).all() or (sums <= 0).any():
        raise ValueError(f"Invalid probability row sums for {name}.")
    diagnostics = {
        "minimum_raw_row_sum": float(sums.min()),
        "maximum_raw_row_sum": float(sums.max()),
        "maximum_absolute_raw_row_sum_deviation": float(np.max(np.abs(sums - 1.0))),
    }
    out = probs / sums
    if not np.allclose(out.sum(axis=1), 1.0, atol=1e-12, rtol=0.0):
        raise ValueError(f"Probability normalization failed for {name}.")
    return out, diagnostics


def validate_sources(
    diagnosis: pd.DataFrame,
    training: pd.DataFrame,
    master: pd.DataFrame,
) -> dict[str, Any]:
    if diagnosis.response_id.astype(str).duplicated().any():
        raise ValueError("misconception_diagnosis.csv contains duplicate response_id values.")
    if training.response_id.astype(str).duplicated().any():
        raise ValueError("misconception_training.csv contains duplicate response_id values.")
    if master.response_id.astype(str).duplicated().any():
        raise ValueError("responses_master.csv contains duplicate response_id values.")

    statuses = set(diagnosis.diagnosis_status.astype(str))
    if statuses != {STATUS_DIAGNOSED, STATUS_UNKNOWN}:
        raise ValueError(f"Unexpected diagnosis_status values: {sorted(statuses)}")
    if set(diagnosis.split.astype(str)) != set(EXPECTED_SPLITS):
        raise ValueError(f"Unexpected split values: {sorted(set(diagnosis.split.astype(str)))}")
    observed_split_counts = diagnosis.split.astype(str).value_counts().to_dict()
    if observed_split_counts != EXPECTED_SPLITS:
        raise ValueError(f"Unexpected diagnosis split distribution: {observed_split_counts}")
    if set(diagnosis.correctness_label.astype(str)) != {"incorrect", "partially_correct"}:
        raise ValueError("The diagnosis evaluation set must contain only incorrect/partially_correct rows.")
    if set(diagnosis.review_status.astype(str)) != {"pending_human_review"}:
        raise ValueError("Unexpected source review_status in misconception_diagnosis.csv.")
    if set(master.response_origin.astype(str)) != {"synthetic_procedural"}:
        raise ValueError("Expected responses_master.csv to contain synthetic_procedural rows only.")
    if set(master.review_status.astype(str)) != {"pending_human_review"}:
        raise ValueError("Unexpected source review_status in responses_master.csv.")

    expected_master_ids = set(master.response_id.astype(str))
    if not set(diagnosis.response_id.astype(str)).issubset(expected_master_ids):
        raise ValueError("Some diagnosis rows are missing from responses_master.csv.")
    master_i = master.assign(response_id=master.response_id.astype(str)).set_index("response_id", drop=False)
    diag_i = diagnosis.assign(response_id=diagnosis.response_id.astype(str)).set_index("response_id", drop=False)
    matched = master_i.loc[diag_i.index]
    compare_cols = ["question_id", "concept_id", "student_answer", "correctness_label", "split", "review_status"]
    for col in compare_cols:
        if col in master_i.columns and not np.array_equal(diag_i[col].astype(str).to_numpy(), matched[col].astype(str).to_numpy()):
            raise ValueError(f"misconception_diagnosis.{col} does not match responses_master.csv.")
        if col not in master_i.columns:
            raise ValueError(f"responses_master.csv is missing expected comparison column {col}.")

    # The original 12-class classifier must have been trained only on the
    # diagnosed_single training rows, never on unclassified_error or val/test.
    diagnosed = diagnosis[diagnosis.diagnosis_status.astype(str) == STATUS_DIAGNOSED].copy()
    expected_diagnosed_ids = set(diagnosed.response_id.astype(str))
    prepared_ids = set(training.response_id.astype(str))
    if prepared_ids != expected_diagnosed_ids:
        raise ValueError(
            "misconception_training.csv IDs do not exactly match all diagnosed_single rows "
            f"across the three split roles (prepared rows={len(prepared_ids)}, expected={len(expected_diagnosed_ids)})."
        )
    prepared_split_counts = training.split.astype(str).value_counts().to_dict()
    expected_prepared_split_counts = {"train": 2520, "validation": 540, "test_unseen_questions": 540}
    if prepared_split_counts != expected_prepared_split_counts:
        raise ValueError(f"Unexpected misconception_training split counts: {prepared_split_counts}")
    if set(training.primary_misconception_id.astype(str)) != set(LABELS):
        raise ValueError("misconception_training.csv taxonomy does not match the expected 12 labels.")
    if set(training.review_status.astype(str)) != {"pending_human_review"}:
        raise ValueError("Unexpected review_status in misconception_training.csv.")

    for split, status_counts in EXPECTED_STATUS_BY_SPLIT.items():
        subset = diagnosis[diagnosis.split.astype(str) == split]
        actual = subset.diagnosis_status.astype(str).value_counts().to_dict()
        if actual != status_counts:
            raise ValueError(f"Unexpected status counts in {split}: {actual}; expected {status_counts}")
        known = subset[subset.diagnosis_status.astype(str) == STATUS_DIAGNOSED]
        unknown = subset[subset.diagnosis_status.astype(str) == STATUS_UNKNOWN]
        if set(known.primary_misconception_id.astype(str)) != set(LABELS):
            raise ValueError(f"{split} diagnosed rows do not contain all 12 taxonomy classes.")
        class_counts = known.primary_misconception_id.astype(str).value_counts().to_dict()
        expected_per_class = 210 if split == "train" else 45
        if class_counts != {label: expected_per_class for label in LABELS}:
            raise ValueError(f"Unexpected diagnosed class balance in {split}: {class_counts}")
        if unknown.primary_misconception_id.astype(str).str.strip().ne("").any():
            raise ValueError(f"{split} unclassified_error rows must have blank primary_misconception_id.")

    # Ensure response IDs and question IDs are split-disjoint.
    by_split = {s: diagnosis[diagnosis.split.astype(str) == s] for s in EXPECTED_SPLITS}
    for a, b in [("train", "validation"), ("train", "test_unseen_questions"), ("validation", "test_unseen_questions")]:
        if set(by_split[a].response_id.astype(str)) & set(by_split[b].response_id.astype(str)):
            raise ValueError(f"Response ID overlap between {a} and {b}.")
        if set(by_split[a].question_id.astype(str)) & set(by_split[b].question_id.astype(str)):
            raise ValueError(f"Question leakage between {a} and {b}.")

    # Check every taxonomy ID belongs to the record's concept.
    for row in diagnosed[["concept_id", "primary_misconception_id"]].itertuples(index=False):
        prefix = str(row.primary_misconception_id).split("_", 1)[0]
        if PREFIX_TO_CONCEPT.get(prefix) != str(row.concept_id):
            raise ValueError(f"Taxonomy/concept mismatch: {row.primary_misconception_id} vs {row.concept_id}")

    return {
        "diagnosis_rows": int(len(diagnosis)),
        "split_counts": observed_split_counts,
        "status_distribution": diagnosis.diagnosis_status.astype(str).value_counts().to_dict(),
        "status_by_split": {
            split: diagnosis.loc[diagnosis.split.astype(str) == split, "diagnosis_status"].astype(str).value_counts().to_dict()
            for split in EXPECTED_SPLITS
        },
        "correctness_distribution": diagnosis.correctness_label.astype(str).value_counts().to_dict(),
        "response_origin_distribution": master.response_origin.astype(str).value_counts().to_dict(),
        "source_review_status_distribution": master.review_status.astype(str).value_counts().to_dict(),
        "misconception_training_rows_all_splits": int(len(training)),
        "misconception_training_split_counts": training.split.astype(str).value_counts().to_dict(),
        "prepared_ids_match_all_diagnosed_single_ids": True,
        "response_ids_disjoint_across_splits": True,
        "question_ids_disjoint_across_splits": True,
        "taxonomy_concept_alignment": True,
    }


def score_split(df: pd.DataFrame, probs: np.ndarray, threshold: float | None, split_name: str) -> tuple[dict[str, Any], pd.DataFrame]:
    pred_idx = np.argmax(probs, axis=1)
    pred_label = np.asarray([LABELS[i] for i in pred_idx], dtype=object)
    max_score = probs.max(axis=1)
    true_status = df.diagnosis_status.astype(str).to_numpy(dtype=object)
    true_taxonomy = df.primary_misconception_id.astype(str).to_numpy(dtype=object)
    known_mask = true_status == STATUS_DIAGNOSED
    unknown_mask = true_status == STATUS_UNKNOWN

    if threshold is None:
        accepted = np.ones(len(df), dtype=bool)
        system_pred = pred_label.copy()
        threshold_applied = False
    else:
        accepted = max_score >= threshold
        system_pred = np.where(accepted, pred_label, ABSTAIN).astype(object)
        threshold_applied = True

    correct_known = accepted & known_mask & (pred_label == true_taxonomy)
    wrong_known = accepted & known_mask & (pred_label != true_taxonomy)
    false_specific_unknown = accepted & unknown_mask
    accepted_mask = accepted
    accepted_count = int(accepted_mask.sum())
    correct_count = int(correct_known.sum())
    accepted_precision = float(correct_count / accepted_count) if accepted_count else None
    known_accepted_count = int((accepted & known_mask).sum())
    known_correct_count = int(correct_known.sum())
    known_selective_accuracy = float(known_correct_count / known_accepted_count) if known_accepted_count else None
    unknown_count = int(unknown_mask.sum())
    unknown_rejected_count = int((~accepted & unknown_mask).sum())
    unknown_rejection_recall = float(unknown_rejected_count / unknown_count) if unknown_count else None
    known_count = int(known_mask.sum())

    true_13 = np.where(known_mask, true_taxonomy, STATUS_UNKNOWN).astype(object)
    pred_13 = np.where(accepted, pred_label, STATUS_UNKNOWN).astype(object)
    labels_13 = LABELS + [STATUS_UNKNOWN]
    cm = confusion_matrix(true_13, pred_13, labels=labels_13)
    report = classification_report(true_13, pred_13, labels=labels_13, output_dict=True, zero_division=0)
    metrics = {
        "split": split_name,
        "threshold_applied": threshold_applied,
        "threshold": None if threshold is None else float(threshold),
        "rows": int(len(df)),
        "diagnosed_single_rows": known_count,
        "unclassified_error_rows": unknown_count,
        "accepted_specific_diagnoses": accepted_count,
        "abstained_rows": int((~accepted).sum()),
        "overall_diagnosis_coverage": float(accepted.mean()) if len(df) else None,
        "accepted_diagnosis_precision_all_rows": accepted_precision,
        "known_rows_accepted": known_accepted_count,
        "known_rows_correctly_diagnosed": known_correct_count,
        "known_class_acceptance_rate": float(known_accepted_count / known_count) if known_count else None,
        "known_exact_diagnosis_coverage": float(known_correct_count / known_count) if known_count else None,
        "known_selective_accuracy": known_selective_accuracy,
        "known_wrong_taxonomy_diagnoses": int(wrong_known.sum()),
        "unknown_rows_rejected": unknown_rejected_count,
        "unclassified_error_rejection_recall": unknown_rejection_recall,
        "false_specific_diagnoses_on_unclassified": int(false_specific_unknown.sum()),
        "false_specific_diagnosis_rate_on_unclassified": float(false_specific_unknown.sum() / unknown_count) if unknown_count else None,
        "taxonomy_13_class_accuracy": float(accuracy_score(true_13, pred_13)),
        "taxonomy_13_class_macro_f1": float(f1_score(true_13, pred_13, labels=labels_13, average="macro", zero_division=0)),
        "taxonomy_13_class_balanced_accuracy": float(balanced_accuracy_score(true_13, pred_13)),
        "classification_report_13_classes": report,
        "confusion_matrix_labels": labels_13,
        "confusion_matrix_13_classes": cm.tolist(),
        "note": "Scores are raw predict_proba maxima, not independently calibrated correctness probabilities.",
    }
    out = df[["response_id", "question_id", "concept_id", "correctness_label", "diagnosis_status", "primary_misconception_id", "split"]].copy()
    out["predicted_misconception"] = pred_label
    out["max_class_score"] = max_score
    out["accepted_specific_diagnosis"] = accepted
    out["system_output"] = system_pred
    out["correct_known_diagnosis"] = correct_known
    out["false_specific_diagnosis_on_unclassified"] = false_specific_unknown
    return metrics, out


def threshold_sweep(
    val: pd.DataFrame,
    probs: np.ndarray,
    min_precision: float,
    min_unknown_rejection: float,
    min_known_accuracy: float,
    min_known_coverage: float,
) -> tuple[float | None, dict[str, Any] | None, pd.DataFrame]:
    pred = np.asarray([LABELS[i] for i in np.argmax(probs, axis=1)], dtype=object)
    score = probs.max(axis=1)
    status = val.diagnosis_status.astype(str).to_numpy(dtype=object)
    true = val.primary_misconception_id.astype(str).to_numpy(dtype=object)
    is_known = status == STATUS_DIAGNOSED
    is_unknown = status == STATUS_UNKNOWN
    # Include a boundary that rejects everything, but never select it as a
    # useful operating point because minimum known coverage is also required.
    candidates = np.unique(np.concatenate(([0.0], score, [np.nextafter(float(score.max()), math.inf)])))
    records: list[dict[str, Any]] = []
    feasible: list[tuple[tuple[float, float, float], float, dict[str, Any]]] = []
    n_known = int(is_known.sum())
    n_unknown = int(is_unknown.sum())
    for threshold in candidates:
        accepted = score >= float(threshold)
        correct_known = accepted & is_known & (pred == true)
        wrong_known = accepted & is_known & (pred != true)
        false_unknown = accepted & is_unknown
        accepted_n = int(accepted.sum())
        correct_n = int(correct_known.sum())
        precision = float(correct_n / accepted_n) if accepted_n else None
        known_accepted_n = int((accepted & is_known).sum())
        known_acc = float(correct_n / known_accepted_n) if known_accepted_n else None
        known_exact_coverage = float(correct_n / n_known) if n_known else 0.0
        unknown_rejection = float((~accepted & is_unknown).sum() / n_unknown) if n_unknown else 0.0
        unknown_false_rate = float(false_unknown.sum() / n_unknown) if n_unknown else 0.0
        row = {
            "threshold": float(threshold),
            "accepted_rows": accepted_n,
            "abstained_rows": int((~accepted).sum()),
            "accepted_correct_known": correct_n,
            "accepted_wrong_known": int(wrong_known.sum()),
            "false_specific_diagnoses_on_unclassified": int(false_unknown.sum()),
            "diagnosis_precision_all_accepted": precision,
            "known_selective_accuracy": known_acc,
            "known_exact_diagnosis_coverage": known_exact_coverage,
            "unclassified_error_rejection_recall": unknown_rejection,
            "false_specific_diagnosis_rate_on_unclassified": unknown_false_rate,
        }
        meets = (
            precision is not None
            and known_acc is not None
            and precision >= min_precision
            and unknown_rejection >= min_unknown_rejection
            and known_acc >= min_known_accuracy
            and known_exact_coverage >= min_known_coverage
        )
        row["meets_all_constraints"] = bool(meets)
        records.append(row)
        if meets:
            # Maximize exact known diagnoses retained. Tie-break with higher
            # global precision, higher unknown rejection, then higher threshold.
            key = (known_exact_coverage, precision, unknown_rejection)
            feasible.append((key, float(threshold), row))
    sweep = pd.DataFrame(records).sort_values(["known_exact_diagnosis_coverage", "threshold"], ascending=[False, True])
    if not feasible:
        return None, None, sweep
    feasible.sort(key=lambda item: (item[0], item[1]))
    _, selected_threshold, selected = feasible[-1]
    return selected_threshold, selected, sweep


def main() -> int:
    parser = argparse.ArgumentParser(description="Open-set confidence abstention evaluation for Adaptive Tutor AI's 12-class misconception model")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root")
    parser.add_argument("--model", type=Path, default=None, help="Optional misconception_baseline.joblib path")
    parser.add_argument("--minimum-diagnosis-precision", type=float, default=0.98,
                        help="Minimum precision among all emitted specific diagnoses (default 0.98)")
    parser.add_argument("--minimum-unclassified-rejection-recall", type=float, default=0.95,
                        help="Minimum fraction of unclassified_error rows rejected (default 0.95)")
    parser.add_argument("--minimum-known-selective-accuracy", type=float, default=0.98,
                        help="Minimum taxonomy accuracy among accepted diagnosed_single rows (default 0.98)")
    parser.add_argument("--minimum-known-coverage", type=float, default=0.80,
                        help="Minimum exact diagnosed_single rows retained / all known rows (default 0.80)")
    parser.add_argument("--acknowledge-synthetic-data", action="store_true")
    parser.add_argument("--record-user-approval-assumption", action="store_true")
    args = parser.parse_args()
    if not args.acknowledge_synthetic_data:
        parser.error("Prototype responses are synthetic; rerun with --acknowledge-synthetic-data.")
    for name in ["minimum_diagnosis_precision", "minimum_unclassified_rejection_recall", "minimum_known_selective_accuracy", "minimum_known_coverage"]:
        value = getattr(args, name)
        if not 0.0 < value <= 1.0:
            parser.error(f"--{name.replace('_', '-')} must be in (0, 1].")

    root = args.root.resolve()
    data_dir = root / "data" / "processed"
    diagnosis_path = data_dir / "misconception_diagnosis.csv"
    training_path = data_dir / "misconception_training.csv"
    master_path = data_dir / "responses_master.csv"
    model_path = args.model.resolve() if args.model else root / "artifacts" / "baseline_v0_3_0_20261117_171517" / "misconception_baseline.joblib"
    source_paths = [diagnosis_path, training_path, master_path, model_path]
    before_hashes = {str(p): sha256(p) for p in source_paths if p.is_file()}
    if len(before_hashes) != len(source_paths):
        missing = [str(p) for p in source_paths if not p.is_file()]
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))

    model_warnings: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bundle = joblib.load(model_path)
        model_warnings = [str(w.message) for w in caught]
    version_warnings = [w for w in model_warnings if "Trying to unpickle estimator" in w]
    if version_warnings:
        raise RuntimeError(
            f"scikit-learn version mismatch (runtime={sklearn.__version__}); run inside the project's matching .venv."
        )
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise ValueError("Expected a model bundle dictionary containing 'pipeline'.")
    if bundle.get("task") != "twelve_class_primary_misconception_diagnosis":
        raise ValueError(f"Unexpected model task: {bundle.get('task')}")
    if bundle.get("input_variant") != "answer_only" or bundle.get("input_column") != "input_answer_only":
        raise ValueError("This evaluator expects the answer_only misconception baseline.")
    bundle_labels = [str(x) for x in bundle.get("classes", [])]
    if bundle_labels != LABELS:
        raise ValueError("Bundle taxonomy labels/order do not match the expected 12-class list.")
    pipeline = bundle["pipeline"]
    if not hasattr(pipeline, "predict_proba"):
        raise ValueError("Misconception pipeline must expose predict_proba.")
    if [str(x) for x in pipeline.classes_] != LABELS:
        raise ValueError("Pipeline classes_ order does not match bundle classes.")

    diagnosis = read_csv(diagnosis_path, {
        "response_id", "question_id", "concept_id", "student_answer", "correctness_label",
        "diagnosis_status", "primary_misconception_id", "split", "review_status"
    }, "misconception_diagnosis.csv")
    training = read_csv(training_path, {
        "response_id", "question_id", "concept_id", "student_answer", "primary_misconception_id", "split", "review_status"
    }, "misconception_training.csv")
    master = read_csv(master_path, {
        "response_id", "question_id", "concept_id", "student_answer", "correctness_label", "split", "response_origin", "review_status"
    }, "responses_master.csv")

    data_summary = validate_sources(diagnosis, training, master)
    validation = diagnosis[diagnosis.split.astype(str) == "validation"].copy().reset_index(drop=True)
    test = diagnosis[diagnosis.split.astype(str) == "test_unseen_questions"].copy().reset_index(drop=True)
    if validation.empty or test.empty:
        raise ValueError("Validation or test split is empty.")

    val_probs_raw = np.asarray(pipeline.predict_proba(validation.student_answer.astype(str).tolist()), dtype=float)
    test_probs_raw = np.asarray(pipeline.predict_proba(test.student_answer.astype(str).tolist()), dtype=float)
    if val_probs_raw.shape != (len(validation), len(LABELS)) or test_probs_raw.shape != (len(test), len(LABELS)):
        raise ValueError(f"Unexpected prediction shapes: val={val_probs_raw.shape}, test={test_probs_raw.shape}")
    val_probs, val_row_sums = normalize_probability_rows(val_probs_raw, "validation")
    test_probs, test_row_sums = normalize_probability_rows(test_probs_raw, "test")

    threshold, selection, sweep = threshold_sweep(
        validation,
        val_probs,
        args.minimum_diagnosis_precision,
        args.minimum_unclassified_rejection_recall,
        args.minimum_known_selective_accuracy,
        args.minimum_known_coverage,
    )
    val_baseline_metrics, val_baseline_out = score_split(validation, val_probs, None, "validation_no_threshold")
    test_baseline_metrics, test_baseline_out = score_split(test, test_probs, None, "test_unseen_questions_no_threshold_exploratory")
    val_threshold_metrics = None
    val_threshold_out = None
    test_threshold_metrics = None
    test_threshold_out = None
    if threshold is not None:
        val_threshold_metrics, val_threshold_out = score_split(validation, val_probs, threshold, "validation_selected_threshold")
        test_threshold_metrics, test_threshold_out = score_split(test, test_probs, threshold, "test_unseen_questions_exploratory")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = root / "artifacts" / f"misconception_open_set_abstention_v0_3_0_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    sweep.to_csv(output_dir / "validation_open_set_threshold_sweep.csv", index=False, encoding="utf-8-sig")
    val_baseline_out.to_csv(output_dir / "validation_scores_no_threshold.csv", index=False, encoding="utf-8-sig")
    test_baseline_out.to_csv(output_dir / "test_scores_no_threshold_exploratory.csv", index=False, encoding="utf-8-sig")
    if val_threshold_out is not None:
        val_threshold_out.to_csv(output_dir / "validation_predictions_with_threshold.csv", index=False, encoding="utf-8-sig")
        test_threshold_out.to_csv(output_dir / "test_predictions_with_threshold_exploratory.csv", index=False, encoding="utf-8-sig")

    after_hashes = {str(p): sha256(p) for p in source_paths}
    if before_hashes != after_hashes:
        raise RuntimeError("Input data or model changed during read-only evaluation.")

    constraints = {
        "minimum_diagnosis_precision": args.minimum_diagnosis_precision,
        "minimum_unclassified_rejection_recall": args.minimum_unclassified_rejection_recall,
        "minimum_known_selective_accuracy": args.minimum_known_selective_accuracy,
        "minimum_known_exact_diagnosis_coverage": args.minimum_known_coverage,
    }
    report = {
        "status": "PASS" if threshold is not None else "NO_FEASIBLE_THRESHOLD",
        "task": "misconception_open_set_confidence_abstention",
        "created_at_local": datetime.now().astimezone().isoformat(),
        "output_dir": str(output_dir),
        "model_path": str(model_path),
        "model_summary": {
            "task": bundle.get("task"),
            "model_name": bundle.get("model_name"),
            "input_variant": bundle.get("input_variant"),
            "training_rows": bundle.get("training_rows"),
            "classes": LABELS,
            "runtime_scikit_learn": sklearn.__version__,
        },
        "evaluation_design": {
            "validation_includes_known_and_unclassified": True,
            "test_includes_known_and_unclassified": True,
            "known_status": STATUS_DIAGNOSED,
            "unknown_status": STATUS_UNKNOWN,
            "training_used_only_diagnosed_train_rows": True,
            "threshold_selection_split": "validation",
            "test_used_for_threshold_selection": False,
            "threshold_score": "maximum row-normalized raw predict_proba across the 12 taxonomy classes",
            "raw_scores_are_independently_calibrated": False,
            "threshold_selection_objective": "maximize exact known-diagnosis coverage subject to all configured precision, unknown-rejection, known-accuracy, and minimum-coverage constraints",
            "constraints": constraints,
        },
        "selected_threshold": None if threshold is None else float(threshold),
        "selected_validation_operating_point": selection,
        "validation_no_threshold_metrics": val_baseline_metrics,
        "test_no_threshold_metrics_exploratory": test_baseline_metrics,
        "validation_selected_threshold_metrics": val_threshold_metrics,
        "test_selected_threshold_metrics_exploratory": test_threshold_metrics,
        "probability_row_normalization": {
            "applied": True,
            "method": "divide each predict_proba row by its positive sum; preserves argmax and score ranking",
            "validation_raw_row_sum_diagnostics": val_row_sums,
            "test_raw_row_sum_diagnostics": test_row_sums,
        },
        "dataset_summary": data_summary,
        "project_review_assumption": {
            "user_directed_assumption_recorded": bool(args.record_user_approval_assumption),
            "source_review_status_preserved": {"pending_human_review": int((master.review_status.astype(str) == "pending_human_review").sum())},
        },
        "source_integrity": {
            "source_hashes_unchanged": True,
            "source_data_changed": False,
            "model_artifact_changed": False,
            "deployment_artifact_saved": False,
        },
        "outputs": {
            "threshold_sweep": str(output_dir / "validation_open_set_threshold_sweep.csv"),
            "validation_scores_no_threshold": str(output_dir / "validation_scores_no_threshold.csv"),
            "test_scores_no_threshold_exploratory": str(output_dir / "test_scores_no_threshold_exploratory.csv"),
            "validation_predictions_with_threshold": str(output_dir / "validation_predictions_with_threshold.csv") if threshold is not None else None,
            "test_predictions_with_threshold_exploratory": str(output_dir / "test_predictions_with_threshold_exploratory.csv") if threshold is not None else None,
        },
        "limitations": [
            "This is a synthetic-procedural prototype evaluation; it does not establish performance on real student responses.",
            "Raw LogisticRegression predict_proba maxima are ranking scores, not independently calibrated probabilities of a correct diagnosis.",
            "The existing unseen-question test split has been inspected previously; test metrics are exploratory, not a fresh blind final result.",
            "The configured precision, rejection-recall, and coverage constraints are engineering operating requirements, not validated clinical/educational standards.",
            "If no validation threshold meets all constraints, no threshold is selected or exported; the threshold sweep is provided for review.",
        ],
    }
    with (output_dir / "misconception_open_set_abstention_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=json_default)
    (output_dir / "MODEL_CARD_ADDENDUM.md").write_text(
        "# Misconception Open-Set Abstention — Evaluation Addendum\n\n"
        f"- Selected threshold: `{threshold}`\n"
        f"- Validation constraints: `{json.dumps(constraints, ensure_ascii=False)}`\n"
        "- Validation included both diagnosed_single and unclassified_error records.\n"
        "- Test is exploratory and was not used for threshold selection.\n"
        "- Raw predict_proba maxima are not independently calibrated probabilities.\n"
        "- No source data or model artifact was modified; no deployment bundle was saved.\n",
        encoding="utf-8",
    )

    summary = {
        "status": report["status"],
        "task": report["task"],
        "output_dir": str(output_dir),
        "validation_rows": len(validation),
        "validation_known_rows": int((validation.diagnosis_status.astype(str) == STATUS_DIAGNOSED).sum()),
        "validation_unclassified_rows": int((validation.diagnosis_status.astype(str) == STATUS_UNKNOWN).sum()),
        "threshold": threshold,
        "selected_validation_operating_point": selection,
        "test_exploratory": None if test_threshold_metrics is None else {
            "diagnosis_precision": test_threshold_metrics["accepted_diagnosis_precision_all_rows"],
            "known_exact_diagnosis_coverage": test_threshold_metrics["known_exact_diagnosis_coverage"],
            "unclassified_error_rejection_recall": test_threshold_metrics["unclassified_error_rejection_recall"],
            "false_specific_diagnoses_on_unclassified": test_threshold_metrics["false_specific_diagnoses_on_unclassified"],
            "abstained_rows": test_threshold_metrics["abstained_rows"],
            "rows": test_threshold_metrics["rows"],
        },
        "source_data_changed": False,
        "model_artifact_changed": False,
        "deployment_artifact_saved": False,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=json_default))
    return 0 if threshold is not None else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
