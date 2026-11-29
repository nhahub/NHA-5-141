#!/usr/bin/env python3
"""Evaluate confidence-based abstention for the 12-class misconception model.

The saved baseline model is loaded read-only. A single max-class-probability
threshold is selected on the validation split, then applied once to the
existing test split. No model fitting or threshold tuning uses test labels.

Important: predict_proba outputs are treated as raw model probability scores,
not guaranteed calibrated confidence probabilities.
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
    log_loss,
    precision_score,
    recall_score,
)

EXPECTED_LABELS = [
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
EXPECTED_SPLIT_COUNTS = {"train": 2520, "validation": 540, "test_unseen_questions": 540}
ABSTAIN = "ABSTAIN_LOW_CONFIDENCE"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path, required: set[str], label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    df = pd.read_csv(path, keep_default_na=False)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{label} missing columns: {sorted(missing)}")
    return df


def metric_pack(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict[str, Any]:
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0
        ),
        "confusion_matrix_labels": labels,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def normalize_probability_rows(probs: np.ndarray, split_name: str) -> tuple[np.ndarray, dict[str, float]]:
    """Remove tiny floating-point row-sum drift before probability metrics.

    Some scikit-learn versions use a stricter row-sum check in log_loss than
    a general np.allclose check. Normalizing each nonnegative, positive-sum row
    avoids misleading warnings without changing class ranking.
    """
    row_sums = np.sum(probs, axis=1, keepdims=True)
    if not np.isfinite(row_sums).all() or (row_sums <= 0).any():
        raise ValueError(f"Invalid probability row sums in {split_name}.")
    diagnostics = {
        "minimum_raw_row_sum": float(row_sums.min()),
        "maximum_raw_row_sum": float(row_sums.max()),
        "maximum_absolute_raw_row_sum_deviation": float(np.max(np.abs(row_sums - 1.0))),
    }
    normalized = probs / row_sums
    if not np.isfinite(normalized).all() or not np.allclose(normalized.sum(axis=1), 1.0, atol=1e-12, rtol=0.0):
        raise ValueError(f"Probability row normalization failed in {split_name}.")
    return normalized, diagnostics


def top_label_ece(y_true: list[str], pred_labels: np.ndarray, confidence: np.ndarray, bins: int = 10) -> float:
    correct = (np.asarray(y_true, dtype=object) == pred_labels).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for i in range(bins):
        if i == bins - 1:
            mask = (confidence >= edges[i]) & (confidence <= edges[i + 1])
        else:
            mask = (confidence >= edges[i]) & (confidence < edges[i + 1])
        if mask.any():
            ece += float(mask.mean()) * abs(float(confidence[mask].mean()) - float(correct[mask].mean()))
    return float(ece)


def probability_diagnostics(y_true: list[str], pred_labels: np.ndarray, probs: np.ndarray, labels: list[str]) -> dict[str, Any]:
    conf = probs.max(axis=1)
    y_index = {label: i for i, label in enumerate(labels)}
    target = np.zeros_like(probs, dtype=float)
    for i, label in enumerate(y_true):
        target[i, y_index[label]] = 1.0
    return {
        "top_class_probability_mean": float(conf.mean()),
        "top_class_probability_median": float(np.median(conf)),
        "top_class_probability_min": float(conf.min()),
        "top_class_probability_quantiles": {
            str(q): float(np.quantile(conf, q)) for q in [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
        },
        "top_two_margin_mean": float(np.mean(np.sort(probs, axis=1)[:, -1] - np.sort(probs, axis=1)[:, -2])),
        "multiclass_brier_score": float(np.mean(np.sum((probs - target) ** 2, axis=1))),
        "top_label_ece_10_bins": top_label_ece(y_true, pred_labels, conf, bins=10),
        "log_loss": float(log_loss(y_true, probs, labels=labels)),
        "probability_semantics": "raw LogisticRegression predict_proba scores; not independently calibrated in this experiment",
    }


def choose_threshold(
    y_true: list[str],
    pred_labels: np.ndarray,
    confidence: np.ndarray,
    labels: list[str],
    min_selective_accuracy: float,
) -> tuple[float, dict[str, Any], pd.DataFrame]:
    # Candidate boundaries are observed validation scores. Keeping >= threshold
    # defines the accepted set. For tied scores, all tied examples stay together.
    thresholds = np.unique(confidence)
    rows: list[dict[str, Any]] = []
    best: tuple[float, float, float] | None = None
    best_threshold: float | None = None
    best_metrics: dict[str, Any] | None = None
    y_arr = np.asarray(y_true, dtype=object)
    pred_arr = np.asarray(pred_labels, dtype=object)
    for threshold in thresholds:
        keep = confidence >= float(threshold)
        coverage = float(keep.mean())
        if not keep.any():
            continue
        selective_accuracy = float((pred_arr[keep] == y_arr[keep]).mean())
        accepted = int(keep.sum())
        correct = int((pred_arr[keep] == y_arr[keep]).sum())
        row = {
            "threshold": float(threshold),
            "accepted_rows": accepted,
            "abstained_rows": int((~keep).sum()),
            "coverage": coverage,
            "selective_accuracy": selective_accuracy,
            "selective_error_rate": 1.0 - selective_accuracy,
            "correct_accepted_rows": correct,
            "meets_minimum_selective_accuracy": selective_accuracy >= min_selective_accuracy,
        }
        rows.append(row)
        if selective_accuracy >= min_selective_accuracy:
            # Maximize coverage. Ties prefer the higher threshold (more cautious).
            key = (coverage, selective_accuracy, float(threshold))
            if best is None or key > best:
                best = key
                best_threshold = float(threshold)
                best_metrics = row

    sweep = pd.DataFrame(rows).sort_values(["coverage", "threshold"], ascending=[False, True])
    if best_threshold is None or best_metrics is None:
        max_acc = float(sweep.selective_accuracy.max()) if not sweep.empty else math.nan
        raise ValueError(
            "No validation threshold satisfies the requested selective-accuracy constraint "
            f"({min_selective_accuracy:.4f}); best achievable selective accuracy={max_acc:.4f}. "
            "Do not choose a threshold from test. Review the model or lower the validation constraint explicitly."
        )
    return best_threshold, best_metrics, sweep


def score_after_abstention(
    df: pd.DataFrame,
    y_true: list[str],
    pred_labels: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    labels: list[str],
    split_name: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    confidence = probs.max(axis=1)
    accepted = confidence >= threshold
    final_pred = np.where(accepted, pred_labels, ABSTAIN)
    y_arr = np.asarray(y_true, dtype=object)
    correct_accepted = accepted & (pred_labels == y_arr)
    covered_accuracy = float((pred_labels[accepted] == y_arr[accepted]).mean()) if accepted.any() else None
    # Abstentions count as misses for the requested taxonomy classes.
    f1_with_abstentions = float(
        f1_score(y_true, final_pred, labels=labels, average="macro", zero_division=0)
    )
    out_metrics: dict[str, Any] = {
        "split": split_name,
        "rows": int(len(df)),
        "threshold": float(threshold),
        "accepted_rows": int(accepted.sum()),
        "abstained_rows": int((~accepted).sum()),
        "coverage": float(accepted.mean()),
        "selective_accuracy_among_accepted": covered_accuracy,
        "selective_error_rate_among_accepted": (1.0 - covered_accuracy) if covered_accuracy is not None else None,
        "correct_accepted_rows": int(correct_accepted.sum()),
        "exact_correct_diagnosis_rate_over_all_rows": float(correct_accepted.mean()),
        "taxonomy_macro_f1_abstentions_count_as_misses": f1_with_abstentions,
        "base_classifier_accuracy_before_abstention": float(accuracy_score(y_true, pred_labels)),
        "base_classifier_macro_f1_before_abstention": float(f1_score(y_true, pred_labels, labels=labels, average="macro", zero_division=0)),
        "probability_diagnostics": probability_diagnostics(y_true, pred_labels, probs, labels),
    }

    class_rows: list[dict[str, Any]] = []
    for label in labels:
        class_mask = y_arr == label
        class_keep = accepted & class_mask
        n_class = int(class_mask.sum())
        n_accepted = int(class_keep.sum())
        n_correct = int((correct_accepted & class_mask).sum())
        class_rows.append({
            "split": split_name,
            "class_label": label,
            "support": n_class,
            "accepted": n_accepted,
            "abstained": n_class - n_accepted,
            "coverage": float(n_accepted / n_class) if n_class else None,
            "correct_accepted": n_correct,
            "recall_over_all_class_rows_abstentions_as_misses": float(n_correct / n_class) if n_class else None,
            "selective_accuracy_within_class": float(n_correct / n_accepted) if n_accepted else None,
        })

    pred_frame = pd.DataFrame({
        "response_id": df.response_id.astype(str).to_numpy(),
        "question_id": df.question_id.astype(str).to_numpy(),
        "concept_id": df.concept_id.astype(str).to_numpy(),
        "true_label": y_arr,
        "predicted_label_before_abstention": pred_labels.astype(str),
        "top_class_probability_raw": confidence,
        "second_class_probability_raw": np.sort(probs, axis=1)[:, -2],
        "top_two_margin": np.sort(probs, axis=1)[:, -1] - np.sort(probs, axis=1)[:, -2],
        "threshold": float(threshold),
        "accepted": accepted,
        "final_prediction": final_pred,
        "was_correct_if_accepted": correct_accepted,
    })
    # Preserve a template column if the source data contains one.
    for candidate in ["template_id", "answer_template_id", "template_family"]:
        if candidate in df.columns:
            pred_frame[candidate] = df[candidate].astype(str).to_numpy()
            break

    return out_metrics | {"per_class": class_rows}, pred_frame


def grouped_metrics(pred: pd.DataFrame, group_col: str) -> pd.DataFrame:
    rows = []
    for group_value, group in pred.groupby(group_col, dropna=False):
        accepted = group.accepted.astype(bool)
        covered = group.loc[accepted]
        selective_accuracy = float(covered.was_correct_if_accepted.astype(bool).mean()) if len(covered) else None
        rows.append({
            group_col: str(group_value),
            "rows": int(len(group)),
            "accepted": int(accepted.sum()),
            "abstained": int((~accepted).sum()),
            "coverage": float(accepted.mean()),
            "selective_accuracy": selective_accuracy,
            "correct_accepted": int(group.was_correct_if_accepted.astype(bool).sum()),
            "exact_correct_rate_over_all": float(group.was_correct_if_accepted.astype(bool).mean()),
        })
    return pd.DataFrame(rows).sort_values(group_col)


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate validation-selected confidence abstention for the misconception model")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root")
    parser.add_argument("--model", type=Path, default=None, help="Optional path to misconception_baseline.joblib")
    parser.add_argument("--minimum-validation-selective-accuracy", type=float, default=0.98,
                        help="Minimum accepted-row accuracy required when selecting the validation threshold (default: 0.98)")
    parser.add_argument("--acknowledge-synthetic-data", action="store_true")
    parser.add_argument("--record-user-approval-assumption", action="store_true")
    args = parser.parse_args()

    if not args.acknowledge_synthetic_data:
        parser.error("Prototype data are synthetic. Re-run with --acknowledge-synthetic-data.")
    if not 0.0 < args.minimum_validation_selective_accuracy <= 1.0:
        parser.error("--minimum-validation-selective-accuracy must be in (0, 1].")

    root = args.root.resolve()
    data_dir = root / "data" / "processed"
    model_path = args.model.resolve() if args.model else root / "artifacts" / "baseline_v0_3_0_20261117_171517" / "misconception_baseline.joblib"
    diagnosis_path = data_dir / "misconception_training.csv"
    master_path = data_dir / "responses_master.csv"
    source_paths = [model_path, diagnosis_path, master_path]
    before_hashes = {str(p): sha256(p) for p in source_paths if p.is_file()}

    if len(before_hashes) != len(source_paths):
        missing = [str(p) for p in source_paths if not p.is_file()]
        raise FileNotFoundError("Missing required input files:\n" + "\n".join(missing))

    model_warnings: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bundle = joblib.load(model_path)
        model_warnings = [str(w.message) for w in caught]
    version_warnings = [w for w in model_warnings if "Trying to unpickle estimator" in w]
    if version_warnings:
        raise RuntimeError(
            "The model bundle was saved with a different scikit-learn version. "
            f"Current runtime={sklearn.__version__}. Run inside the project's matching .venv. "
            f"Warnings: {version_warnings[:2]}"
        )
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise ValueError("Unexpected model bundle structure: expected a dictionary with 'pipeline'.")
    if bundle.get("task") != "twelve_class_primary_misconception_diagnosis":
        raise ValueError(f"Unexpected task in model bundle: {bundle.get('task')}")
    if bundle.get("input_variant") != "answer_only" or bundle.get("input_column") != "input_answer_only":
        raise ValueError("This evaluator expects the saved misconception baseline to use answer_only / input_answer_only.")
    labels = [str(x) for x in bundle.get("classes", [])]
    if labels != EXPECTED_LABELS:
        raise ValueError("Model class ordering or taxonomy differs from the expected 12-class taxonomy.")
    pipeline = bundle["pipeline"]
    if not hasattr(pipeline, "predict_proba"):
        raise ValueError("The misconception model does not expose predict_proba; confidence abstention cannot run.")

    diagnosis = read_csv(
        diagnosis_path,
        {"response_id", "question_id", "concept_id", "student_answer", "primary_misconception_id", "split", "review_status"},
        "misconception_training.csv",
    )
    master = read_csv(
        master_path,
        {"response_id", "question_id", "concept_id", "student_answer", "primary_misconception_id", "split", "response_origin", "review_status"},
        "responses_master.csv",
    )

    if diagnosis.response_id.astype(str).duplicated().any() or master.response_id.astype(str).duplicated().any():
        raise ValueError("Duplicate response_id found in source files.")
    if set(diagnosis.split.astype(str)) != set(EXPECTED_SPLIT_COUNTS):
        raise ValueError(f"Unexpected split values: {sorted(set(diagnosis.split.astype(str)))}")
    observed_counts = diagnosis.split.astype(str).value_counts().to_dict()
    if observed_counts != EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Unexpected misconception split counts: {observed_counts}")
    if set(diagnosis.primary_misconception_id.astype(str)) != set(labels):
        raise ValueError("Source label set does not match the model's 12 classes.")
    if set(diagnosis.review_status.astype(str)) != {"pending_human_review"}:
        raise ValueError("Unexpected source review_status; refusing to silently reinterpret source metadata.")
    if set(master.response_origin.astype(str)) != {"synthetic_procedural"}:
        raise ValueError("Expected all source responses to be synthetic_procedural.")
    if set(master.review_status.astype(str)) != {"pending_human_review"}:
        raise ValueError("Expected source master review_status to remain pending_human_review.")

    master_index = master.set_index(master.response_id.astype(str), drop=False)
    if not set(diagnosis.response_id.astype(str)).issubset(set(master_index.index)):
        raise ValueError("Some misconception response IDs are missing from responses_master.csv.")
    diag_index = diagnosis.set_index(diagnosis.response_id.astype(str), drop=False)
    matched_master = master_index.loc[diag_index.index]
    for col in ["question_id", "concept_id", "student_answer", "primary_misconception_id", "split"]:
        left = diag_index[col].astype(str).to_numpy()
        right = matched_master[col].astype(str).to_numpy()
        if not np.array_equal(left, right):
            raise ValueError(f"misconception_training.{col} does not match responses_master.csv.")

    # Validate class-specific split support and taxonomy-to-concept alignment.
    for split_name, expected_per_class in [("train", 210), ("validation", 45), ("test_unseen_questions", 45)]:
        sub = diagnosis[diagnosis.split.astype(str) == split_name]
        counts = sub.primary_misconception_id.astype(str).value_counts().to_dict()
        if counts != {label: expected_per_class for label in labels}:
            raise ValueError(f"Unexpected per-class counts in {split_name}: {counts}")
    prefix_to_concept = {"GD": "GD_01", "OG": "OG_01", "RC": "RC_01", "TV": "TV_01"}
    for row in diagnosis[["concept_id", "primary_misconception_id"]].itertuples(index=False):
        prefix = str(row.primary_misconception_id).split("_", 1)[0]
        if prefix_to_concept.get(prefix) != str(row.concept_id):
            raise ValueError(f"Misconception/concept alignment error: {row.primary_misconception_id} vs {row.concept_id}")

    val = diagnosis[diagnosis.split.astype(str) == "validation"].copy().reset_index(drop=True)
    test = diagnosis[diagnosis.split.astype(str) == "test_unseen_questions"].copy().reset_index(drop=True)
    train_ids = set(diagnosis.loc[diagnosis.split.astype(str) == "train", "response_id"].astype(str))
    val_ids = set(val.response_id.astype(str))
    test_ids = set(test.response_id.astype(str))
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise ValueError("Response ID overlap detected across train/validation/test.")

    # answer_only is exactly student_answer in the baseline trainer.
    x_val = val.student_answer.astype(str).tolist()
    x_test = test.student_answer.astype(str).tolist()
    y_val = val.primary_misconception_id.astype(str).tolist()
    y_test = test.primary_misconception_id.astype(str).tolist()

    val_probs = np.asarray(pipeline.predict_proba(x_val), dtype=float)
    test_probs = np.asarray(pipeline.predict_proba(x_test), dtype=float)
    if val_probs.shape != (len(val), len(labels)) or test_probs.shape != (len(test), len(labels)):
        raise ValueError(f"Unexpected probability shape: validation={val_probs.shape}, test={test_probs.shape}")
    if not np.isfinite(val_probs).all() or not np.isfinite(test_probs).all():
        raise ValueError("Non-finite probability values found.")
    if (val_probs < -1e-8).any() or (test_probs < -1e-8).any():
        raise ValueError("Negative predicted probabilities found.")
    if not np.allclose(val_probs.sum(axis=1), 1.0, atol=1e-5) or not np.allclose(test_probs.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Predicted probability rows do not sum to 1.")

    # Normalize only tiny numerical row-sum drift before log-loss and other
    # probability diagnostics. This does not change argmax class predictions.
    val_probs, val_probability_sum_diagnostics = normalize_probability_rows(val_probs, "validation")
    test_probs, test_probability_sum_diagnostics = normalize_probability_rows(test_probs, "test")

    model_classes = [str(x) for x in pipeline.classes_]
    if model_classes != labels:
        raise ValueError("Pipeline classes_ order differs from bundle class order.")
    val_idx = np.argmax(val_probs, axis=1)
    test_idx = np.argmax(test_probs, axis=1)
    val_pred = np.asarray([labels[i] for i in val_idx], dtype=object)
    test_pred = np.asarray([labels[i] for i in test_idx], dtype=object)
    val_conf = val_probs.max(axis=1)
    test_conf = test_probs.max(axis=1)

    threshold, selection, threshold_sweep = choose_threshold(
        y_val, val_pred, val_conf, labels, args.minimum_validation_selective_accuracy
    )
    val_metrics, val_predictions = score_after_abstention(val, y_val, val_pred, val_probs, threshold, labels, "validation")
    test_metrics, test_predictions = score_after_abstention(test, y_test, test_pred, test_probs, threshold, labels, "test_unseen_questions_exploratory")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = root / "artifacts" / f"misconception_confidence_abstention_v0_3_0_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    val_predictions.to_csv(output_dir / "validation_confidence_predictions.csv", index=False, encoding="utf-8-sig")
    test_predictions.to_csv(output_dir / "test_confidence_predictions_exploratory.csv", index=False, encoding="utf-8-sig")
    threshold_sweep.to_csv(output_dir / "validation_threshold_sweep.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(val_metrics["per_class"]).to_csv(output_dir / "validation_metrics_by_class.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(test_metrics["per_class"]).to_csv(output_dir / "test_metrics_by_class_exploratory.csv", index=False, encoding="utf-8-sig")
    grouped_metrics(test_predictions, "concept_id").to_csv(output_dir / "test_metrics_by_concept_exploratory.csv", index=False, encoding="utf-8-sig")
    template_col = next((c for c in ["template_id", "answer_template_id", "template_family"] if c in test_predictions.columns), None)
    if template_col:
        grouped_metrics(test_predictions, template_col).to_csv(output_dir / "test_metrics_by_template_exploratory.csv", index=False, encoding="utf-8-sig")

    after_hashes = {str(p): sha256(p) for p in source_paths}
    if before_hashes != after_hashes:
        raise RuntimeError("One or more source/model files changed during this read-only evaluation.")

    report = {
        "status": "PASS",
        "task": "misconception_classifier_validation_selected_confidence_abstention",
        "created_at_local": datetime.now().astimezone().isoformat(),
        "output_dir": str(output_dir),
        "model_path": str(model_path),
        "model_summary": {
            "task": bundle.get("task"),
            "model_name": bundle.get("model_name"),
            "input_variant": bundle.get("input_variant"),
            "training_rows": bundle.get("training_rows"),
            "classes": labels,
            "runtime_scikit_learn": sklearn.__version__,
        },
        "selection": {
            "score": "maximum raw predict_proba among 12 classes",
            "threshold": threshold,
            "method": "maximize validation coverage subject to minimum validation selective accuracy",
            "minimum_validation_selective_accuracy": args.minimum_validation_selective_accuracy,
            "selected_validation_metrics": selection,
            "selection_used_test": False,
            "threshold_is_calibrated_probability": False,
            "interpretation": "The threshold applies to raw LogisticRegression predict_proba scores; it is not a guarantee of real-world correctness probability.",
        },
        "probability_row_sum_normalization": {
            "applied": True,
            "method": "divide each predict_proba row by its positive row sum",
            "validation_raw_row_sum_diagnostics": val_probability_sum_diagnostics,
            "test_raw_row_sum_diagnostics": test_probability_sum_diagnostics,
            "purpose": "remove floating-point row-sum drift before sklearn probability metrics; class ranking is unchanged",
        },
        "validation_metrics": val_metrics,
        "test_metrics_exploratory": test_metrics,
        "dataset_summary": {
            "misconception_rows": int(len(diagnosis)),
            "split_counts": observed_counts,
            "validation_rows": int(len(val)),
            "test_rows": int(len(test)),
            "per_class_validation_support": 45,
            "per_class_test_support": 45,
            "response_origin_distribution": master.response_origin.astype(str).value_counts().to_dict(),
            "source_review_status_distribution": master.review_status.astype(str).value_counts().to_dict(),
        },
        "source_integrity": {
            "response_ids_disjoint_across_splits": True,
            "diagnosis_source_matches_master": True,
            "taxonomy_concept_alignment": True,
            "source_hashes_unchanged": True,
            "source_data_changed": False,
            "model_artifact_changed": False,
        },
        "project_review_assumption": {
            "user_directed_assumption_recorded": bool(args.record_user_approval_assumption),
            "source_review_status_preserved": {"pending_human_review": int((master.review_status.astype(str) == "pending_human_review").sum())},
        },
        "outputs": {
            "validation_predictions": str(output_dir / "validation_confidence_predictions.csv"),
            "test_predictions_exploratory": str(output_dir / "test_confidence_predictions_exploratory.csv"),
            "validation_threshold_sweep": str(output_dir / "validation_threshold_sweep.csv"),
            "validation_metrics_by_class": str(output_dir / "validation_metrics_by_class.csv"),
            "test_metrics_by_class_exploratory": str(output_dir / "test_metrics_by_class_exploratory.csv"),
            "test_metrics_by_concept_exploratory": str(output_dir / "test_metrics_by_concept_exploratory.csv"),
        },
        "controls": {
            "model_retrained": False,
            "threshold_selected_using_validation_only": True,
            "test_used_for_threshold_selection": False,
            "test_set_status": "exploratory_reused_test_not_fresh_blind_final_test",
            "test_labels_used_only_after_predictions_for_scoring": True,
            "source_data_changed": False,
            "model_artifact_changed": False,
            "deployment_artifact_saved": False,
        },
        "limitations": [
            "LogisticRegression predict_proba values are raw model scores and were not separately calibrated in this experiment.",
            "Probability rows are normalized for numerical consistency before log-loss and probability diagnostics; this does not constitute probability calibration.",
            "The validation threshold is selected and reported on the same validation set; use a future untouched set for independent verification.",
            "The existing test split has already been inspected in previous project evaluations; this test result is exploratory, not a fresh blind final test.",
            "Responses remain synthetic_procedural; this evaluation does not establish performance on real students.",
            "This experiment evaluates the 12-class classifier on the true diagnosed_single subset in isolation; end-to-end routing must be re-evaluated after integrating the threshold.",
        ],
    }
    with (output_dir / "misconception_confidence_abstention_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=json_default)

    (output_dir / "MODEL_CARD_ADDENDUM.md").write_text(
        "# Misconception Confidence Abstention — Evaluation Addendum\n\n"
        f"- Base model: {bundle.get('model_name')} ({bundle.get('input_variant')})\n"
        f"- Threshold: `{threshold:.8f}`\n"
        f"- Selection: maximize Validation coverage subject to selective accuracy >= {args.minimum_validation_selective_accuracy:.4f}\n"
        "- Score semantics: raw LogisticRegression `predict_proba`, not independently calibrated confidence.\n"
        "- No model or source data was modified; no deployment artifact was saved.\n"
        "- Existing test metrics are exploratory because this test split was previously inspected.\n"
        "- Responses remain synthetic; real-student generalization is not established.\n",
        encoding="utf-8",
    )

    print(json.dumps({
        "status": "PASS",
        "task": report["task"],
        "output_dir": str(output_dir),
        "threshold": threshold,
        "validation": {
            "coverage": val_metrics["coverage"],
            "selective_accuracy": val_metrics["selective_accuracy_among_accepted"],
            "macro_f1_with_abstentions_as_misses": val_metrics["taxonomy_macro_f1_abstentions_count_as_misses"],
        },
        "test_exploratory": {
            "coverage": test_metrics["coverage"],
            "selective_accuracy": test_metrics["selective_accuracy_among_accepted"],
            "exact_correct_diagnosis_rate_over_all_rows": test_metrics["exact_correct_diagnosis_rate_over_all_rows"],
            "macro_f1_with_abstentions_as_misses": test_metrics["taxonomy_macro_f1_abstentions_count_as_misses"],
            "abstained_rows": test_metrics["abstained_rows"],
        },
        "source_data_changed": False,
        "model_artifact_changed": False,
        "deployment_artifact_saved": False,
    }, ensure_ascii=False, indent=2, default=json_default))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
