#!/usr/bin/env python3
"""Evaluate one fixed, globally calibrated Diagnosis Eligibility Gate.

Selected fixed candidate:
  LinearSVC + question_answer text + class_weight=balanced

Why this candidate:
  It is effectively tied for mean validation Macro-F1 with the top candidate,
  while showing a better worst-fold score and slightly lower fold-to-fold spread.

Protocol:
- Replays the existing deterministic five-fold unseen-template layout.
- Fits one fixed candidate per fold using only original train rows.
- Uses CalibratedClassifierCV(sigmoid/Platt) with internal stratified CV inside
  each training partition; validation/test rows never fit the calibrator.
- Pools the five disjoint validation-template predictions to choose ONE global
  probability threshold, constrained by diagnosed_single recall >= configured min.
- Applies that one threshold to the five outer test partitions.
- Checks test response IDs/fold assignments against the prior OOF file, but does
  not use prior labels/predictions for fitting or threshold selection.

This is an exploratory global-calibration diagnostic. The existing outer test
was previously inspected in the project workflow, so it is not a fresh final
blind test and this script does not promote a deployment artifact.
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold

import train_diagnosis_eligibility_gate as gate
import evaluate_diagnosis_gate_unseen_template as unseen

DIAG = "diagnosed_single"
ABSTAIN = "unclassified_error"
LABELS = [DIAG, ABSTAIN]
MODEL_NAME = "linear_svc"
INPUT_VARIANT = "question_answer"
CLASS_WEIGHT = "balanced"
CALIBRATION_METHOD = "sigmoid"
CALIBRATION_FOLDS = 5


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def build_calibrated_pipeline():
    """Build a calibrated LinearSVC, compatible with old/new sklearn APIs."""
    base = gate.build_pipeline(MODEL_NAME, CLASS_WEIGHT)
    params = inspect.signature(CalibratedClassifierCV).parameters
    kwargs: dict[str, Any] = {
        "method": CALIBRATION_METHOD,
        "cv": StratifiedKFold(
            n_splits=CALIBRATION_FOLDS,
            shuffle=True,
            random_state=gate.RANDOM_STATE,
        ),
    }
    if "estimator" in params:
        kwargs["estimator"] = base
    else:  # scikit-learn versions before estimator= rename
        kwargs["base_estimator"] = base
    if "ensemble" in params:
        kwargs["ensemble"] = True
    return CalibratedClassifierCV(**kwargs)


def diagnosed_probability(model, frame: pd.DataFrame) -> np.ndarray:
    x = gate.build_text(frame, INPUT_VARIANT)
    classes = [str(v) for v in model.classes_]
    if DIAG not in classes or ABSTAIN not in classes:
        raise ValueError(f"Unexpected calibrated-model classes: {classes}")
    probabilities = np.asarray(model.predict_proba(x), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(classes):
        raise ValueError(f"Unexpected predict_proba shape: {probabilities.shape}")
    scores = probabilities[:, classes.index(DIAG)]
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Calibrated probabilities must be finite and within [0, 1]")
    return scores


def predictions_from_threshold(scores: np.ndarray, threshold: float) -> np.ndarray:
    return np.where(np.asarray(scores, dtype=float) >= threshold, DIAG, ABSTAIN)


def threshold_sweep(y_true: list[str], scores: np.ndarray) -> list[dict[str, float | int]]:
    values = np.asarray(scores, dtype=float)
    unique = np.unique(values)
    if unique.size == 0:
        raise ValueError("No validation scores available for threshold selection")
    thresholds = [float(np.nextafter(unique[0], -np.inf))]
    thresholds.extend(float(a + (b - a) / 2.0) for a, b in zip(unique[:-1], unique[1:]))
    thresholds.append(float(np.nextafter(unique[-1], np.inf)))

    y = np.asarray(y_true, dtype=str)
    rows: list[dict[str, float | int]] = []
    for threshold in thresholds:
        pred = predictions_from_threshold(values, threshold)
        d_total = max(1, int(np.sum(y == DIAG)))
        u_total = max(1, int(np.sum(y == ABSTAIN)))
        d_recall = float(np.sum((y == DIAG) & (pred == DIAG)) / d_total)
        u_recall = float(np.sum((y == ABSTAIN) & (pred == ABSTAIN)) / u_total)
        u_precision = float(
            np.sum((y == ABSTAIN) & (pred == ABSTAIN))
            / max(1, int(np.sum(pred == ABSTAIN)))
        )
        metrics = gate.calculate_metrics(y.tolist(), pred.tolist())
        rows.append({
            "threshold": float(threshold),
            "diagnosed_single_recall": d_recall,
            "unclassified_error_recall": u_recall,
            "unclassified_error_precision": u_precision,
            "macro_f1": float(metrics["macro_f1"]),
            "balanced_accuracy": float(metrics["balanced_accuracy"]),
            "accuracy": float(metrics["accuracy"]),
            "predicted_diagnosed_single": int(np.sum(pred == DIAG)),
            "predicted_unclassified_error": int(np.sum(pred == ABSTAIN)),
            "diagnosed_false_abstentions": int(np.sum((y == DIAG) & (pred == ABSTAIN))),
            "unclassified_false_diagnoses": int(np.sum((y == ABSTAIN) & (pred == DIAG))),
        })
    return rows


def choose_threshold(rows: list[dict[str, float | int]], min_diagnosed_recall: float) -> dict[str, float | int]:
    eligible = [r for r in rows if float(r["diagnosed_single_recall"]) >= min_diagnosed_recall]
    if not eligible:
        raise RuntimeError("No threshold satisfied the diagnosed_single recall constraint")
    # Risk-aware: maximize unclassified_error recall while protecting diagnosed recall.
    return max(
        eligible,
        key=lambda r: (
            float(r["unclassified_error_recall"]),
            float(r["diagnosed_single_recall"]),
            float(r["macro_f1"]),
            float(r["unclassified_error_precision"]),
            -float(r["threshold"]),
        ),
    )


def metrics_block(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    metrics = gate.calculate_metrics(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    return {
        "rows": int(len(y_true)),
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "weighted_f1": float(metrics["weighted_f1"]),
        "balanced_accuracy": float(metrics["balanced_accuracy"]),
        "classification_report": metrics["classification_report"],
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": cm.tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a fixed, globally calibrated Diagnosis Gate")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root")
    parser.add_argument("--run-dir", type=Path, required=True, help="Existing unseen-template evaluation folder")
    parser.add_argument("--acknowledge-synthetic-data", action="store_true")
    parser.add_argument("--record-user-approval-assumption", action="store_true")
    parser.add_argument("--min-diagnosed-recall", type=float, default=0.95)
    args = parser.parse_args()

    if not args.acknowledge_synthetic_data:
        parser.error("Pass --acknowledge-synthetic-data because source response text is synthetic_procedural")
    if not (0.0 < args.min_diagnosed_recall <= 1.0):
        parser.error("--min-diagnosed-recall must be in (0, 1]")

    root = args.root.resolve()
    run_dir = args.run_dir if args.run_dir.is_absolute() else root / args.run_dir
    run_dir = run_dir.resolve()
    prior_oof_path = run_dir / "diagnosis_gate_unseen_template_oof_predictions.csv"
    if not prior_oof_path.is_file():
        raise FileNotFoundError(f"Prior OOF file not found: {prior_oof_path}")
    prior_oof = read_csv(prior_oof_path)
    required_prior = {"fold", "response_id", "true_status", "predicted_status", "template_id"}
    if not required_prior.issubset(prior_oof.columns):
        raise ValueError(f"Prior OOF file missing columns: {sorted(required_prior - set(prior_oof.columns))}")

    data, master, templates, input_summary = unseen.prepare_data(root)
    pairs = [templates[i:i + 2] for i in range(0, 10, 2)]
    if len(pairs) != 5:
        raise RuntimeError("Expected exactly five deterministic two-template pairs")

    output_dir = run_dir / f"global_calibration_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=False)

    validation_records: list[pd.DataFrame] = []
    test_records: list[pd.DataFrame] = []
    fold_summaries: list[dict[str, Any]] = []
    validation_templates_seen: list[str] = []
    test_templates_seen: list[str] = []

    for i in range(5):
        test_templates = pairs[i]
        validation_templates = pairs[(i + 1) % 5]
        train_templates = [t for t in templates if t not in set(test_templates) | set(validation_templates)]
        fold_name = f"fold_{i + 1}"

        train = data[data.template_id.isin(train_templates) & data.split.eq("train")].copy()
        validation = data[data.template_id.isin(validation_templates) & data.split.eq("validation")].copy()
        test = data[data.template_id.isin(test_templates) & data.split.eq("test_unseen_questions")].copy()
        for name, frame, split_name in [
            ("train", train, "train"),
            ("validation", validation, "validation"),
            ("test", test, "test_unseen_questions"),
        ]:
            if frame.empty or set(frame.diagnosis_status.astype(str)) != gate.ALLOWED_STATUSES:
                raise ValueError(f"Invalid {name} partition in {fold_name}")
            if set(frame.split.astype(str)) != {split_name}:
                raise ValueError(f"Incorrect split role in {name} partition of {fold_name}")
        if train.response_id.astype(str).isin(validation.response_id.astype(str)).any():
            raise ValueError(f"Train/validation response overlap in {fold_name}")
        if train.response_id.astype(str).isin(test.response_id.astype(str)).any():
            raise ValueError(f"Train/test response overlap in {fold_name}")
        if validation.response_id.astype(str).isin(test.response_id.astype(str)).any():
            raise ValueError(f"Validation/test response overlap in {fold_name}")

        model = build_calibrated_pipeline()
        X_train = gate.build_text(train, INPUT_VARIANT)
        y_train = train.diagnosis_status.astype(str)
        model.fit(X_train, y_train)

        val_scores = diagnosed_probability(model, validation)
        test_scores = diagnosed_probability(model, test)
        validation_records.append(pd.DataFrame({
            "fold": fold_name,
            "response_id": validation.response_id.astype(str).to_numpy(),
            "question_id": validation.question_id.astype(str).to_numpy(),
            "concept_id": validation.concept_id.astype(str).to_numpy(),
            "template_id": validation.template_id.astype(str).to_numpy(),
            "correctness_label": validation.correctness_label.astype(str).to_numpy(),
            "true_status": validation.diagnosis_status.astype(str).to_numpy(),
            "probability_diagnosed_single": val_scores,
            "split": validation.split.astype(str).to_numpy(),
        }))
        test_records.append(pd.DataFrame({
            "fold": fold_name,
            "response_id": test.response_id.astype(str).to_numpy(),
            "question_id": test.question_id.astype(str).to_numpy(),
            "concept_id": test.concept_id.astype(str).to_numpy(),
            "template_id": test.template_id.astype(str).to_numpy(),
            "correctness_label": test.correctness_label.astype(str).to_numpy(),
            "true_status": test.diagnosis_status.astype(str).to_numpy(),
            "probability_diagnosed_single": test_scores,
            "split": test.split.astype(str).to_numpy(),
        }))
        validation_templates_seen.extend(validation_templates)
        test_templates_seen.extend(test_templates)
        fold_summaries.append({
            "fold": fold_name,
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "test_rows": int(len(test)),
            "train_templates": train_templates,
            "validation_templates": validation_templates,
            "test_templates": test_templates,
            "calibration_method": CALIBRATION_METHOD,
            "calibration_folds_inside_train": CALIBRATION_FOLDS,
        })
        print(
            f"{fold_name}: calibrated fixed candidate | train={len(train)} "
            f"val={len(validation)} test={len(test)}"
        )

    if sorted(validation_templates_seen) != templates or len(set(validation_templates_seen)) != len(templates):
        raise RuntimeError("Every template must appear in validation exactly once")
    if sorted(test_templates_seen) != templates or len(set(test_templates_seen)) != len(templates):
        raise RuntimeError("Every template must appear in test exactly once")

    val_all = pd.concat(validation_records, ignore_index=True)
    test_all = pd.concat(test_records, ignore_index=True)
    if val_all.response_id.duplicated().any() or test_all.response_id.duplicated().any():
        raise RuntimeError("Duplicate response IDs found in pooled validation or test predictions")

    # The old OOF file is an integrity anchor only: it is not read for model fitting,
    # calibration, or threshold selection.
    prior = prior_oof[["fold", "response_id", "true_status", "template_id"]].copy()
    prior = prior.astype(str)
    regenerated = test_all[["fold", "response_id", "true_status", "template_id"]].copy().astype(str)
    alignment = prior.merge(
        regenerated,
        on=["fold", "response_id", "true_status", "template_id"],
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    alignment_mismatches = int((alignment["_merge"] != "both").sum())
    if alignment_mismatches:
        raise RuntimeError(f"Fold/response alignment with prior OOF file failed ({alignment_mismatches} mismatches)")

    val_y = val_all.true_status.astype(str).tolist()
    val_scores = val_all.probability_diagnosed_single.to_numpy(dtype=float)
    sweep = threshold_sweep(val_y, val_scores)
    chosen = choose_threshold(sweep, args.min_diagnosed_recall)
    global_threshold = float(chosen["threshold"])

    test_y = test_all.true_status.astype(str).tolist()
    test_scores = test_all.probability_diagnosed_single.to_numpy(dtype=float)
    default_pred = predictions_from_threshold(test_scores, 0.5).astype(str)
    abstention_pred = predictions_from_threshold(test_scores, global_threshold).astype(str)
    test_all["default_threshold"] = 0.5
    test_all["default_predicted_status"] = default_pred
    test_all["global_threshold"] = global_threshold
    test_all["global_threshold_predicted_status"] = abstention_pred

    val_default_pred = predictions_from_threshold(val_scores, 0.5).astype(str)
    val_selected_pred = predictions_from_threshold(val_scores, global_threshold).astype(str)
    validation_metrics_default = metrics_block(val_y, val_default_pred.tolist())
    validation_metrics_selected = metrics_block(val_y, val_selected_pred.tolist())
    test_metrics_default = metrics_block(test_y, default_pred.tolist())
    test_metrics_selected = metrics_block(test_y, abstention_pred.tolist())

    # Diagnostic comparison to the previous per-fold selected-candidate threshold run.
    previous_abstention_files = sorted(run_dir.glob("abstention_score_analysis_*/abstention_oof_scores_and_predictions.csv"))
    previous_comparison: dict[str, Any] | None = None
    if previous_abstention_files:
        prev = read_csv(previous_abstention_files[-1])
        pred_col = "abstention_predicted_status"
        if {"response_id", pred_col, "true_status"}.issubset(prev.columns):
            prev_map = prev[["response_id", "true_status", pred_col]].copy()
            current_map = test_all[["response_id", "true_status", "global_threshold_predicted_status"]].copy()
            cmp = current_map.merge(prev_map, on=["response_id", "true_status"], how="outer", indicator=True, validate="one_to_one")
            aligned = cmp["_merge"].eq("both")
            previous_comparison = {
                "previous_file": str(previous_abstention_files[-1]),
                "aligned_rows": int(aligned.sum()),
                "rows_different_from_previous_abstention_predictions": int(
                    (aligned & cmp["global_threshold_predicted_status"].astype(str).ne(cmp[pred_col].astype(str))).sum()
                ),
                "note": "Comparative only; previous per-fold candidate/threshold selection and current global calibrated model are different systems.",
            }

    val_all["global_threshold"] = global_threshold
    val_all["threshold_predicted_status"] = val_selected_pred
    val_all.to_csv(output_dir / "global_calibration_validation_scores.csv", index=False, encoding="utf-8-sig")
    test_all.to_csv(output_dir / "global_calibration_test_oof_scores_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(sweep).to_csv(output_dir / "global_validation_threshold_sweep.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_summaries).to_csv(output_dir / "global_calibration_fold_summary.csv", index=False, encoding="utf-8-sig")

    report = {
        "status": "PASS",
        "task": "fixed_global_diagnosis_gate_calibration_unseen_template",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "fixed_candidate": {
            "candidate_id": "linear_svc__question_answer__balanced",
            "model": MODEL_NAME,
            "input_variant": INPUT_VARIANT,
            "class_weight": CLASS_WEIGHT,
            "selection_rationale": "Near-top mean validation Macro-F1 across five folds, lower fold standard deviation and stronger worst-fold Macro-F1 than the marginally higher-mean question_concept_answer LinearSVC candidate.",
        },
        "calibration": {
            "method": CALIBRATION_METHOD,
            "implementation": "CalibratedClassifierCV with StratifiedKFold internal to each training partition; validation/test never fit the calibrator.",
            "internal_folds": CALIBRATION_FOLDS,
            "probability_semantics": "Estimated calibrated probability for diagnosed_single; calibration quality still requires independent validation.",
        },
        "global_threshold_selection": {
            "method": "One threshold selected on pooled out-of-fold validation-template probabilities across all five folds; maximize unclassified_error recall subject to diagnosed_single recall >= configured minimum.",
            "minimum_validation_diagnosed_single_recall": float(args.min_diagnosed_recall),
            "selected_global_threshold": global_threshold,
            "validation_selected_metrics": chosen,
            "thresholds_selected_using_test": False,
            "validation_rows": int(len(val_all)),
            "validation_status_distribution": {str(k): int(v) for k, v in val_all.true_status.value_counts().items()},
        },
        "validation_metrics_default_0_5": validation_metrics_default,
        "validation_metrics_global_threshold": validation_metrics_selected,
        "test_metrics_default_0_5": test_metrics_default,
        "test_metrics_global_threshold": test_metrics_selected,
        "test_alignment_check": {
            "prior_oof_file": str(prior_oof_path),
            "alignment_mismatches": alignment_mismatches,
            "same_720_test_rows_and_fold_assignments": alignment_mismatches == 0,
        },
        "previous_abstention_comparison": previous_comparison,
        "folds": fold_summaries,
        "input_summary": input_summary,
        "project_review_assumption": {
            "user_directed_assumption_recorded": bool(args.record_user_approval_assumption),
            "source_review_status_preserved": input_summary["source_review_status_distribution"],
        },
        "limitations": [
            "This run uses the same original outer test responses that were previously inspected; its test metrics are exploratory, not a fresh untouched final result.",
            "The fixed candidate was chosen after inspecting the five-fold validation comparison file; the global threshold is also selected on pooled validation rows, so validation metrics are selection-optimistic.",
            "Sigmoid calibration is trained only within each fold's training partition, but calibration quality should be checked on new independent responses.",
            "All source response text remains synthetic_procedural; this experiment does not establish real-student generalization.",
            "This script evaluates a fixed candidate and global threshold but does not save or promote a deployable production bundle.",
        ],
        "source_data_changed": False,
        "previous_gate_model_changed": False,
        "deployment_artifact_saved": False,
    }
    write_json(output_dir / "global_calibration_report.json", report)

    md = [
        "# Diagnosis Gate — Fixed Candidate / Global Calibration",
        "",
        "## Fixed candidate",
        f"- `{report['fixed_candidate']['candidate_id']}`",
        "- Calibrated with sigmoid/Platt calibration inside each training partition.",
        "- One global threshold selected from pooled validation-template predictions.",
        "",
        "## Results",
        f"- Global threshold: `{global_threshold:.8f}`",
        f"- Validation Macro-F1 after threshold: `{validation_metrics_selected['macro_f1']:.4f}`",
        f"- Test Macro-F1 after threshold: `{test_metrics_selected['macro_f1']:.4f}`",
        f"- Test Accuracy after threshold: `{test_metrics_selected['accuracy']:.4f}`",
        f"- Test Balanced Accuracy after threshold: `{test_metrics_selected['balanced_accuracy']:.4f}`",
        "",
        "## Limitations",
        *[f"- {x}" for x in report["limitations"]],
    ]
    (output_dir / "GLOBAL_CALIBRATION_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(json.dumps({
        "status": "PASS",
        "task": report["task"],
        "output_dir": str(output_dir),
        "fixed_candidate": report["fixed_candidate"]["candidate_id"],
        "calibration_method": CALIBRATION_METHOD,
        "global_threshold": global_threshold,
        "validation_metrics_global_threshold": {
            "accuracy": validation_metrics_selected["accuracy"],
            "macro_f1": validation_metrics_selected["macro_f1"],
            "balanced_accuracy": validation_metrics_selected["balanced_accuracy"],
            "diagnosed_single_recall": validation_metrics_selected["classification_report"][DIAG]["recall"],
            "unclassified_error_recall": validation_metrics_selected["classification_report"][ABSTAIN]["recall"],
        },
        "test_metrics_global_threshold": {
            "accuracy": test_metrics_selected["accuracy"],
            "macro_f1": test_metrics_selected["macro_f1"],
            "balanced_accuracy": test_metrics_selected["balanced_accuracy"],
            "diagnosed_single_recall": test_metrics_selected["classification_report"][DIAG]["recall"],
            "unclassified_error_recall": test_metrics_selected["classification_report"][ABSTAIN]["recall"],
        },
        "test_alignment_mismatches": alignment_mismatches,
        "source_data_changed": False,
        "deployment_artifact_saved": False,
        "user_approval_assumption_recorded": bool(args.record_user_approval_assumption),
        "source_review_status_preserved": input_summary["source_review_status_distribution"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
