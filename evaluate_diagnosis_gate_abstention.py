#!/usr/bin/env python3
"""Score-based abstention analysis for the Diagnosis Eligibility Gate.

Replays the exact five-fold unseen-template experiment, verifies that regenerated
hard predictions match the prior OOF file, and then selects a per-fold threshold
using validation scores only. The test partition is evaluated once per fold with
that validation-selected threshold.

Higher scores always mean stronger support for diagnosed_single. For Logistic
Regression the score is its predicted probability for diagnosed_single; for
LinearSVC it is the signed decision margin oriented toward diagnosed_single.
LinearSVC margins are not calibrated probabilities.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

import train_diagnosis_eligibility_gate as gate
import evaluate_diagnosis_gate_unseen_template as unseen

DIAG = "diagnosed_single"
ABSTAIN = "unclassified_error"
LABELS = [DIAG, ABSTAIN]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")


def json_write(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def get_diagnosed_score(pipeline, frame: pd.DataFrame, variant: str) -> tuple[np.ndarray, str]:
    """Return a 1D score where larger values support diagnosed_single."""
    x = gate.build_text(frame, variant)
    classifier = pipeline.named_steps["classifier"]
    classes = [str(v) for v in classifier.classes_]
    if DIAG not in classes or ABSTAIN not in classes:
        raise ValueError(f"Unexpected model classes: {classes}")

    if hasattr(classifier, "predict_proba"):
        probabilities = pipeline.predict_proba(x)
        score = probabilities[:, classes.index(DIAG)]
        return np.asarray(score, dtype=float), "probability_for_diagnosed_single"

    if hasattr(classifier, "decision_function"):
        raw = np.asarray(pipeline.decision_function(x), dtype=float)
        if raw.ndim == 1:
            # sklearn's binary decision_function is positive for classes_[1].
            score = raw if classes[1] == DIAG else -raw
        elif raw.ndim == 2:
            score = raw[:, classes.index(DIAG)]
        else:
            raise ValueError(f"Unsupported decision score shape: {raw.shape}")
        return np.asarray(score, dtype=float), "decision_margin_for_diagnosed_single"

    raise TypeError(f"Selected classifier has neither predict_proba nor decision_function: {type(classifier)}")


def predictions_from_threshold(scores: np.ndarray, threshold: float) -> np.ndarray:
    return np.where(scores >= threshold, DIAG, ABSTAIN)


def threshold_sweep(y_true: list[str], scores: np.ndarray) -> list[dict[str, float | int]]:
    """Enumerate every distinct binary partition induced by the validation scores."""
    unique = np.unique(np.asarray(scores, dtype=float))
    if unique.size == 0:
        raise ValueError("No validation decision scores available")
    thresholds: list[float] = [float(np.nextafter(unique[0], -np.inf))]
    thresholds.extend(float(a + (b - a) / 2.0) for a, b in zip(unique[:-1], unique[1:]))
    thresholds.append(float(np.nextafter(unique[-1], np.inf)))

    y = np.asarray(y_true, dtype=str)
    rows: list[dict[str, float | int]] = []
    for threshold in thresholds:
        pred = predictions_from_threshold(scores, threshold)
        tn_like = int(np.sum((y == DIAG) & (pred == DIAG)))
        diagnosed_fn = int(np.sum((y == DIAG) & (pred == ABSTAIN)))
        unclassified_tp = int(np.sum((y == ABSTAIN) & (pred == ABSTAIN)))
        unclassified_fp = int(np.sum((y == DIAG) & (pred == ABSTAIN)))
        # Explicit class-wise metrics avoid ambiguity about the positive class.
        d_recall = tn_like / max(1, int(np.sum(y == DIAG)))
        u_recall = unclassified_tp / max(1, int(np.sum(y == ABSTAIN)))
        u_precision = unclassified_tp / max(1, int(np.sum(pred == ABSTAIN)))
        metrics = gate.calculate_metrics(y.tolist(), pred.tolist())
        rows.append({
            "threshold": float(threshold),
            "diagnosed_single_recall": float(d_recall),
            "unclassified_error_recall": float(u_recall),
            "unclassified_error_precision": float(u_precision),
            "macro_f1": float(metrics["macro_f1"]),
            "balanced_accuracy": float(metrics["balanced_accuracy"]),
            "accuracy": float(metrics["accuracy"]),
            "predicted_diagnosed_single": int(np.sum(pred == DIAG)),
            "predicted_unclassified_error": int(np.sum(pred == ABSTAIN)),
            "diagnosed_false_abstentions": int(diagnosed_fn),
            "unclassified_correct_abstentions": int(unclassified_tp),
            "unclassified_false_diagnoses": int(np.sum((y == ABSTAIN) & (pred == DIAG))),
        })
    return rows


def pick_threshold(rows: list[dict[str, float | int]], min_diagnosed_recall: float) -> dict[str, float | int]:
    eligible = [r for r in rows if float(r["diagnosed_single_recall"]) >= min_diagnosed_recall]
    if not eligible:
        raise RuntimeError(
            f"No threshold satisfies diagnosed_single recall >= {min_diagnosed_recall:.4f}; "
            "this should not occur because the all-diagnosed partition is available."
        )
    # Risk-aware rule: maximize detection of unclassified errors while constraining
    # the share of diagnosable responses incorrectly sent to abstention.
    # Tie-break toward retaining more valid diagnoses, then macro-F1 and precision.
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
        "rows": len(y_true),
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "classification_report": metrics["classification_report"],
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": cm.tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validation-selected score threshold / abstention evaluation for Diagnosis Gate")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root")
    parser.add_argument("--run-dir", type=Path, required=True, help="Existing unseen-template run directory containing the prior OOF CSV")
    parser.add_argument("--acknowledge-synthetic-data", action="store_true", help="Acknowledge the response text is synthetic")
    parser.add_argument("--record-user-approval-assumption", action="store_true", help="Record the user's requested operating assumption without changing source provenance")
    parser.add_argument("--min-diagnosed-recall", type=float, default=0.95, help="Minimum validation recall constraint for diagnosed_single (default: 0.95)")
    args = parser.parse_args()

    if not args.acknowledge_synthetic_data:
        parser.error("Pass --acknowledge-synthetic-data because response text remains synthetic.")
    if not (0.0 < args.min_diagnosed_recall <= 1.0):
        parser.error("--min-diagnosed-recall must be in (0, 1].")

    root = args.root.resolve()
    run_dir = args.run_dir if args.run_dir.is_absolute() else (root / args.run_dir)
    run_dir = run_dir.resolve()
    prior_oof_path = run_dir / "diagnosis_gate_unseen_template_oof_predictions.csv"
    if not prior_oof_path.is_file():
        raise FileNotFoundError(f"Prior OOF predictions file not found: {prior_oof_path}")
    prior_oof = read_csv(prior_oof_path)
    required_prior = {"fold", "response_id", "true_status", "predicted_status", "template_id", "correctness_label", "split"}
    if not required_prior.issubset(prior_oof.columns):
        raise ValueError(f"Prior OOF file missing columns: {sorted(required_prior - set(prior_oof.columns))}")

    data, _master, templates, input_summary = unseen.prepare_data(root)
    pairs = [templates[i:i + 2] for i in range(0, 10, 2)]
    if len(pairs) != 5:
        raise RuntimeError("Expected exactly five deterministic template pairs")

    output_dir = run_dir / f"abstention_score_analysis_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=False)

    test_frames: list[pd.DataFrame] = []
    validation_sweeps: list[pd.DataFrame] = []
    fold_summaries: list[dict[str, Any]] = []
    regenerated_base: list[pd.DataFrame] = []

    for i in range(5):
        test_templates = pairs[i]
        validation_templates = pairs[(i + 1) % 5]
        train_templates = [t for t in templates if t not in set(test_templates) | set(validation_templates)]
        fold_name = f"fold_{i + 1}"

        train = data[data.template_id.isin(train_templates) & data.split.eq("train")].copy()
        validation = data[data.template_id.isin(validation_templates) & data.split.eq("validation")].copy()
        test = data[data.template_id.isin(test_templates) & data.split.eq("test_unseen_questions")].copy()
        for part_name, part in [("train", train), ("validation", validation), ("test", test)]:
            if part.empty or set(part.diagnosis_status.astype(str)) != gate.ALLOWED_STATUSES:
                raise ValueError(f"Invalid {part_name} partition in {fold_name}")

        best, _candidate_rows = unseen.select_candidate(train, validation)
        variant = str(best["row"]["input_variant"])
        base_val_pred = best["pipeline"].predict(gate.build_text(validation, variant)).astype(str)
        base_test_pred = best["pipeline"].predict(gate.build_text(test, variant)).astype(str)

        val_scores, score_type = get_diagnosed_score(best["pipeline"], validation, variant)
        test_scores, test_score_type = get_diagnosed_score(best["pipeline"], test, variant)
        if score_type != test_score_type:
            raise RuntimeError(f"Score type mismatch in {fold_name}")

        y_val = validation.diagnosis_status.astype(str).tolist()
        sweep = threshold_sweep(y_val, val_scores)
        chosen = pick_threshold(sweep, args.min_diagnosed_recall)
        sweep_df = pd.DataFrame(sweep)
        sweep_df.insert(0, "fold", fold_name)
        sweep_df["selected_threshold"] = np.isclose(sweep_df.threshold.astype(float), float(chosen["threshold"]))
        validation_sweeps.append(sweep_df)

        y_test = test.diagnosis_status.astype(str).tolist()
        abstention_test_pred = predictions_from_threshold(test_scores, float(chosen["threshold"])).astype(str)
        test_frame = pd.DataFrame({
            "fold": fold_name,
            "response_id": test.response_id.astype(str).to_numpy(),
            "question_id": test.question_id.astype(str).to_numpy(),
            "concept_id": test.concept_id.astype(str).to_numpy(),
            "template_id": test.template_id.astype(str).to_numpy(),
            "correctness_label": test.correctness_label.astype(str).to_numpy(),
            "true_status": np.asarray(y_test, dtype=str),
            "baseline_predicted_status": np.asarray(base_test_pred, dtype=str),
            "score_for_diagnosed_single": test_scores,
            "score_type": score_type,
            "validation_selected_threshold": float(chosen["threshold"]),
            "abstention_predicted_status": abstention_test_pred,
            "split": test.split.astype(str).to_numpy(),
        })
        test_frames.append(test_frame)
        regenerated_base.append(pd.DataFrame({
            "fold": fold_name,
            "response_id": test.response_id.astype(str).to_numpy(),
            "true_status": np.asarray(y_test, dtype=str),
            "predicted_status": np.asarray(base_test_pred, dtype=str),
        }))

        val_base_metrics = gate.calculate_metrics(y_val, base_val_pred)
        val_abst_metrics = gate.calculate_metrics(y_val, predictions_from_threshold(val_scores, float(chosen["threshold"])).tolist())
        fold_summaries.append({
            "fold": fold_name,
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "test_rows": int(len(test)),
            "selected_candidate": best["candidate_id"],
            "model": str(best["row"]["model"]),
            "input_variant": variant,
            "class_weight": str(best["row"]["class_weight"]),
            "score_type": score_type,
            "validation_baseline_macro_f1": float(val_base_metrics["macro_f1"]),
            "validation_selected_threshold": float(chosen["threshold"]),
            "validation_diagnosed_single_recall_after_threshold": float(chosen["diagnosed_single_recall"]),
            "validation_unclassified_error_recall_after_threshold": float(chosen["unclassified_error_recall"]),
            "validation_macro_f1_after_threshold": float(val_abst_metrics["macro_f1"]),
            "validation_unclassified_error_precision_after_threshold": float(chosen["unclassified_error_precision"]),
            "min_diagnosed_recall_constraint": float(args.min_diagnosed_recall),
        })
        print(
            f"{fold_name}: selected={best['candidate_id']} | score={score_type} | "
            f"threshold={float(chosen['threshold']):.6g} | val_unclassified_recall={float(chosen['unclassified_error_recall']):.3f}"
        )

    base_oof = pd.concat(regenerated_base, ignore_index=True)
    prior_min = prior_oof[["fold", "response_id", "true_status", "predicted_status"]].copy()
    for frame in (base_oof, prior_min):
        for col in ["fold", "response_id", "true_status", "predicted_status"]:
            frame[col] = frame[col].astype(str)
    compare = base_oof.merge(
        prior_min,
        on=["fold", "response_id", "true_status"],
        how="outer",
        suffixes=("_regenerated", "_prior"),
        indicator=True,
        validate="one_to_one",
    )
    prediction_mismatches = int(
        (compare["_merge"].ne("both") | compare["predicted_status_regenerated"].ne(compare["predicted_status_prior"])).sum()
    )
    if prediction_mismatches:
        examples = compare.loc[
            compare["_merge"].ne("both") | compare["predicted_status_regenerated"].ne(compare["predicted_status_prior"])
        ].head(10).to_dict(orient="records")
        raise RuntimeError(f"Regenerated hard predictions do not exactly match prior OOF predictions ({prediction_mismatches} mismatches). Examples: {examples}")

    result = pd.concat(test_frames, ignore_index=True)
    canonical = data[data.split.eq("test_unseen_questions")]
    if len(result) != len(canonical) or result.response_id.duplicated().any() or set(result.response_id) != set(canonical.response_id.astype(str)):
        raise RuntimeError("The thresholded OOF predictions do not cover each canonical test response exactly once")

    y_true = result.true_status.astype(str).tolist()
    baseline_pred = result.baseline_predicted_status.astype(str).tolist()
    abstain_pred = result.abstention_predicted_status.astype(str).tolist()
    baseline_metrics = metrics_block(y_true, baseline_pred)
    abstention_metrics = metrics_block(y_true, abstain_pred)
    changes = {
        "baseline_false_diagnoses_of_unclassified": int(np.sum((np.asarray(y_true) == ABSTAIN) & (np.asarray(baseline_pred) == DIAG))),
        "after_threshold_false_diagnoses_of_unclassified": int(np.sum((np.asarray(y_true) == ABSTAIN) & (np.asarray(abstain_pred) == DIAG))),
        "unclassified_errors_recovered_by_abstention": int(np.sum((np.asarray(y_true) == ABSTAIN) & (np.asarray(baseline_pred) == DIAG) & (np.asarray(abstain_pred) == ABSTAIN))),
        "diagnosed_responses_newly_sent_to_abstention": int(np.sum((np.asarray(y_true) == DIAG) & (np.asarray(baseline_pred) == DIAG) & (np.asarray(abstain_pred) == ABSTAIN))),
        "total_predictions_changed": int(np.sum(np.asarray(baseline_pred) != np.asarray(abstain_pred))),
    }

    result.to_csv(output_dir / "abstention_oof_scores_and_predictions.csv", index=False, encoding="utf-8-sig")
    pd.concat(validation_sweeps, ignore_index=True).to_csv(output_dir / "validation_threshold_sweep.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_summaries).to_csv(output_dir / "fold_threshold_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(baseline_metrics["confusion_matrix"], index=LABELS, columns=LABELS).rename_axis("actual\\predicted").to_csv(
        output_dir / "baseline_oof_confusion_matrix.csv", encoding="utf-8-sig"
    )
    pd.DataFrame(abstention_metrics["confusion_matrix"], index=LABELS, columns=LABELS).rename_axis("actual\\predicted").to_csv(
        output_dir / "abstention_oof_confusion_matrix.csv", encoding="utf-8-sig"
    )

    report = {
        "status": "PASS",
        "task": "diagnosis_gate_validation_selected_abstention_threshold",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "source_unseen_template_run_dir": str(run_dir),
        "rows": int(len(result)),
        "folds": 5,
        "candidate_selection": "Same 12-candidate validation Macro-F1 selection as the original unseen-template evaluation.",
        "threshold_selection": {
            "method": "For each fold, enumerate score thresholds on that fold's validation partition; maximize unclassified_error recall subject to diagnosed_single recall >= configured minimum.",
            "minimum_validation_diagnosed_single_recall": float(args.min_diagnosed_recall),
            "thresholds_selected_using_test": False,
            "per_fold_thresholds": fold_summaries,
        },
        "reproduction_check": {
            "prior_oof_predictions_file": str(prior_oof_path),
            "regenerated_hard_prediction_mismatches": prediction_mismatches,
            "exact_hard_predictions_reproduced": prediction_mismatches == 0,
        },
        "baseline_oof_test_metrics": baseline_metrics,
        "abstention_oof_test_metrics": abstention_metrics,
        "prediction_change_analysis": changes,
        "input_summary": input_summary,
        "project_review_assumption": {
            "user_directed_assumption_recorded": bool(args.record_user_approval_assumption),
            "source_review_status_preserved": input_summary["source_review_status_distribution"],
        },
        "limitations": [
            "The OOF CSV supplied for this analysis contains hard labels only; decision scores are regenerated by replaying the exact training and selection process.",
            "LogisticRegression scores are predicted probabilities; LinearSVC scores are decision margins and are not calibrated probabilities.",
            "A separate threshold is selected for each fold; this is a cross-validation diagnostic, not one final deployable threshold.",
            "The validation threshold is selected on a small held-out-template validation partition and may be noisy.",
            "The same unseen-template test responses were already evaluated and inspected in the preceding analysis; this is a secondary exploratory evaluation, not a fresh untouched final test.",
            "Response text remains synthetic_procedural; results do not establish real-student generalization.",
        ],
        "source_data_changed": False,
        "original_gate_model_changed": False,
        "user_approval_assumption_recorded": bool(args.record_user_approval_assumption),
    }
    json_write(output_dir / "abstention_analysis_report.json", report)
    (output_dir / "ABSTENTION_ANALYSIS_README.md").write_text(
        "# Diagnosis Gate — Validation-Selected Abstention Analysis\n\n"
        "- Replays the exact unseen-template folds and reproduces the prior hard predictions before proceeding.\n"
        "- Selects a per-fold threshold using validation scores only.\n"
        f"- Constraint: validation diagnosed_single recall >= {args.min_diagnosed_recall:.3f}.\n"
        "- Objective: maximize validation unclassified_error recall under that constraint.\n"
        "- LinearSVC decision margins are not calibrated probabilities.\n"
        "- This is a secondary exploratory evaluation on a previously inspected test set; retain an independent external test for final claims.\n",
        encoding="utf-8",
    )

    print(json.dumps({
        "status": "PASS",
        "task": report["task"],
        "output_dir": str(output_dir),
        "rows": int(len(result)),
        "regenerated_hard_prediction_mismatches": prediction_mismatches,
        "baseline": {
            "accuracy": baseline_metrics["accuracy"],
            "macro_f1": baseline_metrics["macro_f1"],
            "balanced_accuracy": baseline_metrics["balanced_accuracy"],
            "diagnosed_single_recall": baseline_metrics["classification_report"][DIAG]["recall"],
            "unclassified_error_recall": baseline_metrics["classification_report"][ABSTAIN]["recall"],
        },
        "after_abstention": {
            "accuracy": abstention_metrics["accuracy"],
            "macro_f1": abstention_metrics["macro_f1"],
            "balanced_accuracy": abstention_metrics["balanced_accuracy"],
            "diagnosed_single_recall": abstention_metrics["classification_report"][DIAG]["recall"],
            "unclassified_error_recall": abstention_metrics["classification_report"][ABSTAIN]["recall"],
        },
        "prediction_change_analysis": changes,
        "thresholds_selected_using_test": False,
        "source_data_changed": False,
        "original_gate_model_changed": False,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
