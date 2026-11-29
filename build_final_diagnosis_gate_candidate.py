#!/usr/bin/env python3
"""Build a frozen, single-model Diagnosis Gate candidate bundle.

Fixed candidate: LinearSVC + question_answer + class_weight=balanced.
Calibration: sigmoid CalibratedClassifierCV, StratifiedKFold internal to TRAIN.
Threshold: read unchanged from the prior global-calibration report.

This script fits on the original TRAIN split only. Validation and test are
scored for diagnostics; they are not used to fit the estimator/calibrator or
change the threshold. The existing test set has already been inspected in the
project workflow, so its metrics are exploratory rather than a fresh blind test.
The bundle is a candidate artifact, not a production approval.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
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
CANDIDATE_ID = "linear_svc__question_answer__balanced"
MODEL_NAME = "linear_svc"
INPUT_VARIANT = "question_answer"
CLASS_WEIGHT = "balanced"
CALIBRATION_METHOD = "sigmoid"
CALIBRATION_FOLDS = 5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        value = json.load(f)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def build_calibrated_model():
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
    else:
        kwargs["base_estimator"] = base
    if "ensemble" in params:
        kwargs["ensemble"] = True
    return CalibratedClassifierCV(**kwargs)


def get_diagnosed_probability(model, frame: pd.DataFrame) -> np.ndarray:
    x = gate.build_text(frame, INPUT_VARIANT)
    classes = [str(v) for v in model.classes_]
    if DIAG not in classes or ABSTAIN not in classes:
        raise ValueError(f"Unexpected calibrated classes: {classes}")
    probs = np.asarray(model.predict_proba(x), dtype=float)
    if probs.ndim != 2 or probs.shape[1] != len(classes):
        raise ValueError(f"Unexpected probability matrix shape: {probs.shape}")
    scores = probs[:, classes.index(DIAG)]
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Invalid calibrated probabilities")
    return scores


def predict_with_threshold(scores: np.ndarray, threshold: float) -> np.ndarray:
    return np.where(np.asarray(scores, dtype=float) >= threshold, DIAG, ABSTAIN)


def metric_block(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    result = gate.calculate_metrics(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    return {
        "rows": len(y_true),
        "accuracy": float(result["accuracy"]),
        "macro_f1": float(result["macro_f1"]),
        "weighted_f1": float(result["weighted_f1"]),
        "balanced_accuracy": float(result["balanced_accuracy"]),
        "classification_report": result["classification_report"],
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": cm.tolist(),
    }


def summarize_scores(frame: pd.DataFrame, scores: np.ndarray, predictions: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({
        "response_id": frame.response_id.astype(str).to_numpy(),
        "question_id": frame.question_id.astype(str).to_numpy(),
        "concept_id": frame.concept_id.astype(str).to_numpy(),
        "template_id": frame.template_id.astype(str).to_numpy(),
        "correctness_label": frame.correctness_label.astype(str).to_numpy(),
        "true_status": frame.diagnosis_status.astype(str).to_numpy(),
        "probability_diagnosed_single": scores,
        "global_threshold": np.repeat(np.nan, len(frame)),
        "predicted_status": predictions,
        "split": frame.split.astype(str).to_numpy(),
    })


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a single calibrated Diagnosis Gate candidate bundle")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root")
    parser.add_argument("--calibration-report", type=Path, required=True,
                        help="Path to global_calibration_report.json from the prior evaluation")
    parser.add_argument("--acknowledge-synthetic-data", action="store_true")
    parser.add_argument("--record-user-approval-assumption", action="store_true")
    args = parser.parse_args()

    if not args.acknowledge_synthetic_data:
        parser.error("Pass --acknowledge-synthetic-data because source responses are synthetic_procedural")
    if not args.record_user_approval_assumption:
        parser.error("Pass --record-user-approval-assumption to record the user-directed project assumption")

    root = args.root.resolve()
    report_path = args.calibration_report if args.calibration_report.is_absolute() else root / args.calibration_report
    report_path = report_path.resolve()
    if not report_path.is_file():
        raise FileNotFoundError(f"Global calibration report not found: {report_path}")
    calibration_report = read_json(report_path)

    fixed = calibration_report.get("fixed_candidate", {})
    threshold_block = calibration_report.get("global_threshold_selection", {})
    candidate_id = fixed.get("candidate_id")
    threshold = threshold_block.get("selected_global_threshold")
    if candidate_id != CANDIDATE_ID:
        raise ValueError(f"Expected fixed candidate {CANDIDATE_ID}, report contains {candidate_id!r}")
    if not isinstance(threshold, (int, float)) or not np.isfinite(float(threshold)) or not (0.0 < float(threshold) < 1.0):
        raise ValueError(f"Invalid selected global threshold in report: {threshold!r}")
    threshold = float(threshold)

    # Reuse the exact data validation and feature joins used by the unseen-template evaluator.
    data, master, templates, input_summary = unseen.prepare_data(root)
    train = data[data.split.eq("train")].copy()
    validation = data[data.split.eq("validation")].copy()
    test = data[data.split.eq("test_unseen_questions")].copy()
    if set(train.diagnosis_status.astype(str)) != gate.ALLOWED_STATUSES:
        raise ValueError("TRAIN split must contain both eligibility classes")
    if set(validation.diagnosis_status.astype(str)) != gate.ALLOWED_STATUSES:
        raise ValueError("VALIDATION split must contain both eligibility classes")
    if set(test.diagnosis_status.astype(str)) != gate.ALLOWED_STATUSES:
        raise ValueError("TEST split must contain both eligibility classes")
    if set(train.response_id.astype(str)) & set(validation.response_id.astype(str)):
        raise ValueError("TRAIN/VALIDATION response overlap")
    if set(train.response_id.astype(str)) & set(test.response_id.astype(str)):
        raise ValueError("TRAIN/TEST response overlap")
    if set(validation.response_id.astype(str)) & set(test.response_id.astype(str)):
        raise ValueError("VALIDATION/TEST response overlap")

    model = build_calibrated_model()
    x_train = gate.build_text(train, INPUT_VARIANT)
    y_train = train.diagnosis_status.astype(str)
    model.fit(x_train, y_train)

    val_scores = get_diagnosed_probability(model, validation)
    test_scores = get_diagnosed_probability(model, test)
    val_pred = predict_with_threshold(val_scores, threshold).astype(str)
    test_pred = predict_with_threshold(test_scores, threshold).astype(str)
    val_true = validation.diagnosis_status.astype(str).tolist()
    test_true = test.diagnosis_status.astype(str).tolist()
    val_metrics = metric_block(val_true, val_pred.tolist())
    test_metrics = metric_block(test_true, test_pred.tolist())

    output_dir = root / "artifacts" / f"diagnosis_gate_candidate_v0_3_0_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=False)

    data_dir = root / "data" / "processed"
    input_files = {
        name: data_dir / filename for name, filename in {
            "misconception_diagnosis": "misconception_diagnosis.csv",
            "questions": "questions.csv",
            "concepts": "concepts.csv",
            "responses_master": "responses_master.csv",
        }.items()
    }
    hashes = {name: sha256_file(path) for name, path in input_files.items()}
    metadata = {
        "artifact_type": "candidate_only_not_production_approved",
        "dataset_version": gate.DATASET_VERSION,
        "build_version": gate.BUILD_VERSION,
        "candidate_id": CANDIDATE_ID,
        "model": MODEL_NAME,
        "input_variant": INPUT_VARIANT,
        "class_weight": CLASS_WEIGHT,
        "calibration": {
            "method": CALIBRATION_METHOD,
            "implementation": "CalibratedClassifierCV with 5-fold StratifiedKFold internal to original TRAIN split",
            "internal_folds": CALIBRATION_FOLDS,
            "ensemble": True,
            "probability_target": DIAG,
        },
        "decision_policy": {
            "threshold": threshold,
            "score": "calibrated_probability_for_diagnosed_single",
            "rule": f"probability >= {threshold:.12f} => {DIAG}; otherwise => {ABSTAIN}",
            "threshold_source_report": str(report_path),
            "threshold_source_sha256": sha256_file(report_path),
        },
        "feature_contract": {
            "required_fields": ["question_text", "student_answer"],
            "text_format": "Question: {question_text}\\nStudent answer: {student_answer}",
            "excluded_fields": [
                "correctness_label", "diagnosis_status", "primary_misconception_id",
                "diagnosis_rationale", "evidence_span", "review_status", "template_id",
                "template_family", "response_id", "split",
            ],
        },
        "fit_data": {
            "split": "train_only",
            "rows": int(len(train)),
            "class_distribution": {str(k): int(v) for k, v in train.diagnosis_status.value_counts().items()},
        },
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "source_data_hashes_sha256": hashes,
        "project_review_assumption": {
            "user_directed_approval_assumption_recorded": True,
            "source_review_status_preserved": input_summary["source_review_status_distribution"],
            "note": "The project uses the user's approval assumption for workflow decisions; source CSV metadata was not rewritten.",
        },
        "source_provenance": {
            "response_origin_distribution": input_summary["response_origin_distribution"],
            "template_id_used_as_feature": False,
        },
        "limitations": [
            "The selected global threshold was chosen on pooled validation outputs in the preceding experiment; validation metrics here are not an independent estimate.",
            "The test responses have already been inspected in earlier project analyses; this test report is exploratory, not a fresh blind final test.",
            "All source responses are synthetic_procedural; results do not establish generalization to real student responses.",
            "A fresh independently collected and held-out evaluation set is required before claiming external validity or production readiness.",
            "Calibrated probabilities and the threshold may shift when the final model is trained on all TRAIN rows rather than outer-fold subsets; inspect these diagnostics and revalidate on new data.",
        ],
    }

    bundle = {
        "pipeline": model,
        "metadata": metadata,
        "threshold": threshold,
        "positive_label": DIAG,
        "abstain_label": ABSTAIN,
        "class_order": [str(v) for v in model.classes_],
    }
    model_path = output_dir / "diagnosis_gate_candidate.joblib"
    joblib.dump(bundle, model_path, compress=3)

    val_table = summarize_scores(validation, val_scores, val_pred)
    test_table = summarize_scores(test, test_scores, test_pred)
    val_table["global_threshold"] = threshold
    test_table["global_threshold"] = threshold
    val_table.to_csv(output_dir / "validation_predictions.csv", index=False, encoding="utf-8-sig")
    test_table.to_csv(output_dir / "test_predictions_exploratory.csv", index=False, encoding="utf-8-sig")

    source_counts = {
        name: {str(k): int(v) for k, v in frame.diagnosis_status.value_counts().items()}
        for name, frame in (("train", train), ("validation", validation), ("test", test))
    }
    report = {
        "status": "PASS",
        "task": "build_single_global_calibrated_diagnosis_gate_candidate",
        "output_dir": str(output_dir),
        "model_file": str(model_path),
        "candidate_id": CANDIDATE_ID,
        "global_threshold": threshold,
        "threshold_rule": f"probability_diagnosed_single >= {threshold:.12f} => diagnosed_single; otherwise unclassified_error",
        "fit_rows": int(len(train)),
        "split_rows": {"train": int(len(train)), "validation": int(len(validation)), "test": int(len(test))},
        "split_class_distributions": source_counts,
        "validation_metrics_fixed_threshold": val_metrics,
        "test_metrics_fixed_threshold_exploratory": test_metrics,
        "validation_and_test_used_for_fit": False,
        "threshold_changed_or_retuned": False,
        "source_data_changed": False,
        "original_gate_model_changed": False,
        "candidate_bundle_saved": True,
        "production_approved": False,
        "user_approval_assumption_recorded": True,
        "source_review_status_preserved": input_summary["source_review_status_distribution"],
        "input_summary": input_summary,
        "limitations": metadata["limitations"],
    }
    write_json(output_dir / "candidate_build_report.json", report)
    write_json(output_dir / "deployment_config.json", {
        "model_file": model_path.name,
        "candidate_id": CANDIDATE_ID,
        "threshold": threshold,
        "score_name": "probability_diagnosed_single",
        "rule": metadata["decision_policy"]["rule"],
        "required_inputs": metadata["feature_contract"]["required_fields"],
        "outputs": LABELS,
        "production_approved": False,
    })

    model_card = f"""# Diagnosis Eligibility Gate — Candidate Model Card

## Status
Candidate bundle built successfully. **Not production approved.**

## Fixed model
- Candidate: `{CANDIDATE_ID}`
- Estimator: LinearSVC
- Input: question text + student answer
- Class weight: balanced
- Calibration: sigmoid (`CalibratedClassifierCV`, 5-fold CV internal to TRAIN)
- Global threshold: `{threshold:.12f}`
- Decision: calibrated probability for `diagnosed_single` at or above threshold => `diagnosed_single`; otherwise `unclassified_error`.

## Data use
- Estimator and calibrator fit only on the original TRAIN split ({len(train)} rows).
- VALIDATION ({len(validation)} rows) and TEST ({len(test)} rows) were not used for fitting.
- The threshold was imported unchanged from the preceding pooled-validation calibration report.

## Diagnostics
- Validation Macro-F1: {val_metrics['macro_f1']:.6f}
- Exploratory test Macro-F1: {test_metrics['macro_f1']:.6f}
- Exploratory test Accuracy: {test_metrics['accuracy']:.6f}

## Required inputs
`question_text`, `student_answer`.

## Limitations
""" + "\n".join(f"- {x}" for x in metadata["limitations"]) + "\n"
    (output_dir / "MODEL_CARD.md").write_text(model_card, encoding="utf-8")

    print(json.dumps({
        "status": "PASS",
        "task": report["task"],
        "output_dir": str(output_dir),
        "model_file": str(model_path),
        "candidate_id": CANDIDATE_ID,
        "global_threshold": threshold,
        "fit_rows": len(train),
        "validation_metrics": {
            "accuracy": val_metrics["accuracy"],
            "macro_f1": val_metrics["macro_f1"],
            "balanced_accuracy": val_metrics["balanced_accuracy"],
        },
        "test_metrics_exploratory": {
            "accuracy": test_metrics["accuracy"],
            "macro_f1": test_metrics["macro_f1"],
            "balanced_accuracy": test_metrics["balanced_accuracy"],
            "diagnosed_single_recall": test_metrics["classification_report"][DIAG]["recall"],
            "unclassified_error_recall": test_metrics["classification_report"][ABSTAIN]["recall"],
        },
        "candidate_bundle_saved": True,
        "production_approved": False,
        "source_data_changed": False,
        "user_approval_assumption_recorded": True,
        "source_review_status_preserved": input_summary["source_review_status_distribution"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
