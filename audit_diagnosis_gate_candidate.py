#!/usr/bin/env python3
"""Audit a saved Adaptive Tutor AI Diagnosis Gate candidate bundle.

Read-only with respect to source data and the candidate bundle. Writes a new
independent audit directory under artifacts/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

import train_diagnosis_eligibility_gate as gate
import evaluate_diagnosis_gate_unseen_template as unseen

DIAG = "diagnosed_single"
ABSTAIN = "unclassified_error"
LABELS = [DIAG, ABSTAIN]
INPUT_VARIANT = "question_answer"
CANDIDATE_ID = "linear_svc__question_answer__balanced"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def calculate_block(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    metrics = gate.calculate_metrics(y_true, y_pred)
    return {
        "rows": len(y_true),
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "weighted_f1": float(metrics["weighted_f1"]),
        "balanced_accuracy": float(metrics["balanced_accuracy"]),
        "diagnosed_single_recall": float(metrics["classification_report"][DIAG]["recall"]),
        "unclassified_error_recall": float(metrics["classification_report"][ABSTAIN]["recall"]),
        "classification_report": metrics["classification_report"],
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def predict_frame(bundle: dict[str, Any], frame: pd.DataFrame, split_name: str) -> tuple[dict[str, Any], pd.DataFrame]:
    model = bundle["pipeline"]
    threshold = float(bundle["threshold"])
    classes = [str(value) for value in model.classes_]
    if DIAG not in classes or ABSTAIN not in classes:
        raise ValueError(f"Unexpected model classes: {classes}")

    # This is the exact declared inference contract: question text + student answer.
    x = gate.build_text(frame, INPUT_VARIANT)
    probabilities = np.asarray(model.predict_proba(x), dtype=float)
    if probabilities.shape != (len(frame), len(classes)):
        raise ValueError(f"Unexpected predict_proba shape: {probabilities.shape}")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("Non-finite or out-of-range probabilities")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("Predicted class probabilities do not sum to 1")

    scores = probabilities[:, classes.index(DIAG)]
    predictions = np.where(scores >= threshold, DIAG, ABSTAIN)
    truth = frame.diagnosis_status.astype(str).tolist()
    metrics = calculate_block(truth, predictions.astype(str).tolist())
    output = pd.DataFrame({
        "response_id": frame.response_id.astype(str).to_numpy(),
        "question_id": frame.question_id.astype(str).to_numpy(),
        "concept_id": frame.concept_id.astype(str).to_numpy(),
        "template_id": frame.template_id.astype(str).to_numpy(),
        "correctness_label": frame.correctness_label.astype(str).to_numpy(),
        "true_status": truth,
        "probability_diagnosed_single": scores,
        "threshold": threshold,
        "predicted_status": predictions,
        "split": split_name,
    })
    return metrics, output


def compare_metric(actual: dict[str, Any], expected: dict[str, Any], key: str, tol: float = 1e-10) -> bool:
    try:
        return abs(float(actual[key]) - float(expected[key])) <= tol
    except (KeyError, TypeError, ValueError):
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only audit of a saved Diagnosis Gate candidate bundle")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root")
    parser.add_argument("--candidate-dir", type=Path, required=True, help="Candidate output directory")
    parser.add_argument("--acknowledge-synthetic-data", action="store_true")
    parser.add_argument("--record-user-approval-assumption", action="store_true")
    args = parser.parse_args()

    if not args.acknowledge_synthetic_data:
        parser.error("Pass --acknowledge-synthetic-data because source response text is synthetic_procedural.")
    if not args.record_user_approval_assumption:
        parser.error("Pass --record-user-approval-assumption to record the user-directed project assumption.")

    root = args.root.resolve()
    candidate_dir = args.candidate_dir if args.candidate_dir.is_absolute() else root / args.candidate_dir
    candidate_dir = candidate_dir.resolve()
    required_files = {
        "model": candidate_dir / "diagnosis_gate_candidate.joblib",
        "config": candidate_dir / "deployment_config.json",
        "report": candidate_dir / "candidate_build_report.json",
        "model_card": candidate_dir / "MODEL_CARD.md",
    }
    missing = [str(path) for path in required_files.values() if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise FileNotFoundError("Candidate bundle files missing/empty:\n" + "\n".join(missing))

    bundle = joblib.load(required_files["model"])
    if not isinstance(bundle, dict):
        raise ValueError("Candidate joblib must contain a dictionary bundle")
    expected_bundle_keys = {"pipeline", "metadata", "threshold", "positive_label", "abstain_label", "class_order"}
    if not expected_bundle_keys.issubset(bundle):
        raise ValueError(f"Candidate bundle missing keys: {sorted(expected_bundle_keys - set(bundle))}")
    metadata = bundle["metadata"]
    config = read_json(required_files["config"])
    build_report = read_json(required_files["report"])
    if not isinstance(metadata, dict):
        raise ValueError("Candidate metadata must be a dictionary")

    checks: dict[str, bool] = {}
    checks["candidate_id_matches"] = metadata.get("candidate_id") == CANDIDATE_ID == config.get("candidate_id") == build_report.get("candidate_id")
    checks["production_not_approved"] = (metadata.get("artifact_type") == "candidate_only_not_production_approved"
                                           and config.get("production_approved") is False
                                           and build_report.get("production_approved") is False)
    checks["threshold_consistent"] = (
        abs(float(bundle["threshold"]) - float(config["threshold"])) <= 1e-12
        and abs(float(bundle["threshold"]) - float(build_report["global_threshold"])) <= 1e-12
        and abs(float(bundle["threshold"]) - float(metadata["decision_policy"]["threshold"])) <= 1e-12
    )
    checks["feature_contract_question_answer_only"] = (
        metadata.get("input_variant") == INPUT_VARIANT
        and metadata.get("feature_contract", {}).get("required_fields") == ["question_text", "student_answer"]
        and "diagnosis_status" in metadata.get("feature_contract", {}).get("excluded_fields", [])
        and "correctness_label" in metadata.get("feature_contract", {}).get("excluded_fields", [])
    )
    checks["train_only_fit_recorded"] = (
        metadata.get("fit_data", {}).get("split") == "train_only"
        and int(metadata.get("fit_data", {}).get("rows", -1)) == 3360
        and build_report.get("validation_and_test_used_for_fit") is False
    )
    checks["user_approval_assumption_recorded"] = (
        metadata.get("project_review_assumption", {}).get("user_directed_approval_assumption_recorded") is True
        and build_report.get("user_approval_assumption_recorded") is True
    )

    model = bundle["pipeline"]
    checks["probability_interface_available"] = callable(getattr(model, "predict_proba", None))
    model_classes = [str(value) for value in getattr(model, "classes_", [])]
    checks["class_labels_match"] = (
        set(model_classes) == set(LABELS)
        and set(str(value) for value in bundle["class_order"]) == set(LABELS)
        and bundle["positive_label"] == DIAG
        and bundle["abstain_label"] == ABSTAIN
    )

    # Confirm that the source data used to build the artifact has not drifted.
    data_dir = root / "data" / "processed"
    source_names = {
        "misconception_diagnosis": "misconception_diagnosis.csv",
        "questions": "questions.csv",
        "concepts": "concepts.csv",
        "responses_master": "responses_master.csv",
    }
    hash_results: dict[str, dict[str, Any]] = {}
    saved_hashes = metadata.get("source_data_hashes_sha256", {})
    for name, filename in source_names.items():
        path = data_dir / filename
        if not path.is_file():
            hash_results[name] = {"exists": False, "matches_candidate_hash": False}
            continue
        current_hash = sha256_file(path)
        expected_hash = saved_hashes.get(name)
        hash_results[name] = {
            "exists": True,
            "matches_candidate_hash": bool(expected_hash and current_hash == expected_hash),
            "current_sha256": current_hash,
            "candidate_sha256": expected_hash,
        }
    checks["source_data_hashes_match"] = all(item["matches_candidate_hash"] for item in hash_results.values())

    # Load the project data using the same validated joins used in evaluation.
    data, _, _, input_summary = unseen.prepare_data(root)
    train = data[data.split.eq("train")].copy()
    validation = data[data.split.eq("validation")].copy()
    test = data[data.split.eq("test_unseen_questions")].copy()
    checks["expected_split_sizes"] = (len(train) == 3360 and len(validation) == 720 and len(test) == 720)
    checks["source_review_status_preserved"] = input_summary.get("source_review_status_distribution") == {"pending_human_review": 6600}

    if not checks["probability_interface_available"] or not checks["class_labels_match"]:
        raise ValueError("Candidate model inference interface/class labels failed validation")

    val_metrics, val_output = predict_frame(bundle, validation, "validation")
    test_metrics, test_output = predict_frame(bundle, test, "test_unseen_questions_exploratory")

    # Compare replayed metrics with the original candidate build report.
    saved_val = build_report.get("validation_metrics_fixed_threshold", {})
    saved_test = build_report.get("test_metrics_fixed_threshold_exploratory", {})
    metric_keys = ["accuracy", "macro_f1", "weighted_f1", "balanced_accuracy"]
    checks["validation_metrics_reproduced"] = all(compare_metric(val_metrics, saved_val, key) for key in metric_keys)
    checks["test_metrics_reproduced"] = all(compare_metric(test_metrics, saved_test, key) for key in metric_keys)

    # Compare prediction CSVs saved with the candidate bundle, if present.
    csv_replay_checks: dict[str, bool | None] = {}
    for name, replay in (("validation_predictions.csv", val_output), ("test_predictions_exploratory.csv", test_output)):
        stored_path = candidate_dir / name
        if not stored_path.is_file():
            csv_replay_checks[name] = None
            continue
        stored = pd.read_csv(stored_path, keep_default_na=False, encoding="utf-8-sig")
        if len(stored) != len(replay) or "response_id" not in stored or "predicted_status" not in stored:
            csv_replay_checks[name] = False
            continue
        stored = stored.set_index("response_id").sort_index()
        current = replay.set_index("response_id").sort_index()
        id_match = stored.index.equals(current.index)
        pred_match = id_match and stored.predicted_status.astype(str).equals(current.predicted_status.astype(str))
        if "probability_diagnosed_single" in stored and id_match:
            prob_match = np.allclose(
                pd.to_numeric(stored.probability_diagnosed_single),
                pd.to_numeric(current.probability_diagnosed_single),
                atol=1e-10,
                rtol=1e-10,
            )
        else:
            prob_match = False
        csv_replay_checks[name] = bool(id_match and pred_match and prob_match)
    checks["saved_prediction_csvs_reproduced"] = all(value is True for value in csv_replay_checks.values()) if csv_replay_checks else False

    audit_status = "PASS" if all(checks.values()) else "WARNING"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    audit_dir = root / "artifacts" / f"diagnosis_gate_candidate_audit_v0_3_0_{stamp}"
    audit_dir.mkdir(parents=True, exist_ok=False)
    val_output.to_csv(audit_dir / "validation_replay.csv", index=False, encoding="utf-8-sig")
    test_output.to_csv(audit_dir / "test_replay_exploratory.csv", index=False, encoding="utf-8-sig")

    report = {
        "status": audit_status,
        "task": "read_only_diagnosis_gate_candidate_bundle_audit",
        "candidate_dir": str(candidate_dir),
        "audit_dir": str(audit_dir),
        "candidate_id": CANDIDATE_ID,
        "threshold": float(bundle["threshold"]),
        "checks": checks,
        "source_hashes": hash_results,
        "prediction_csv_replay_checks": csv_replay_checks,
        "input_summary": input_summary,
        "validation_replay_metrics": val_metrics,
        "test_replay_metrics_exploratory": test_metrics,
        "model_file_sha256": sha256_file(required_files["model"]),
        "project_review_assumption": {
            "user_directed_approval_assumption_recorded": True,
            "source_review_status_preserved": input_summary.get("source_review_status_distribution"),
        },
        "limitations": [
            "This is an artifact integrity and inference replay audit, not a new independent model evaluation.",
            "The existing validation and test sets have already been used in prior model selection and exploratory analysis.",
            "Source responses remain synthetic_procedural and source review_status remains pending_human_review.",
            "A fresh independent, locked evaluation set is required before production approval.",
        ],
    }
    write_json(audit_dir / "candidate_bundle_audit_report.json", report)

    print(json.dumps({
        "status": audit_status,
        "task": report["task"],
        "audit_dir": str(audit_dir),
        "candidate_dir": str(candidate_dir),
        "checks_passed": sum(bool(value) for value in checks.values()),
        "checks_total": len(checks),
        "failed_or_warning_checks": [key for key, value in checks.items() if not value],
        "threshold": float(bundle["threshold"]),
        "validation_metrics": {key: val_metrics[key] for key in metric_keys},
        "test_metrics_exploratory": {key: test_metrics[key] for key in metric_keys},
        "confusion_matrix_test_exploratory": test_metrics["confusion_matrix"],
        "source_data_changed": False,
        "candidate_bundle_changed": False,
        "production_approved": False,
    }, ensure_ascii=False, indent=2))
    return 0 if audit_status == "PASS" else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
