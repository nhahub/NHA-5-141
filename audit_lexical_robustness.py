#!/usr/bin/env python3
"""Controlled lexical-variation stress test for Adaptive Tutor AI v0.3.0.

Evaluates saved correctness and 12-way misconception baselines on the original
unseen-question test rows and on a deterministic, meaning-oriented lexical
substitution of those same answers. This is a diagnostic stress test on
synthetic, pending-review data; it is not human paraphrase validation.

The script reads source data and saved models only. It writes a timestamped
report directory under artifacts/ and never modifies source data or models.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

VERSION = "0.3.0"
DEFAULT_BASELINE = Path("artifacts/baseline_v0_3_0_20261117_171517")

# Global replacements applied identically to all test answers, independent of
# the true label. Longer phrases are handled before shorter component terms.
# These are controlled lexical substitutions, not claims of perfect synonyms.
REPLACEMENTS: list[tuple[str, str]] = [
    (r"\blearning[\s-]+rate\b", "update step size"),
    (r"\bgradient descent\b", "iterative optimization procedure"),
    (r"\bderivative\b", "rate of change"),
    (r"\bgradient\b", "slope signal"),
    (r"\bovershooting\b", "jumping past the target"),
    (r"\bovershoot\b", "jump past the target"),
    (r"\bdiverges\b", "moves away from the solution"),
    (r"\bdiverge\b", "move away from the solution"),
    (r"\bepochs\b", "full passes through the training examples"),
    (r"\bepoch\b", "full pass through the training examples"),
    (r"\btraining score\b", "fit-set performance"),
    (r"\btraining result\b", "fit-set result"),
    (r"\btraining data\b", "fitting examples"),
    (r"\bunseen data\b", "new cases not used during fitting"),
    (r"\bgeneralization\b", "performance on new cases"),
    (r"\bcomplexity\b", "model structural size"),
    (r"\boverfitting\b", "memorization of fitting examples"),
    (r"\boverfit\b", "memorize fitting examples"),
    (r"\bunderfitting\b", "failure to capture the underlying pattern"),
    (r"\bunderfit\b", "fail to capture the underlying pattern"),
    (r"\blogistic regression\b", "the named classification method"),
    (r"\blogistic\b", "the named classification method"),
    (r"\bclass labels\b", "category codes"),
    (r"\bthresholds\b", "decision cutoffs"),
    (r"\bthreshold\b", "decision cutoff"),
    (r"\bcutoff\b", "decision boundary"),
    (r"\bvalidation set\b", "development holdout"),
    (r"\bvalidation data\b", "development holdout data"),
    (r"\bvalidation split\b", "development holdout partition"),
    (r"\bvalidation\b", "development holdout"),
    (r"\btest set\b", "final evaluation holdout"),
    (r"\btest data\b", "final evaluation data"),
    (r"\btest split\b", "final evaluation partition"),
    (r"\btest performance\b", "final evaluation performance"),
    (r"\btest\b", "final evaluation"),
    (r"\bweights\b", "model parameters"),
    (r"\bweight\b", "model parameter"),
]


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    return pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")


def lexical_variant(text: str) -> tuple[str, dict[str, int]]:
    value = str(text)
    counts: dict[str, int] = {}
    for pattern, replacement in REPLACEMENTS:
        value, n = re.subn(pattern, replacement, value, flags=re.IGNORECASE)
        if n:
            counts[pattern] = n
    return value, counts


def metric_pack(y_true: list[str], y_pred: np.ndarray, labels: list[str]) -> dict[str, Any]:
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "rows": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "per_class": {
            label: {
                key: float(report[label][key]) if key != "support" else int(report[label][key])
                for key in ("precision", "recall", "f1-score", "support")
            }
            for label in labels
        },
        "confusion_matrix": cm.tolist(),
        "labels": labels,
    }


def load_bundle(path: Path, expected_task: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise ValueError(f"Unexpected model bundle format: {path}")
    if bundle.get("dataset_version") != VERSION:
        raise ValueError(f"Unexpected dataset version in {path}: {bundle.get('dataset_version')}")
    if bundle.get("task") is None or expected_task not in str(bundle.get("task")):
        raise ValueError(f"Unexpected task metadata in {path}: {bundle.get('task')}")
    if bundle.get("input_variant") != "answer_only":
        raise ValueError(
            f"This audit expects the saved answer_only baseline; found {bundle.get('input_variant')}"
        )
    if bundle.get("training_split_only") is not True:
        raise ValueError(f"Model is not marked as training-split-only: {path}")
    return bundle


def save_task_outputs(
    out_dir: Path,
    task: str,
    y_true: list[str],
    labels: list[str],
    original_pred: np.ndarray,
    variant_pred: np.ndarray,
    ids: list[str],
) -> dict[str, Any]:
    original_metrics = metric_pack(y_true, original_pred, labels)
    variant_metrics = metric_pack(y_true, variant_pred, labels)
    changed = int(np.sum(original_pred != variant_pred))
    stability = float(1.0 - changed / len(y_true)) if y_true else 0.0

    for scenario, predictions, metrics in [
        ("original", original_pred, original_metrics),
        ("lexical_variant", variant_pred, variant_metrics),
    ]:
        cm = pd.DataFrame(metrics["confusion_matrix"], index=labels, columns=labels)
        cm.index.name = "actual\\predicted"
        cm.to_csv(out_dir / f"{task}_{scenario}_confusion_matrix.csv", encoding="utf-8-sig")
        pd.DataFrame({
            "response_id": ids,
            "true_label": y_true,
            "predicted_label": predictions.astype(str),
        }).to_csv(out_dir / f"{task}_{scenario}_predictions.csv", index=False, encoding="utf-8-sig")

    return {
        "original_test": original_metrics,
        "lexically_substituted_test": variant_metrics,
        "prediction_stability": stability,
        "changed_predictions": changed,
        "rows": len(y_true),
        "interpretation": (
            "Difference is a controlled lexical-substitution sensitivity signal. "
            "It is not a natural-language paraphrase benchmark or proof of semantic understanding."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit lexical robustness on the synthetic unseen-question test set")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--acknowledge-synthetic-data", action="store_true")
    args = parser.parse_args()
    if not args.acknowledge_synthetic_data:
        parser.error("Pass --acknowledge-synthetic-data; outputs are diagnostic on synthetic data only.")

    root = args.root.resolve()
    baseline_dir = args.baseline_dir if args.baseline_dir.is_absolute() else (root / args.baseline_dir)
    if not (root / "data").is_dir():
        raise SystemExit(f"No data directory under project root: {root}")

    correctness_bundle = load_bundle(baseline_dir / "correctness_baseline.joblib", "correctness")
    misconception_bundle = load_bundle(baseline_dir / "misconception_baseline.joblib", "misconception")

    correctness_test = read_csv(root / "data/splits/test_unseen_questions.csv")
    misconception_all = read_csv(root / "data/processed/misconception_training.csv")
    misconception_test = misconception_all[misconception_all.split == "test_unseen_questions"].copy()

    for name, frame in [("correctness_test", correctness_test), ("misconception_test", misconception_test)]:
        for col in ["response_id", "student_answer"]:
            if col not in frame.columns:
                raise ValueError(f"{name} missing required column {col}")
        if frame.response_id.duplicated().any():
            raise ValueError(f"{name} has duplicate response IDs")
        if frame.student_answer.astype(str).str.strip().eq("").any():
            raise ValueError(f"{name} has empty student answers")
        if "review_status" in frame and set(frame.review_status) != {"pending_human_review"}:
            raise ValueError(f"{name} review_status is not uniformly pending_human_review")

    # The selected models are answer-only. The same deterministic transformation
    # is applied to every test response, without consulting its label.
    test_frames = {
        "correctness": (correctness_test, "correctness_label", correctness_bundle),
        "misconception": (misconception_test, "primary_misconception_id", misconception_bundle),
    }
    out_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = root / "artifacts" / f"lexical_robustness_v0_3_0_{out_stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    results: dict[str, Any] = {}
    replacement_totals: dict[str, int] = {}

    for task, (frame, target_col, bundle) in test_frames.items():
        if target_col not in frame.columns:
            raise ValueError(f"{task} test data missing target column {target_col}")
        texts = frame.student_answer.astype(str).tolist()
        altered: list[str] = []
        for text in texts:
            new_text, counts = lexical_variant(text)
            altered.append(new_text)
            for pattern, count in counts.items():
                replacement_totals[pattern] = replacement_totals.get(pattern, 0) + count

        pipeline = bundle["pipeline"]
        y_true = frame[target_col].astype(str).tolist()
        labels = [str(x) for x in bundle.get("classes", sorted(set(y_true)))]
        original_pred = pipeline.predict(texts)
        variant_pred = pipeline.predict(altered)
        results[task] = save_task_outputs(
            out_dir,
            task,
            y_true,
            labels,
            np.asarray(original_pred),
            np.asarray(variant_pred),
            frame.response_id.astype(str).tolist(),
        )

    report = {
        "audit": "lexical_robustness_stress_test",
        "dataset_version": VERSION,
        "status": "COMPLETED_DIAGNOSTIC",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_dir": str(baseline_dir),
        "test_design": {
            "source": "original unseen-question test rows only",
            "transformation": "deterministic global lexical substitutions applied to student_answer",
            "substitutions_are_label_independent": True,
            "test_labels_used_for_transformation": False,
            "training_or_validation_performed": False,
            "models_modified": False,
            "source_data_modified": False,
            "synthetic_data_only": True,
        },
        "replacement_counts": replacement_totals,
        "tasks": results,
        "limitations": [
            "Responses are synthetic and pending human review.",
            "Lexical substitutions are deterministic and AI-authored; they are not human-authored paraphrases.",
            "Some substitutions may alter nuance or produce less natural wording; inspect examples before interpreting score changes.",
            "A stable score does not establish real-student generalization or semantic understanding.",
            "The 12-way misconception model has no reject/abstain class; it always selects one of 12 diagnoses for any supplied text.",
        ],
        "next_design_requirement": (
            "Before application integration, add a diagnosis eligibility/rejection gate for no_misconception, "
            "unclassified_error, insufficient_evidence, and off_topic cases."
        ),
    }
    (out_dir / "lexical_robustness_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary = {
        "status": "PASS",
        "output_dir": str(out_dir),
        "correctness": {
            "original_macro_f1": results["correctness"]["original_test"]["macro_f1"],
            "lexical_variant_macro_f1": results["correctness"]["lexically_substituted_test"]["macro_f1"],
            "prediction_stability": results["correctness"]["prediction_stability"],
        },
        "misconception": {
            "original_macro_f1": results["misconception"]["original_test"]["macro_f1"],
            "lexical_variant_macro_f1": results["misconception"]["lexically_substituted_test"]["macro_f1"],
            "prediction_stability": results["misconception"]["prediction_stability"],
        },
        "source_data_changed": False,
        "baseline_models_changed": False,
        "human_review": "PENDING",
        "synthetic_data_notice": "Diagnostic only; no real-student generalization claim.",
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
