#!/usr/bin/env python3
"""Detailed error analysis for Diagnosis Gate unseen-template OOF predictions."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

LABELS = ["diagnosed_single", "unclassified_error"]


def metrics_for(frame: pd.DataFrame) -> dict[str, Any]:
    y_true = frame["true_status"].astype(str)
    y_pred = frame["predicted_status"].astype(str)
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    out: dict[str, Any] = {
        "n": int(len(frame)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }
    for i, label in enumerate(LABELS):
        key = "diagnosed_single" if label == LABELS[0] else "unclassified_error"
        out[f"{key}_precision"] = float(p[i])
        out[f"{key}_recall"] = float(r[i])
        out[f"{key}_f1"] = float(f[i])
        out[f"{key}_support"] = int(s[i])
    return out


def grouped_metrics(frame: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = []
    for value, group in frame.groupby(by, dropna=False, sort=True):
        row = {by: str(value)}
        row.update(metrics_for(group))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path, help="Existing diagnosis_gate_unseen_template output directory")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root containing data/processed")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    root = args.root.resolve()
    pred_path = run_dir / "diagnosis_gate_unseen_template_oof_predictions.csv"
    if not pred_path.is_file():
        raise FileNotFoundError(f"OOF prediction file not found: {pred_path}")
    pred = pd.read_csv(pred_path, keep_default_na=False, encoding="utf-8-sig")
    required = {"fold", "response_id", "question_id", "concept_id", "template_id", "correctness_label", "true_status", "predicted_status"}
    missing = sorted(required - set(pred.columns))
    if missing:
        raise ValueError(f"OOF predictions missing columns: {missing}")
    if pred["response_id"].duplicated().any():
        raise ValueError("Duplicate response_id found in OOF predictions")
    if set(pred.true_status.astype(str)) != set(LABELS) or not set(pred.predicted_status.astype(str)).issubset(set(LABELS)):
        raise ValueError("Unexpected true/predicted status labels")

    summary = metrics_for(pred)
    cm = confusion_matrix(pred.true_status, pred.predicted_status, labels=LABELS)
    cm_df = pd.DataFrame(cm, index=LABELS, columns=LABELS).rename_axis("actual\\predicted")
    cm_df.to_csv(run_dir / "detailed_oof_confusion_matrix.csv", encoding="utf-8-sig")

    class_report = classification_report(
        pred.true_status, pred.predicted_status, labels=LABELS,
        target_names=LABELS, output_dict=True, zero_division=0
    )
    group_files = {}
    for column, filename in [
        ("fold", "detailed_metrics_by_fold.csv"),
        ("template_id", "detailed_metrics_by_template.csv"),
        ("concept_id", "detailed_metrics_by_concept.csv"),
        ("correctness_label", "detailed_metrics_by_correctness.csv"),
    ]:
        table = grouped_metrics(pred, column)
        table.to_csv(run_dir / filename, index=False, encoding="utf-8-sig")
        group_files[column] = filename

    errors = pred[pred.true_status.astype(str) != pred.predicted_status.astype(str)].copy()
    diag_path = root / "data" / "processed" / "misconception_diagnosis.csv"
    q_path = root / "data" / "processed" / "questions.csv"
    if diag_path.is_file():
        diag = pd.read_csv(diag_path, keep_default_na=False, encoding="utf-8-sig")
        keep = [c for c in ["response_id", "student_answer", "primary_misconception_id", "diagnosis_rationale", "evidence_span"] if c in diag.columns]
        errors = errors.merge(diag[keep], on="response_id", how="left", validate="one_to_one")
    if q_path.is_file():
        questions = pd.read_csv(q_path, keep_default_na=False, encoding="utf-8-sig")
        keep_q = [c for c in ["question_id", "question_text"] if c in questions.columns]
        errors = errors.merge(questions[keep_q], on="question_id", how="left", validate="many_to_one")
    error_cols = [c for c in [
        "fold", "response_id", "question_id", "concept_id", "template_id", "correctness_label",
        "true_status", "predicted_status", "primary_misconception_id", "question_text", "student_answer",
        "diagnosis_rationale", "evidence_span"
    ] if c in errors.columns]
    errors[error_cols].to_csv(run_dir / "detailed_misclassified_examples.csv", index=False, encoding="utf-8-sig")

    report = {
        "rows": int(len(pred)),
        "overall_metrics": summary,
        "confusion_matrix_labels_order": LABELS,
        "confusion_matrix": cm.tolist(),
        "classification_report": class_report,
        "misclassified_rows": int(len(errors)),
        "group_metric_files": group_files,
        "error_examples_file": "detailed_misclassified_examples.csv",
        "interpretation_note": "This analyzes the existing out-of-fold predictions; it does not retrain or modify any model or source data.",
    }
    (run_dir / "detailed_error_analysis.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("\nAdditional CSVs written to:", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
