#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Read-only full test-split evaluation for Adaptive Tutor deterministic feedback.

This script reuses the project's existing models, thresholds, taxonomy and
intervention tables. It evaluates routing/coverage/completeness and reports
classification-alignment diagnostics. It does NOT assess pedagogical learning
gain or claim instructional effectiveness.

The existing test_unseen_questions split has already been inspected; results
are exploratory, not a fresh blind final evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

EXPECTED_SKLEARN_VERSION = "1.9.1"
TEST_SPLIT = "test_unseen_questions"
DIAGNOSED = "diagnosed_single"
UNCLASSIFIED = "unclassified_error"
ABSTAIN = "__ABSTAIN__"
CORRECTNESS_CLASSES = [
    "correct", "partially_correct", "incorrect", "insufficient_evidence", "off_topic"
]
MISCONCEPTION_CLASSES = [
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
REQUIRED_FEEDBACK_FIELDS = [
    "feedback_mode", "feedback_title", "feedback_message", "feedback_hint",
    "feedback_explanation", "remediation_question",
]
EXPECTED_MODE_BY_STATUS = {
    "abstained_by_diagnosis_gate": "diagnostic_clarification",
    "abstained_by_misconception_confidence": "misconception_confidence_clarification",
    "abstained_concept_mismatch": "concept_clarification",
    "abstained_insufficient_evidence": "request_elaboration",
    "no_misconception_for_correct_answer": "positive_reinforcement",
    "off_topic": "rephrase_and_redirect",
}
PREFIX_BY_CONCEPT = {"GD_01": "GD_", "OG_01": "OG_", "RC_01": "RC_", "TV_01": "TV_"}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def metric_block(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict[str, Any]:
    if not y_true:
        return {"n": 0, "accuracy": None, "macro_f1": None, "classification_report": {}}
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0
        ),
        "confusion_matrix_labels": labels,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def expected_feedback_mode(row: pd.Series) -> str:
    status = str(row["pipeline_status"])
    if status == "diagnosed":
        if str(row["correctness_label"]) == "partially_correct":
            return "partial_credit_targeted_remediation"
        return "targeted_misconception_remediation"
    return EXPECTED_MODE_BY_STATUS.get(status, "safe_fallback")


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only full test-split evaluation for Adaptive Feedback Engine")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--correctness-bundle", type=Path, default=Path("artifacts/baseline_v0_3_0_20261117_171517/correctness_baseline.joblib"))
    parser.add_argument("--misconception-bundle", type=Path, default=Path("artifacts/baseline_v0_3_0_20261117_171517/misconception_baseline.joblib"))
    parser.add_argument("--gate-bundle", type=Path, default=Path("artifacts/diagnosis_gate_candidate_v0_3_0_20261117_190356/diagnosis_gate_candidate.joblib"))
    parser.add_argument("--open-set-report", type=Path, default=Path("artifacts/misconception_open_set_abstention_v0_3_0_20261117_213856/misconception_open_set_abstention_report.json"))
    parser.add_argument("--taxonomy-csv", type=Path, default=Path("data/processed/misconceptions.csv"))
    parser.add_argument("--interventions-csv", type=Path, default=Path("data/processed/interventions.csv"))
    parser.add_argument("--expected-sklearn-version", default=EXPECTED_SKLEARN_VERSION)
    parser.add_argument("--acknowledge-synthetic-data", action="store_true", required=True)
    parser.add_argument("--record-user-approval-assumption", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    actual_sklearn = sklearn.__version__
    if args.expected_sklearn_version and actual_sklearn != args.expected_sklearn_version:
        raise RuntimeError(
            f"scikit-learn version mismatch: runtime={actual_sklearn}, expected={args.expected_sklearn_version}. "
            "Use the project's .venv matching the saved model artifacts."
        )

    # Import sibling project modules from the project root.
    sys.path.insert(0, str(root))
    import integrated_inference_candidate as integration
    import evaluate_integrated_open_set_pipeline as integrated_eval
    import adaptive_feedback_engine_candidate as feedback_engine

    def resolve(p: Path) -> Path:
        return p if p.is_absolute() else root / p

    correctness_path = resolve(args.correctness_bundle)
    misconception_path = resolve(args.misconception_bundle)
    gate_path = resolve(args.gate_bundle)
    open_set_path = resolve(args.open_set_report)
    taxonomy_path = resolve(args.taxonomy_csv)
    interventions_path = resolve(args.interventions_csv)

    cb = integration.load_bundle(correctness_path, "correctness bundle")
    mb = integration.load_bundle(misconception_path, "misconception bundle")
    gb = integration.load_bundle(gate_path, "Diagnosis Gate bundle")
    engine = integration.AdaptiveTutorInference(cb, mb, gb)
    misconception_threshold, threshold_report = feedback_engine.read_open_set_threshold(
        open_set_path, misconception_path
    )
    taxonomy_map, intervention_map, reference_status = feedback_engine.load_reference_tables(
        taxonomy_path, interventions_path
    )

    test, diagnosis_test, data_payload = integrated_eval.load_and_validate_data(root)
    scored_test = data_payload["scored_test"]
    inference_input = integrated_eval.make_prediction_input(test)

    # Crucially, targets/provenance are absent from this inference frame.
    predictions = integration.run_inference(engine, inference_input).reset_index(drop=True)
    if predictions["response_id"].astype(str).tolist() != inference_input["response_id"].astype(str).tolist():
        raise ValueError("Prediction IDs/order do not match inference input")
    if predictions["response_id"].duplicated().any():
        raise ValueError("Duplicate response IDs in predictions")

    predictions = feedback_engine.apply_open_set_policy(
        predictions, engine, inference_input, misconception_threshold
    ).reset_index(drop=True)

    feedback_rows: list[dict[str, Any]] = []
    for i, pred in predictions.iterrows():
        feedback_rows.append(feedback_engine.compose_feedback(
            pred.to_dict(), inference_input.iloc[i].to_dict(), taxonomy_map, intervention_map
        ))
    feedback_frame = pd.DataFrame(feedback_rows)
    if len(feedback_frame) != len(inference_input):
        raise ValueError("Feedback row count does not match test row count")

    # Attach source labels only after predictions and feedback have been created.
    truth_cols = ["response_id", "correctness_label", "diagnosis_status", "true_primary_misconception_id"]
    truth = scored_test[truth_cols].copy().rename(columns={
        "correctness_label": "true_correctness_label",
        "diagnosis_status": "true_diagnosis_status",
    })
    final = inference_input.copy()
    pred_extra = predictions.drop(columns=[c for c in inference_input.columns if c in predictions.columns], errors="ignore")
    final = pd.concat([final.reset_index(drop=True), pred_extra.reset_index(drop=True), feedback_frame.reset_index(drop=True)], axis=1)
    final = final.merge(truth, on="response_id", how="left", validate="one_to_one")
    if final["true_correctness_label"].isna().any() or len(final) != len(test):
        raise ValueError("Truth labels failed to align after inference")

    # Stage metrics and end-to-end diagnosis alignment.
    correctness_metrics = metric_block(
        final["true_correctness_label"].astype(str).tolist(),
        final["correctness_label"].astype(str).tolist(),
        CORRECTNESS_CLASSES,
    )

    diag_rows = final[final["true_diagnosis_status"].isin([DIAGNOSED, UNCLASSIFIED])].copy()
    known = diag_rows[diag_rows["true_diagnosis_status"].eq(DIAGNOSED)].copy()
    unknown = diag_rows[diag_rows["true_diagnosis_status"].eq(UNCLASSIFIED)].copy()
    if len(diag_rows) != 720 or len(known) != 540 or len(unknown) != 180:
        raise ValueError(f"Unexpected test diagnosis composition: eligible={len(diag_rows)}, known={len(known)}, unclassified={len(unknown)}")

    known_pred = known["misconception_id"].astype(str).replace("", ABSTAIN).tolist()
    known_true = known["true_primary_misconception_id"].astype(str).tolist()
    known_covered = [p != ABSTAIN for p in known_pred]
    known_correct = [t == p and p != ABSTAIN for t, p in zip(known_true, known_pred)]
    diagnosis_coverage = float(sum(known_covered) / len(known))
    exact_rate = float(sum(known_correct) / len(known))
    covered_accuracy = float(sum(known_correct) / sum(known_covered)) if any(known_covered) else None

    false_specific_unclassified = int(unknown["misconception_id"].astype(str).str.strip().ne("").sum())
    unclassified_rejected = int(unknown["misconception_id"].astype(str).str.strip().eq("").sum())

    # Feedback contract checks.
    missing_field_counts = {
        col: int(final[col].astype(str).str.strip().eq("").sum())
        for col in REQUIRED_FEEDBACK_FIELDS
    }
    expected_modes = final.apply(expected_feedback_mode, axis=1)
    mode_match = final["feedback_mode"].astype(str).to_numpy() == expected_modes.astype(str).to_numpy()
    diagnosed_mask = final["pipeline_status"].astype(str).eq("diagnosed")
    non_diagnosed_mask = ~diagnosed_mask
    no_label_on_abstain = int(final.loc[non_diagnosed_mask, "misconception_id"].astype(str).str.strip().ne("").sum()) == 0
    diagnosed_ids = final.loc[diagnosed_mask, "misconception_id"].astype(str)
    concept_prefix_ok = all(
        value.startswith(PREFIX_BY_CONCEPT.get(str(cid), "__NO_PREFIX__"))
        for value, cid in zip(diagnosed_ids.tolist(), final.loc[diagnosed_mask, "concept_id"].astype(str).tolist())
    )
    taxonomy_found = final.loc[diagnosed_mask, "taxonomy_entry_found"].astype(str).str.lower().eq("true")
    missing_taxonomy_for_diagnosed = int((~taxonomy_found).sum())
    intervention_found = final.loc[diagnosed_mask, "misconception_id"].astype(str).isin(set(intervention_map.keys()))
    missing_intervention_for_diagnosed = int((~intervention_found).sum())

    # Report actual intervention status metadata, without upgrading missing values.
    intervention_status_counts = dict(reference_status.get("intervention_validation_status_counts", {}))
    taxonomy_columns = set(pd.read_csv(taxonomy_path, nrows=0).columns) if taxonomy_path.is_file() else set()
    intervention_columns = set(pd.read_csv(interventions_path, nrows=0).columns) if interventions_path.is_file() else set()
    taxonomy_validation_record = (
        "present_in_taxonomy_csv" if "validation_status" in taxonomy_columns
        else "not_recorded_in_taxonomy_csv"
    )
    intervention_validation_record = (
        "present_in_interventions_csv" if "validation_status" in intervention_columns
        else "not_recorded_in_interventions_csv"
    )

    # Mode / concept / correctness grouped diagnostics.
    by_concept = final.groupby("concept_id", dropna=False).agg(
        rows=("response_id", "count"),
        diagnosed=("misconception_id", lambda x: int(x.astype(str).str.strip().ne("").sum())),
    ).reset_index()
    by_concept["diagnosis_coverage_all_rows"] = by_concept["diagnosed"] / by_concept["rows"]
    by_concept["false_specific_diagnoses_on_unclassified"] = [
        int(unknown.loc[unknown["concept_id"].eq(cid), "misconception_id"].astype(str).str.strip().ne("").sum())
        for cid in by_concept["concept_id"]
    ]
    by_correctness = final.groupby("true_correctness_label", dropna=False).agg(
        rows=("response_id", "count"),
        diagnosis_rows=("misconception_id", lambda x: int(x.astype(str).str.strip().ne("").sum())),
    ).reset_index()
    by_mode = final.groupby(["pipeline_status", "feedback_mode"], dropna=False).size().reset_index(name="rows")

    # Coverage and safety summary across all response types.
    status_counts = {str(k): int(v) for k, v in final["pipeline_status"].value_counts().items()}
    feedback_counts = {str(k): int(v) for k, v in final["feedback_mode"].value_counts().items()}
    specific_diagnosis_count = int(final["misconception_id"].astype(str).str.strip().ne("").sum())
    all_feedback_complete = all(v == 0 for v in missing_field_counts.values())
    all_routes_match = bool(mode_match.all())
    reference_integrity_pass = bool(
        missing_taxonomy_for_diagnosed == 0 and missing_intervention_for_diagnosed == 0
    )
    route_safety_pass = bool(
        no_label_on_abstain and concept_prefix_ok and false_specific_unclassified == 0
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = root / "artifacts" / f"adaptive_feedback_evaluation_v0_3_0_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    predictions_path = out_dir / "adaptive_feedback_test_predictions.csv"
    by_concept_path = out_dir / "feedback_metrics_by_concept.csv"
    by_correctness_path = out_dir / "feedback_metrics_by_correctness.csv"
    by_mode_path = out_dir / "feedback_mode_routing_counts.csv"
    completeness_path = out_dir / "feedback_completeness_audit.csv"
    final.to_csv(predictions_path, index=False, encoding="utf-8-sig")
    by_concept.to_csv(by_concept_path, index=False, encoding="utf-8-sig")
    by_correctness.to_csv(by_correctness_path, index=False, encoding="utf-8-sig")
    by_mode.to_csv(by_mode_path, index=False, encoding="utf-8-sig")
    pd.DataFrame([{
        "rows": len(final),
        **{f"missing_{k}": v for k, v in missing_field_counts.items()},
        "feedback_fields_complete": all_feedback_complete,
        "feedback_mode_matches_pipeline_status": all_routes_match,
        "no_specific_label_on_abstained_rows": no_label_on_abstain,
        "concept_prefix_consistent": concept_prefix_ok,
        "missing_taxonomy_for_diagnosed": missing_taxonomy_for_diagnosed,
        "missing_intervention_for_diagnosed": missing_intervention_for_diagnosed,
    }]).to_csv(completeness_path, index=False, encoding="utf-8-sig")

    report = {
        "status": "PASS" if (
            all_feedback_complete and all_routes_match and route_safety_pass and reference_integrity_pass
        ) else "WARNING",
        "task": "read_only_adaptive_feedback_full_test_evaluation",
        "evaluation_scope": TEST_SPLIT,
        "test_set_status": "exploratory_reused_test_not_fresh_blind_final_test",
        "created_at_local": datetime.now().astimezone().isoformat(),
        "runtime": {"python": sys.version.split()[0], "scikit_learn": actual_sklearn},
        "input_summary": data_payload["counts"],
        "threshold_policy": {
            "diagnosis_gate_threshold": float(engine.threshold),
            "misconception_open_set_threshold": float(misconception_threshold),
            "misconception_score": "maximum row-normalized raw predict_proba across 12 classes",
            "misconception_score_independently_calibrated": False,
            "thresholds_reselected": False,
            "source_open_set_report": str(open_set_path),
        },
        "pipeline_status_distribution": status_counts,
        "feedback_mode_distribution": feedback_counts,
        "feedback_routing_counts": by_mode.to_dict(orient="records"),
        "classification_alignment": {
            "correctness": correctness_metrics,
            "true_diagnosed_rows": int(len(known)),
            "diagnosis_coverage": diagnosis_coverage,
            "accuracy_among_covered_diagnoses": covered_accuracy,
            "exact_correct_diagnosis_rate_over_all_true_diagnosed": exact_rate,
            "correct_final_diagnoses": int(sum(known_correct)),
            "abstained_true_diagnosed_rows": int(len(known) - sum(known_covered)),
            "unclassified_rows": int(len(unknown)),
            "false_specific_diagnoses_on_unclassified": false_specific_unclassified,
            "unclassified_rows_without_specific_diagnosis": unclassified_rejected,
        },
        "feedback_quality_controls": {
            "required_feedback_fields": REQUIRED_FEEDBACK_FIELDS,
            "missing_field_counts": missing_field_counts,
            "all_feedback_fields_non_empty": all_feedback_complete,
            "feedback_mode_matches_predicted_pipeline_status": all_routes_match,
            "feedback_mode_mismatch_rows": int((~mode_match).sum()),
            "no_specific_label_on_abstained_rows": no_label_on_abstain,
            "concept_prefix_consistent_for_diagnosed_rows": bool(concept_prefix_ok),
            "missing_taxonomy_entries_for_diagnosed_rows": missing_taxonomy_for_diagnosed,
            "missing_intervention_entries_for_diagnosed_rows": missing_intervention_for_diagnosed,
            "taxonomy_and_intervention_references_complete_for_diagnosed_rows": reference_integrity_pass,
            "specific_diagnosis_rows": specific_diagnosis_count,
        },
        "taxonomy_and_intervention_reference": {
            **reference_status,
            "taxonomy_keys_loaded": int(len(taxonomy_map)),
            "intervention_keys_loaded": int(len(intervention_map)),
            "taxonomy_validation_metadata": taxonomy_validation_record,
            "intervention_validation_metadata": intervention_validation_record,
            "intervention_validation_status_counts": intervention_status_counts,
            "missing_diagnosis_labels_used": sorted(
                set(diagnosed_ids.tolist()) - set(taxonomy_map.keys())
            ),
        },
        "files": {
            "predictions": str(predictions_path),
            "by_concept": str(by_concept_path),
            "by_correctness": str(by_correctness_path),
            "feedback_mode_counts": str(by_mode_path),
            "completeness_audit": str(completeness_path),
        },
        "controls": {
            "inference_features_only": ["response_id", "question_id", "concept_id", "question_text", "student_answer"],
            "labels_attached_only_after_predictions": True,
            "models_retrained": False,
            "thresholds_reselected": False,
            "source_data_changed": False,
            "model_artifacts_changed": False,
            "production_approved": False,
            "user_approval_assumption_recorded": bool(args.record_user_approval_assumption),
            "source_review_status_preserved": data_payload["counts"].get("source_review_status_distribution", {}),
        },
        "limitations": [
            "This evaluates deterministic feedback routing, completeness, and alignment; it does not measure instructional quality or student learning gain.",
            "The existing test_unseen_questions split was inspected previously, so this is exploratory rather than a fresh blind final test.",
            "All source responses remain synthetic_procedural; generalization to real student responses is not established.",
            "Misconception maximum scores are raw normalized predict_proba ranking scores, not independently calibrated probabilities of diagnosis correctness.",
            "Taxonomy/intervention validation status is only reported when an explicit validation_status field exists; missing metadata is not treated as approval.",
        ],
    }
    report_path = out_dir / "adaptive_feedback_evaluation_report.json"
    write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    print(f"\nAdditional outputs written to: {out_dir}")
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
