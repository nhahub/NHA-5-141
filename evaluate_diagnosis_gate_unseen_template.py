#!/usr/bin/env python3
"""Grouped unseen-template evaluation for the Adaptive Tutor AI diagnosis gate.

Five deterministic folds. Per fold:
- six answer-template IDs are train-only;
- two different template IDs are validation-only;
- two different template IDs are test-only.

Across folds, each template is used as test exactly once and validation exactly once.
Canonical split roles are preserved: only original train rows fit models, only
original validation rows select a candidate, and only original test_unseen_questions
rows are evaluated. The script does not modify source data or promote/save a model.

The source CSV provenance is preserved. A user-directed approval assumption can be
recorded in the report, but it does not rewrite the source review_status fields.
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
from sklearn.metrics import confusion_matrix, f1_score

import train_diagnosis_eligibility_gate as gate

DATASET_VERSION = "0.3.0"
BUILD_VERSION = "0.3.1"
FOLD_COUNT = 5


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare_data(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, Any]]:
    proc = root / "data" / "processed"
    paths = {
        "diagnosis": proc / "misconception_diagnosis.csv",
        "questions": proc / "questions.csv",
        "concepts": proc / "concepts.csv",
        "master": proc / "responses_master.csv",
    }
    missing = [str(p) for p in paths.values() if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise FileNotFoundError("Required input files are missing/empty:\n" + "\n".join(missing))

    diagnosis = read_csv(paths["diagnosis"])
    questions = read_csv(paths["questions"])
    concepts = read_csv(paths["concepts"])
    master = read_csv(paths["master"])

    required = {
        "diagnosis": {"response_id", "question_id", "concept_id", "student_answer", "correctness_label", "diagnosis_status", "primary_misconception_id", "split"},
        "questions": {"question_id", "concept_id", "question_text"},
        "concepts": {"concept_id", "concept_name"},
        "master": {"response_id", "template_id", "template_family", "response_origin", "review_status"},
    }
    for name, frame in [("diagnosis", diagnosis), ("questions", questions), ("concepts", concepts), ("master", master)]:
        absent = sorted(required[name] - set(frame.columns))
        if absent:
            raise ValueError(f"{name} is missing required columns: {absent}")

    for name, frame, key in [
        ("diagnosis", diagnosis, "response_id"),
        ("questions", questions, "question_id"),
        ("concepts", concepts, "concept_id"),
        ("master", master, "response_id"),
    ]:
        if frame[key].astype(str).str.strip().eq("").any():
            raise ValueError(f"Empty {key} found in {name}")
        if frame[key].duplicated().any():
            raise ValueError(f"Duplicate {key} found in {name}")

    if set(diagnosis.diagnosis_status.astype(str)) != gate.ALLOWED_STATUSES:
        raise ValueError(f"Expected statuses {sorted(gate.ALLOWED_STATUSES)}")
    if set(diagnosis.split.astype(str)) != gate.EXPECTED_SPLITS:
        raise ValueError(f"Unexpected split values: {sorted(set(diagnosis.split.astype(str)))}")
    if set(diagnosis.correctness_label.astype(str)) != {"incorrect", "partially_correct"}:
        raise ValueError("Diagnosis gate input must contain only incorrect/partially_correct responses")
    if diagnosis.student_answer.astype(str).str.strip().eq("").any():
        raise ValueError("Empty student_answer found")

    diag_mask = diagnosis.diagnosis_status.astype(str).eq("diagnosed_single")
    unclassified_mask = diagnosis.diagnosis_status.astype(str).eq("unclassified_error")
    if diagnosis.loc[diag_mask, "primary_misconception_id"].astype(str).str.strip().eq("").any():
        raise ValueError("diagnosed_single row has an empty primary_misconception_id")
    if diagnosis.loc[unclassified_mask, "primary_misconception_id"].astype(str).str.strip().ne("").any():
        raise ValueError("unclassified_error row has a non-empty primary_misconception_id")

    # Verify response-level provenance and attach template IDs for grouping only.
    if set(master.response_origin.astype(str)) != {"synthetic_procedural"}:
        raise ValueError("Unexpected response_origin values in responses_master.csv")
    source_review_statuses = sorted(set(master.review_status.astype(str)))
    if set(master.review_status.astype(str)) != {"pending_human_review"}:
        raise ValueError(
            "Source review_status is not uniformly pending_human_review. "
            "Resolve the source metadata deliberately before running; this script will not overwrite it."
        )
    if master.template_id.astype(str).str.strip().eq("").any():
        raise ValueError("Empty template_id found in responses_master.csv")
    if master.template_family.astype(str).str.strip().eq("").any():
        raise ValueError("Empty template_family found in responses_master.csv")

    fam_per_template = master.groupby("template_id").template_family.nunique()
    templates_per_family = master.groupby("template_family").template_id.nunique()
    if not (fam_per_template.eq(1).all() and templates_per_family.eq(1).all()):
        raise ValueError("template_id and template_family are not one-to-one")

    templates = sorted(master.template_id.astype(str).unique().tolist())
    if len(templates) != 10:
        raise ValueError(f"Expected exactly 10 template IDs, found {len(templates)}")

    master_columns = ["response_id", "template_id", "template_family"]
    template_map = master[master_columns].copy()
    template_map["response_id"] = template_map.response_id.astype(str)
    diagnosis["response_id"] = diagnosis.response_id.astype(str)
    merged = diagnosis.merge(template_map, on="response_id", how="left", validate="one_to_one")
    if merged.template_id.isna().any():
        raise ValueError("Some diagnosis rows have no template_id in responses_master.csv")

    q = questions[["question_id", "concept_id", "question_text"]].copy()
    c = concepts[["concept_id", "concept_name"]].copy()
    q = q.rename(columns={"concept_id": "question_concept_id"})
    merged = merged.merge(q, on="question_id", how="left", validate="many_to_one")
    merged = merged.merge(c, on="concept_id", how="left", validate="many_to_one")
    if merged.question_text.isna().any() or merged.concept_name.isna().any():
        raise ValueError("Missing question/concept metadata after joins")
    if not (merged.concept_id.astype(str) == merged.question_concept_id.astype(str)).all():
        raise ValueError("Response concept_id does not match question concept_id")

    # Ensure every template can support both binary classes.
    per_template_status = merged.groupby("template_id").diagnosis_status.nunique()
    if not per_template_status.eq(2).all():
        raise ValueError("At least one template does not contain both diagnosis eligibility classes")

    counts_by_template = merged.groupby("template_id").size().to_dict()
    if len(set(int(v) for v in counts_by_template.values())) != 1:
        raise ValueError(f"Template groups are not equally sized: {counts_by_template}")

    summary = {
        "diagnosis_rows": int(len(merged)),
        "unique_templates": int(len(templates)),
        "template_row_counts": {str(k): int(v) for k, v in counts_by_template.items()},
        "status_distribution": {str(k): int(v) for k, v in merged.diagnosis_status.value_counts().items()},
        "split_distribution": {str(k): int(v) for k, v in merged.split.value_counts().items()},
        "response_origin_distribution": {str(k): int(v) for k, v in master.response_origin.value_counts().items()},
        "source_review_status_distribution": {str(k): int(v) for k, v in master.review_status.value_counts().items()},
        "template_id_used_as_feature": False,
    }
    return merged, master, templates, summary


def select_candidate(train: pd.DataFrame, validation: pd.DataFrame) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    variants = ["answer_only", "question_answer", "question_concept_answer"]
    model_names = ["logistic_regression", "linear_svc"]
    class_weights: list[str | None] = [None, "balanced"]
    y_train = train.diagnosis_status.astype(str)
    y_val = validation.diagnosis_status.astype(str)
    candidate_rows: list[dict[str, Any]] = []
    fitted: dict[str, Any] = {}

    for variant in variants:
        x_train = gate.build_text(train, variant)
        x_val = gate.build_text(validation, variant)
        for model_name in model_names:
            for class_weight in class_weights:
                pipeline = gate.build_pipeline(model_name, class_weight)
                pipeline.fit(x_train, y_train)
                pred = pipeline.predict(x_val)
                metrics = gate.calculate_metrics(y_val, pred)
                candidate_id = f"{model_name}__{variant}__{class_weight or 'none'}"
                fitted[candidate_id] = pipeline
                candidate_rows.append({
                    "candidate_id": candidate_id,
                    "model": model_name,
                    "input_variant": variant,
                    "class_weight": class_weight or "none",
                    "training_rows": int(len(train)),
                    "validation_rows": int(len(validation)),
                    "validation_accuracy": metrics["accuracy"],
                    "validation_macro_f1": metrics["macro_f1"],
                    "validation_balanced_accuracy": metrics["balanced_accuracy"],
                })

    comparison = pd.DataFrame(candidate_rows).sort_values(
        ["validation_macro_f1", "validation_balanced_accuracy", "validation_accuracy", "candidate_id"],
        ascending=[False, False, False, True],
        kind="mergesort",
    )
    best_id = str(comparison.iloc[0].candidate_id)
    return {"candidate_id": best_id, "row": comparison.iloc[0].to_dict(), "pipeline": fitted[best_id]}, candidate_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Unseen-template evaluation for the Adaptive Tutor AI diagnosis eligibility gate")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root")
    parser.add_argument("--acknowledge-synthetic-data", action="store_true", help="Acknowledge that response text remains synthetic")
    parser.add_argument(
        "--record-user-approval-assumption",
        action="store_true",
        help="Record the user's instruction to treat the dataset as approved; does not rewrite source provenance fields.",
    )
    args = parser.parse_args()
    if not args.acknowledge_synthetic_data:
        parser.error("Pass --acknowledge-synthetic-data because response text is synthetic.")

    root = args.root.resolve()
    data, master, templates, input_summary = prepare_data(root)

    # Deterministic pairs. In each fold, the next pair is validation, current pair is test.
    pairs = [templates[i:i + 2] for i in range(0, 10, 2)]
    if len(pairs) != FOLD_COUNT or any(len(p) != 2 for p in pairs):
        raise RuntimeError("Unable to form five pairs of template IDs")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_dir = root / "artifacts" / f"diagnosis_gate_unseen_template_v{DATASET_VERSION.replace('.', '_')}_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    all_candidate_rows: list[dict[str, Any]] = []
    fold_records: list[dict[str, Any]] = []
    oof_frames: list[pd.DataFrame] = []
    test_templates_seen: list[str] = []
    val_templates_seen: list[str] = []

    for i in range(FOLD_COUNT):
        test_templates = pairs[i]
        val_templates = pairs[(i + 1) % FOLD_COUNT]
        train_templates = [t for t in templates if t not in set(test_templates) | set(val_templates)]
        fold_name = f"fold_{i + 1}"
        if len(train_templates) != 6 or len(val_templates) != 2 or len(test_templates) != 2:
            raise RuntimeError(f"Invalid template partition in {fold_name}")
        if set(train_templates) & set(val_templates) or set(train_templates) & set(test_templates) or set(val_templates) & set(test_templates):
            raise RuntimeError(f"Template overlap in {fold_name}")

        train = data[data.template_id.isin(train_templates) & data.split.eq("train")].copy()
        validation = data[data.template_id.isin(val_templates) & data.split.eq("validation")].copy()
        test = data[data.template_id.isin(test_templates) & data.split.eq("test_unseen_questions")].copy()

        for part_name, part in [("train", train), ("validation", validation), ("test", test)]:
            if part.empty:
                raise ValueError(f"Empty {part_name} partition in {fold_name}")
            if set(part.diagnosis_status.astype(str)) != gate.ALLOWED_STATUSES:
                raise ValueError(f"{part_name} partition lacks one or more eligibility statuses in {fold_name}")
        if set(train.split.astype(str)) != {"train"}:
            raise ValueError(f"Non-train rows entered training in {fold_name}")
        if set(validation.split.astype(str)) != {"validation"}:
            raise ValueError(f"Non-validation rows entered validation in {fold_name}")
        if set(test.split.astype(str)) != {"test_unseen_questions"}:
            raise ValueError(f"Non-test rows entered test in {fold_name}")

        ids = [set(x.response_id.astype(str)) for x in [train, validation, test]]
        if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
            raise ValueError(f"Response ID overlap across partitions in {fold_name}")
        if set(train.template_id) & set(validation.template_id) or set(train.template_id) & set(test.template_id) or set(validation.template_id) & set(test.template_id):
            raise ValueError(f"Observed template overlap across partitions in {fold_name}")

        best, candidates = select_candidate(train, validation)
        for row in candidates:
            row["fold"] = fold_name
        all_candidate_rows.extend(candidates)

        y_true = test.diagnosis_status.astype(str).tolist()
        y_pred = best["pipeline"].predict(gate.build_text(test, str(best["row"]["input_variant"])))
        metrics = gate.calculate_metrics(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred, labels=gate.LABEL_ORDER)

        fold_predictions = pd.DataFrame({
            "fold": fold_name,
            "response_id": test.response_id.astype(str).to_numpy(),
            "question_id": test.question_id.astype(str).to_numpy(),
            "concept_id": test.concept_id.astype(str).to_numpy(),
            "template_id": test.template_id.astype(str).to_numpy(),
            "correctness_label": test.correctness_label.astype(str).to_numpy(),
            "true_status": np.asarray(y_true, dtype=str),
            "predicted_status": np.asarray(y_pred, dtype=str),
            "split": test.split.astype(str).to_numpy(),
        })
        oof_frames.append(fold_predictions)
        test_templates_seen.extend(test_templates)
        val_templates_seen.extend(val_templates)

        fold_records.append({
            "fold": fold_name,
            "training_template_ids": train_templates,
            "validation_template_ids": val_templates,
            "test_template_ids": test_templates,
            "partition_rows": {"train": int(len(train)), "validation": int(len(validation)), "test": int(len(test))},
            "selected_candidate": {
                "candidate_id": best["candidate_id"],
                "model": str(best["row"]["model"]),
                "input_variant": str(best["row"]["input_variant"]),
                "class_weight": str(best["row"]["class_weight"]),
                "validation_macro_f1": float(best["row"]["validation_macro_f1"]),
                "validation_balanced_accuracy": float(best["row"]["validation_balanced_accuracy"]),
            },
            "test_metrics": metrics,
            "test_confusion_matrix": cm.tolist(),
        })
        print(
            f"{fold_name}: done | train={len(train)} val={len(validation)} test={len(test)} | "
            f"selected={best['candidate_id']} | test_macro_f1={metrics['macro_f1']:.4f}"
        )

    if sorted(test_templates_seen) != templates or len(set(test_templates_seen)) != len(templates):
        raise RuntimeError("Every template must appear in test exactly once")
    if sorted(val_templates_seen) != templates or len(set(val_templates_seen)) != len(templates):
        raise RuntimeError("Every template must appear in validation exactly once")

    oof = pd.concat(oof_frames, ignore_index=True)
    canonical_test = data[data.split.eq("test_unseen_questions")]
    if len(oof) != len(canonical_test) or set(oof.response_id) != set(canonical_test.response_id.astype(str)):
        raise RuntimeError("OOF test predictions do not cover each original test response exactly once")
    if oof.response_id.duplicated().any():
        raise RuntimeError("Duplicate response_id in OOF predictions")

    y_true = oof.true_status.astype(str).tolist()
    y_pred = oof.predicted_status.astype(str).tolist()
    pooled = gate.calculate_metrics(y_true, y_pred)
    pooled_cm = confusion_matrix(y_true, y_pred, labels=gate.LABEL_ORDER)
    pooled["test_rows"] = int(len(oof))
    pooled["fold_macro_f1_mean"] = float(np.mean([f["test_metrics"]["macro_f1"] for f in fold_records]))
    pooled["fold_macro_f1_std"] = float(np.std([f["test_metrics"]["macro_f1"] for f in fold_records], ddof=0))
    pooled["confusion_matrix"] = pooled_cm.tolist()

    oof.to_csv(output_dir / "diagnosis_gate_unseen_template_oof_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pooled_cm, index=gate.LABEL_ORDER, columns=gate.LABEL_ORDER).rename_axis("actual\\predicted").to_csv(
        output_dir / "diagnosis_gate_unseen_template_oof_confusion_matrix.csv", encoding="utf-8-sig"
    )
    pd.DataFrame(all_candidate_rows).to_csv(output_dir / "validation_candidate_comparison_by_fold.csv", index=False, encoding="utf-8-sig")

    fold_summary = []
    for f in fold_records:
        fold_summary.append({
            "fold": f["fold"],
            "train_rows": f["partition_rows"]["train"],
            "validation_rows": f["partition_rows"]["validation"],
            "test_rows": f["partition_rows"]["test"],
            "test_accuracy": f["test_metrics"]["accuracy"],
            "test_macro_f1": f["test_metrics"]["macro_f1"],
            "test_balanced_accuracy": f["test_metrics"]["balanced_accuracy"],
            "selected_candidate": f["selected_candidate"]["candidate_id"],
            "test_templates": ";".join(f["test_template_ids"]),
        })
    pd.DataFrame(fold_summary).to_csv(output_dir / "fold_summary.csv", index=False, encoding="utf-8-sig")

    report = {
        "status": "PASS",
        "task": "diagnosis_eligibility_gate_unseen_template_evaluation",
        "dataset_version": DATASET_VERSION,
        "build_version": BUILD_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "input_summary": input_summary,
        "design": {
            "fold_count": FOLD_COUNT,
            "templates_per_fold": {"train": 6, "validation": 2, "test": 2},
            "candidate_fits": int(len(all_candidate_rows)),
            "candidates_per_fold": 12,
            "selection_metric": "validation_macro_f1; tie-breakers=validation_balanced_accuracy, validation_accuracy, candidate_id",
            "selection_used_test": False,
            "test_evaluations": FOLD_COUNT,
            "each_template_tested_once": True,
            "each_template_validated_once": True,
            "template_id_used_as_model_input": False,
            "canonical_split_roles_preserved": True,
            "original_test_rows_used_for_fit_or_selection": False,
            "all_original_test_rows_receive_exactly_one_oof_prediction": True,
            "model_artifacts_saved": False,
        },
        "pooled_oof_test_metrics": pooled,
        "folds": fold_records,
        "project_review_assumption": {
            "user_directed_assumption_recorded": bool(args.record_user_approval_assumption),
            "interpretation": "The project may proceed operationally on the user's requested approval assumption." if args.record_user_approval_assumption else "No approval assumption was added by this run.",
            "source_csv_review_status_preserved": input_summary["source_review_status_distribution"],
        },
        "limitations": [
            "This experiment evaluates diagnosed_single versus unclassified_error only, on incorrect/partially_correct responses.",
            "Template holdout covers the ten controlled template IDs in this synthetic dataset, not the full diversity of naturally written student answers.",
            "All response text remains synthetic_procedural; passing a dataset review assumption does not make these responses real-student samples.",
            "This diagnostic evaluates transfer across held-out template IDs while preserving the original question-based split roles.",
            "No single deployable model is selected or promoted by this multi-fold diagnostic.",
        ],
        "data_changed": False,
        "original_gate_model_changed": False,
    }
    write_json(output_dir / "diagnosis_gate_unseen_template_report.json", report)

    md = [
        "# Diagnosis Eligibility Gate — Unseen Template Evaluation",
        "",
        "## Evaluation design",
        "- Five deterministic folds: 6 training templates, 2 validation templates, 2 test templates per fold.",
        "- Each template appears in test exactly once and validation exactly once.",
        "- The template ID is used only to create groups, never as a model feature.",
        "- The original train/validation/test roles are preserved; original test rows are not used for fitting or selection.",
        "- Twelve candidates are compared on each fold's validation partition; one selected candidate is evaluated on that fold's test partition.",
        "- No model is promoted or saved by this diagnostic.",
        "",
        "## Pooled out-of-fold test results",
        "",
        f"- Test rows: {pooled['test_rows']}",
        f"- Accuracy: {pooled['accuracy']:.4f}",
        f"- Macro-F1: {pooled['macro_f1']:.4f}",
        f"- Balanced accuracy: {pooled['balanced_accuracy']:.4f}",
        f"- Mean fold Macro-F1: {pooled['fold_macro_f1_mean']:.4f}",
        f"- Fold Macro-F1 standard deviation: {pooled['fold_macro_f1_std']:.4f}",
        "",
        "## Review assumption and provenance",
        f"- User-directed approval assumption recorded: {bool(args.record_user_approval_assumption)}",
        f"- Source review_status values preserved: {input_summary['source_review_status_distribution']}",
        "- Response text provenance remains synthetic_procedural.",
        "",
        "## Limitations",
        *[f"- {item}" for item in report["limitations"]],
    ]
    (output_dir / "DIAGNOSIS_GATE_UNSEEN_TEMPLATE_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(json.dumps({
        "status": "PASS",
        "task": report["task"],
        "output_dir": str(output_dir),
        "folds_completed": len(fold_records),
        "candidate_fits": len(all_candidate_rows),
        "test_evaluations": FOLD_COUNT,
        "oof_test_rows": int(len(oof)),
        "pooled_test_metrics": {
            "accuracy": pooled["accuracy"],
            "macro_f1": pooled["macro_f1"],
            "balanced_accuracy": pooled["balanced_accuracy"],
            "fold_macro_f1_mean": pooled["fold_macro_f1_mean"],
            "fold_macro_f1_std": pooled["fold_macro_f1_std"],
        },
        "each_template_tested_once": True,
        "each_template_validated_once": True,
        "selection_used_test": False,
        "data_changed": False,
        "original_gate_model_changed": False,
        "user_approval_assumption_recorded": bool(args.record_user_approval_assumption),
        "source_review_status_preserved": input_summary["source_review_status_distribution"],
        "synthetic_text_notice": "Responses remain synthetic_procedural; this diagnostic does not establish real-student generalization.",
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
