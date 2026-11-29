#!/usr/bin/env python3
"""Grouped template-held-out evaluation for Adaptive Tutor AI v0.3.0.

Runs a five-fold, template-disjoint diagnostic. In every fold:
- 6 template IDs are training-only;
- 2 different template IDs are validation-only;
- 2 different template IDs are test-only.

Across the five folds, each of the 10 template IDs appears in test exactly once
and in validation exactly once. Candidate/model selection uses validation only.
Each response receives exactly one out-of-fold (OOF) test prediction.

This is a diagnostic of generalization to held-out synthetic answer templates,
not evidence of generalization to real students. Questions can occur across
multiple template groups by design; this experiment isolates answer-template
style, rather than jointly holding out question IDs and template IDs.
It does not modify source data or the original baseline artifacts.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

import train_baseline_models as base


VERSION = "0.3.0"
FOLD_COUNT = 5


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=base.json_default),
        encoding="utf-8",
    )


def assert_template_design(master: pd.DataFrame) -> list[str]:
    required = {
        "response_id", "question_id", "concept_id", "student_answer",
        "correctness_label", "primary_misconception_id", "template_id",
        "template_family", "response_origin", "review_status",
    }
    base.assert_columns(master, required, "responses_master")
    base.assert_unique_ids(master, "responses_master")

    if set(master.response_origin) != {"synthetic_procedural"}:
        raise ValueError("Expected only synthetic_procedural responses")
    if set(master.review_status) != {"pending_human_review"}:
        raise ValueError("Expected all data to remain pending_human_review")
    if master.template_id.astype(str).str.strip().eq("").any():
        raise ValueError("Empty template_id detected")
    if master.template_family.astype(str).str.strip().eq("").any():
        raise ValueError("Empty template_family detected")

    # The audit output showed a one-to-one mapping; enforce it rather than assume it.
    family_per_template = master.groupby("template_id").template_family.nunique()
    template_per_family = master.groupby("template_family").template_id.nunique()
    if not (family_per_template.eq(1).all() and template_per_family.eq(1).all()):
        raise ValueError("template_id and template_family are not one-to-one")

    templates = sorted(master.template_id.astype(str).unique().tolist())
    if len(templates) != 10:
        raise ValueError(f"Expected 10 unique template IDs, found {len(templates)}")

    # Every template must contain all correctness and diagnosis labels so that
    # each held-out template fold has complete evaluation support.
    correctness = set(base.CORRECTNESS_LABELS)
    misconception = set(base.MISCONCEPTION_LABELS)
    for template_id, group in master.groupby("template_id"):
        if set(group.correctness_label.astype(str)) != correctness:
            raise ValueError(f"Template {template_id} does not contain all correctness labels")
        labels = set(group.loc[group.primary_misconception_id.astype(str).ne(""), "primary_misconception_id"].astype(str))
        if labels != misconception:
            raise ValueError(f"Template {template_id} does not contain all 12 misconception labels")

    # Require uniform 30-per-misconception-per-template support, as found in the audit.
    diagnosed = master[master.primary_misconception_id.astype(str).ne("")]
    counts = diagnosed.groupby(["template_id", "primary_misconception_id"]).size()
    if len(counts) != 10 * 12 or not counts.eq(30).all():
        raise ValueError("Expected exactly 30 rows per template/misconception combination")

    return templates


def add_misconception_inputs(
    misconception_raw: pd.DataFrame,
    questions: pd.DataFrame,
    concepts: pd.DataFrame,
    master: pd.DataFrame,
) -> pd.DataFrame:
    prepared = base.build_misconception_inputs(misconception_raw, questions, concepts)
    template_map = master.set_index("response_id").template_id.astype(str)
    prepared["template_id"] = prepared.response_id.map(template_map)
    if prepared.template_id.isna().any():
        raise ValueError("Some misconception_training rows lack a master template_id")
    prepared["template_id"] = prepared.template_id.astype(str)
    return prepared


def evaluate_fold_task(
    *,
    fold_name: str,
    task_name: str,
    train_sources: list[tuple[str, pd.DataFrame, str | None]],
    validation: pd.DataFrame,
    test: pd.DataFrame,
    target_column: str,
    labels: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], pd.DataFrame]:
    best, candidate_rows = base.fit_candidates(
        task_name=task_name,
        train_sources=train_sources,
        validation=validation,
        labels=labels,
        target_column=target_column,
    )
    source_map = {name: frame for name, frame, _weight in train_sources}
    selected_train = source_map[best["training_source"]]
    best["_baseline_train_labels"] = selected_train[target_column].astype(str).tolist()

    input_column = best["input_column"]
    y_true = test[target_column].astype(str).tolist()
    y_pred = best["pipeline"].predict(test[input_column].astype(str).tolist())
    metrics = base.metric_pack(y_true, y_pred, labels)
    metrics["majority_baseline"] = base.majority_baseline(
        best["_baseline_train_labels"], y_true, labels
    )
    metrics["test_rows"] = len(test)

    predictions = pd.DataFrame({
        "task": task_name,
        "fold": fold_name,
        "response_id": test.response_id.astype(str).to_numpy(),
        "question_id": test.question_id.astype(str).to_numpy(),
        "template_id": test.template_id.astype(str).to_numpy(),
        "true_label": y_true,
        "predicted_label": y_pred.astype(str),
    })

    selected = {
        "model": best["model"],
        "training_source": best["training_source"],
        "input_variant": best["input_variant"],
        "class_weight": best["class_weight"] or "none",
        "training_rows": int(best["train_rows"]),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "validation_macro_f1": float(best["validation_metrics"]["macro_f1"]),
        "validation_accuracy": float(best["validation_metrics"]["accuracy"]),
        "test_accuracy": float(metrics["accuracy"]),
        "test_macro_f1": float(metrics["macro_f1"]),
        "test_weighted_f1": float(metrics["weighted_f1"]),
        "test_balanced_accuracy": float(metrics["balanced_accuracy"]),
        "test_majority_accuracy": float(metrics["majority_baseline"]["accuracy"]),
    }
    for row in candidate_rows:
        row["fold"] = fold_name
    return {"selected": selected, "metrics": metrics}, candidate_rows, predictions


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Adaptive Tutor AI on unseen synthetic answer-template groups"
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--acknowledge-synthetic-data",
        action="store_true",
        help="Confirm that this is a diagnostic on synthetic, pending-review data",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    if not args.acknowledge_synthetic_data:
        parser.error("Synthetic data only. Re-run with --acknowledge-synthetic-data.")

    proc = root / "data" / "processed"
    splits = root / "data" / "splits"
    required = [
        proc / "responses_master.csv",
        proc / "questions.csv",
        proc / "concepts.csv",
        proc / "answer_assessment.csv",
        proc / "misconception_training.csv",
        splits / "correctness_train_balanced.csv",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))

    master = base.read_csv(proc / "responses_master.csv")
    questions = base.read_csv(proc / "questions.csv")
    concepts = base.read_csv(proc / "concepts.csv")
    correctness_raw = base.read_csv(proc / "answer_assessment.csv")
    misconception_raw = base.read_csv(proc / "misconception_training.csv")
    balanced = base.read_csv(splits / "correctness_train_balanced.csv")

    templates = assert_template_design(master)

    # Correctness input strings are canonical stored fields; template_id is
    # attached by response_id solely for group assignment, never as a feature.
    base.assert_columns(
        correctness_raw,
        {"response_id", "question_id", "correctness_label", "split", *base.INPUT_COLUMNS.values()},
        "answer_assessment",
    )
    base.assert_unique_ids(correctness_raw, "answer_assessment")
    template_map = master.set_index("response_id").template_id.astype(str)
    correctness = correctness_raw.copy()
    correctness["template_id"] = correctness.response_id.map(template_map)
    if correctness.template_id.isna().any() or len(correctness) != len(master):
        raise ValueError("answer_assessment does not map one-to-one to the master rows")
    correctness["template_id"] = correctness.template_id.astype(str)

    # Ensure the correctness labels and stored input strings are from the same
    # source records as the master table.
    master_index = master.set_index("response_id")
    corr_index = correctness.set_index("response_id")
    for column in ["question_id", "concept_id", "correctness_label", "split"]:
        if not (corr_index.loc[master_index.index, column].astype(str).to_numpy() ==
                master_index[column].astype(str).to_numpy()).all():
            raise ValueError(f"answer_assessment.{column} differs from responses_master.csv")

    for col in base.INPUT_COLUMNS.values():
        base.assert_nonempty_text(correctness, col, "answer_assessment")

    if "template_id" not in balanced.columns:
        raise ValueError("correctness_train_balanced.csv is missing template_id")
    base.assert_unique_ids(balanced, "correctness_train_balanced")
    if set(balanced.response_id) - set(master.response_id):
        raise ValueError("Balanced subset has response IDs absent from master")

    misconception = add_misconception_inputs(misconception_raw, questions, concepts, master)
    if len(misconception) != 3600:
        raise ValueError(f"Expected 3600 diagnosed rows, found {len(misconception)}")

    # Five deterministic folds: paired template IDs are test, the next pair is
    # validation, and the remaining six IDs are training. Every template is
    # test-only once and validation-only once across the complete experiment.
    template_pairs = [templates[i:i + 2] for i in range(0, len(templates), 2)]
    if len(template_pairs) != FOLD_COUNT or any(len(pair) != 2 for pair in template_pairs):
        raise ValueError("Could not create five complete pairs of template IDs")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = root / "artifacts" / f"unseen_template_v0_3_0_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    all_candidates: list[dict[str, Any]] = []
    fold_records: list[dict[str, Any]] = []
    correctness_oof: list[pd.DataFrame] = []
    misconception_oof: list[pd.DataFrame] = []
    test_templates_seen: list[str] = []
    validation_templates_seen: list[str] = []

    for fold_index in range(FOLD_COUNT):
        test_templates = template_pairs[fold_index]
        validation_templates = template_pairs[(fold_index + 1) % FOLD_COUNT]
        excluded = set(test_templates) | set(validation_templates)
        train_templates = [t for t in templates if t not in excluded]
        fold_name = f"fold_{fold_index + 1}"

        if len(train_templates) != 6:
            raise RuntimeError(f"{fold_name} should have exactly six training templates")
        if set(train_templates) & set(validation_templates) or set(train_templates) & set(test_templates) or set(validation_templates) & set(test_templates):
            raise RuntimeError(f"Template group overlap in {fold_name}")

        # Crucial: preserve the canonical question-based split as well as
        # holding out template IDs. Training uses original train rows only;
        # validation uses original validation rows only; test uses original
        # unseen-question test rows only. No original test row is re-used in
        # training in any fold.
        train_c = correctness[
            correctness.template_id.isin(train_templates) & correctness.split.eq("train")
        ].copy()
        val_c = correctness[
            correctness.template_id.isin(validation_templates) & correctness.split.eq("validation")
        ].copy()
        test_c = correctness[
            correctness.template_id.isin(test_templates) & correctness.split.eq("test_unseen_questions")
        ].copy()
        train_balanced = balanced[
            balanced.template_id.astype(str).isin(train_templates) & balanced.split.eq("train")
        ].copy()

        for name, frame in [("train", train_c), ("validation", val_c), ("test", test_c)]:
            if frame.empty:
                raise ValueError(f"Empty correctness {name} partition in {fold_name}")
            if set(frame.correctness_label.astype(str)) != set(base.CORRECTNESS_LABELS):
                raise ValueError(f"Correctness {name} partition lacks one or more labels in {fold_name}")
        if train_balanced.empty or set(train_balanced.correctness_label.astype(str)) != set(base.CORRECTNESS_LABELS):
            raise ValueError(f"Balanced correctness training subset lacks labels in {fold_name}")
        if set(train_balanced.split.astype(str)) != {"train"}:
            raise ValueError(f"Balanced correctness subset contains non-training rows in {fold_name}")
        if not set(train_balanced.response_id) <= set(train_c.response_id):
            raise ValueError(f"Balanced correctness subset is not contained in fold training rows in {fold_name}")
        balanced_dist = train_balanced.correctness_label.value_counts().to_dict()
        if set(balanced_dist) != set(base.CORRECTNESS_LABELS):
            raise ValueError(f"Balanced correctness subset lacks one or more classes in {fold_name}: {balanced_dist}")

        train_m = misconception[
            misconception.template_id.isin(train_templates) & misconception.split.eq("train")
        ].copy()
        val_m = misconception[
            misconception.template_id.isin(validation_templates) & misconception.split.eq("validation")
        ].copy()
        test_m = misconception[
            misconception.template_id.isin(test_templates) & misconception.split.eq("test_unseen_questions")
        ].copy()
        for name, frame in [("train", train_m), ("validation", val_m), ("test", test_m)]:
            if frame.empty:
                raise ValueError(f"Empty misconception {name} partition in {fold_name}")
            if set(frame.primary_misconception_id.astype(str)) != set(base.MISCONCEPTION_LABELS):
                raise ValueError(f"Misconception {name} partition lacks one or more labels in {fold_name}")
        for label in base.MISCONCEPTION_LABELS:
            label_counts = (
                int((train_m.primary_misconception_id == label).sum()),
                int((val_m.primary_misconception_id == label).sum()),
                int((test_m.primary_misconception_id == label).sum()),
            )
            if min(label_counts) <= 0:
                raise ValueError(f"Missing {label} in a fold partition {fold_name}: {label_counts}")

        # The response IDs must be disjoint between the three canonical roles.
        for train_df, val_df, test_df, task_label in [
            (train_c, val_c, test_c, "correctness"),
            (train_m, val_m, test_m, "misconception"),
        ]:
            id_sets = (set(train_df.response_id), set(val_df.response_id), set(test_df.response_id))
            if id_sets[0] & id_sets[1] or id_sets[0] & id_sets[2] or id_sets[1] & id_sets[2]:
                raise ValueError(f"Response ID overlap in {task_label} {fold_name}")
            if set(train_df.split.astype(str)) != {"train"}:
                raise ValueError(f"Non-training data entered {task_label} train in {fold_name}")
            expected_val_split = {"validation"}
            expected_test_split = {"test_unseen_questions"}
            if set(val_df.split.astype(str)) != expected_val_split:
                raise ValueError(f"Wrong data split entered {task_label} validation in {fold_name}")
            if set(test_df.split.astype(str)) != expected_test_split:
                raise ValueError(f"Wrong data split entered {task_label} test in {fold_name}")

        # All candidate selection is performed on the two validation templates.
        correctness_sources = [
            ("train_full_unweighted", train_c, None),
            ("train_full_class_weight_balanced", train_c, "balanced"),
            ("correctness_train_balanced_subset", train_balanced, None),
        ]
        corr_result, corr_candidates, corr_predictions = evaluate_fold_task(
            fold_name=fold_name,
            task_name="correctness",
            train_sources=correctness_sources,
            validation=val_c,
            test=test_c,
            target_column="correctness_label",
            labels=base.CORRECTNESS_LABELS,
        )
        mis_sources = [("misconception_training_train_templates_only", train_m, None)]
        mis_result, mis_candidates, mis_predictions = evaluate_fold_task(
            fold_name=fold_name,
            task_name="misconception",
            train_sources=mis_sources,
            validation=val_m,
            test=test_m,
            target_column="primary_misconception_id",
            labels=base.MISCONCEPTION_LABELS,
        )

        all_candidates.extend(corr_candidates + mis_candidates)
        correctness_oof.append(corr_predictions)
        misconception_oof.append(mis_predictions)
        test_templates_seen.extend(test_templates)
        validation_templates_seen.extend(validation_templates)

        fold_records.append({
            "fold": fold_name,
            "training_template_ids": train_templates,
            "validation_template_ids": validation_templates,
            "test_template_ids": test_templates,
            "correctness": corr_result,
            "misconception": mis_result,
        })
        print(
            f"{fold_name}: completed | "
            f"correctness test macro-F1={corr_result['selected']['test_macro_f1']:.4f} | "
            f"misconception test macro-F1={mis_result['selected']['test_macro_f1']:.4f}"
        )

    if sorted(test_templates_seen) != templates or len(set(test_templates_seen)) != 10:
        raise RuntimeError("Every template must be used as test exactly once")
    if sorted(validation_templates_seen) != templates or len(set(validation_templates_seen)) != 10:
        raise RuntimeError("Every template must be used as validation exactly once")

    corr_oof = pd.concat(correctness_oof, ignore_index=True)
    mis_oof = pd.concat(misconception_oof, ignore_index=True)
    expected_correctness_test = correctness.loc[
        correctness.split.eq("test_unseen_questions"), "response_id"
    ].astype(str)
    if len(corr_oof) != len(expected_correctness_test) or set(corr_oof.response_id) != set(expected_correctness_test):
        raise RuntimeError("Correctness OOF predictions do not cover each original test response exactly once")
    expected_misconception_test = set(
        misconception.loc[misconception.split.eq("test_unseen_questions"), "response_id"].astype(str)
    )
    if len(mis_oof) != len(expected_misconception_test) or set(mis_oof.response_id) != expected_misconception_test:
        raise RuntimeError("Misconception OOF predictions do not cover each original test response exactly once")

    pooled_metrics: dict[str, Any] = {}
    for task_name, predictions, labels in [
        ("correctness", corr_oof, base.CORRECTNESS_LABELS),
        ("misconception", mis_oof, base.MISCONCEPTION_LABELS),
    ]:
        y_true = predictions.true_label.astype(str).tolist()
        y_pred = predictions.predicted_label.astype(str).to_numpy()
        metrics = base.metric_pack(y_true, y_pred, labels)
        metrics["test_rows"] = len(predictions)
        metrics["fold_macro_f1_mean"] = float(np.mean([
            next(f[task_name]["selected"]["test_macro_f1"] for f in fold_records if f["fold"] == fold)
            for fold in [f"fold_{i}" for i in range(1, FOLD_COUNT + 1)]
        ]))
        pooled_metrics[task_name] = metrics
        cm = pd.DataFrame(metrics["confusion_matrix"], index=labels, columns=labels)
        cm.index.name = "actual\\predicted"
        cm.to_csv(output_dir / f"{task_name}_unseen_template_oof_confusion_matrix.csv", encoding="utf-8-sig")
        predictions.to_csv(output_dir / f"{task_name}_unseen_template_oof_predictions.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame(all_candidates).to_csv(
        output_dir / "validation_candidate_comparison_by_fold.csv",
        index=False,
        encoding="utf-8-sig",
    )

    fold_summary_rows = []
    for fold in fold_records:
        for task_name in ("correctness", "misconception"):
            s = fold[task_name]["selected"]
            fold_summary_rows.append({"fold": fold["fold"], "task": task_name, **s})
    pd.DataFrame(fold_summary_rows).to_csv(
        output_dir / "fold_summary.csv", index=False, encoding="utf-8-sig"
    )

    report = {
        "project": "Adaptive Tutor AI",
        "dataset_version": VERSION,
        "experiment": "unseen_template_grouped_evaluation",
        "created_at_local": datetime.now().astimezone().isoformat(),
        "data_provenance": {
            "all_responses_synthetic": True,
            "human_review_status": "pending_human_review",
            "taxonomy_status": "pending_sme_review",
            "human_validation_claimed": False,
            "real_student_generalization_claimed": False,
        },
        "design": {
            "template_group_column": "template_id",
            "unique_template_ids": templates,
            "fold_count": FOLD_COUNT,
            "templates_per_fold": {"train": 6, "validation": 2, "test": 2},
            "rotation": "Each template ID is used as test exactly once and validation exactly once.",
            "candidate_models_per_fold": 24,
            "total_candidate_fits": len(all_candidates),
            "selected_test_evaluations": FOLD_COUNT * 2,
            "selection_metric": "validation macro-F1; tie-breakers=validation balanced accuracy then accuracy",
            "test_policy": "For each fold, only the validation-selected candidate for each task is evaluated on that fold's two held-out templates.",
            "canonical_split_policy": "Within each fold, training rows come only from original train.csv rows, validation rows only from original validation.csv rows, and test rows only from original test_unseen_questions.csv rows. Original test rows are never used for fitting or selection.",
            "generalization_scope": "Each fold holds out two template IDs from training and evaluates only the original unseen-question test rows belonging to those templates. This combines the existing question-disjoint split with template-style holdout.",
            "model_artifacts_saved": False,
        },
        "pooled_out_of_fold_metrics": pooled_metrics,
        "folds": fold_records,
        "limitations": [
            "All responses are synthetic and procedurally composed.",
            "All ten templates are controlled generation templates, not a sample of natural student writing styles.",
            "This is an unseen-template diagnostic and does not establish real-student generalization.",
            "Taxonomy and response labels remain pending human/SME review.",
            "The diagnostic uses only the original train/validation/test role assigned to each response; no original test response is used for training or model selection.",
            "Template holdout tests transfer across ten synthetic template IDs only; these templates are not a representative sample of natural student writing styles.",
            "Do not compare this metric as if it were identical to the original unseen-question test; it measures a different evaluation condition.",
        ],
    }
    write_json(output_dir / "unseen_template_evaluation.json", report)

    md = [
        "# Unseen Template Generalization — Adaptive Tutor AI v0.3.0",
        "",
        "**Status:** Diagnostic evaluation on synthetic, pending-review data only.",
        "",
        "## Design",
        "- Five rotating grouped folds.",
        "- Each fold: 6 training templates, 2 validation templates, 2 test templates.",
        "- Each template is test-only once and validation-only once across the experiment.",
        "- Candidate selection uses validation macro-F1; test groups are not used for selection.",
        "- Each fold preserves canonical split roles: original train rows only for fitting, validation rows only for selection, original unseen-question test rows only for final fold evaluation.",
        "- The two test template IDs are excluded from training and validation for that fold; original test rows are never used for fitting.",
        "",
        "## Pooled out-of-fold test results",
        "",
        "| Task | OOF rows | Accuracy | Macro-F1 | Weighted-F1 | Balanced accuracy | Mean fold Macro-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task_name, metrics in pooled_metrics.items():
        md.append(
            f"| {task_name} | {metrics['test_rows']} | {metrics['accuracy']:.4f} | "
            f"{metrics['macro_f1']:.4f} | {metrics['weighted_f1']:.4f} | "
            f"{metrics['balanced_accuracy']:.4f} | {metrics['fold_macro_f1_mean']:.4f} |"
        )
    md.extend([
        "",
        "## Limitations",
        *[f"- {item}" for item in report["limitations"]],
        "",
        "No model was saved or promoted by this diagnostic. Original baseline models and source data were not modified.",
    ])
    (output_dir / "UNSEEN_TEMPLATE_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(json.dumps({
        "status": "PASS",
        "output_dir": str(output_dir),
        "folds_completed": len(fold_records),
        "candidate_fits": len(all_candidates),
        "correctness_oof_rows": len(corr_oof),
        "misconception_oof_rows": len(mis_oof),
        "correctness": {
            "accuracy": pooled_metrics["correctness"]["accuracy"],
            "macro_f1": pooled_metrics["correctness"]["macro_f1"],
            "mean_fold_macro_f1": pooled_metrics["correctness"]["fold_macro_f1_mean"],
        },
        "misconception": {
            "accuracy": pooled_metrics["misconception"]["accuracy"],
            "macro_f1": pooled_metrics["misconception"]["macro_f1"],
            "mean_fold_macro_f1": pooled_metrics["misconception"]["fold_macro_f1_mean"],
        },
        "data_changed": False,
        "baseline_models_changed": False,
        "human_review": "PENDING",
        "synthetic_data_notice": "Diagnostic only; no real-student generalization claim.",
    }, ensure_ascii=False, indent=2, default=base.json_default))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
