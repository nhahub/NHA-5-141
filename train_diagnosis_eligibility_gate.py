from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

DATASET_VERSION = "0.3.0"
BUILD_VERSION = "0.3.1"
RANDOM_STATE = 240517
ALLOWED_STATUSES = {"diagnosed_single", "unclassified_error"}
EXPECTED_SPLITS = {"train", "validation", "test_unseen_questions"}
LABEL_ORDER = ["diagnosed_single", "unclassified_error"]


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def make_features() -> FeatureUnion:
    """Word + character TF-IDF; fit only within each candidate's training split."""
    return FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def build_text(frame: pd.DataFrame, variant: str) -> pd.Series:
    answers = frame["student_answer"].astype(str)
    questions = frame["question_text"].astype(str)
    concepts = frame["concept_name"].astype(str)

    if variant == "answer_only":
        return answers
    if variant == "question_answer":
        return "Question: " + questions + "\nStudent answer: " + answers
    if variant == "question_concept_answer":
        return (
            "Question: "
            + questions
            + "\nConcept: "
            + concepts
            + "\nStudent answer: "
            + answers
        )
    raise ValueError(f"Unknown input variant: {variant}")


def build_pipeline(model_name: str, class_weight: str | None) -> Pipeline:
    if model_name == "logistic_regression":
        classifier = LogisticRegression(
            max_iter=3000,
            random_state=RANDOM_STATE,
            class_weight=class_weight,
            C=1.0,
        )
    elif model_name == "linear_svc":
        classifier = LinearSVC(
            random_state=RANDOM_STATE,
            class_weight=class_weight,
            C=1.0,
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return Pipeline(
        [
            ("features", make_features()),
            ("classifier", classifier),
        ]
    )


def calculate_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=LABEL_ORDER,
            output_dict=True,
            zero_division=0,
        ),
    }


def validate_input(root: Path) -> tuple[pd.DataFrame, dict]:
    diagnosis_path = root / "data" / "processed" / "misconception_diagnosis.csv"
    questions_path = root / "data" / "processed" / "questions.csv"
    concepts_path = root / "data" / "processed" / "concepts.csv"
    master_path = root / "data" / "processed" / "responses_master.csv"

    for path in (diagnosis_path, questions_path, concepts_path, master_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Required input missing or empty: {path}")

    diagnosis = pd.read_csv(diagnosis_path, keep_default_na=False, encoding="utf-8-sig")
    questions = pd.read_csv(questions_path, keep_default_na=False, encoding="utf-8-sig")
    concepts = pd.read_csv(concepts_path, keep_default_na=False, encoding="utf-8-sig")
    master = pd.read_csv(master_path, keep_default_na=False, encoding="utf-8-sig")

    required_diag = {
        "response_id", "question_id", "concept_id", "student_answer",
        "correctness_label", "diagnosis_status", "primary_misconception_id",
        "split", "review_status",
    }
    required_questions = {"question_id", "concept_id", "question_text"}
    required_concepts = {"concept_id", "concept_name"}
    required_master = {"response_id", "response_origin", "review_status"}

    for name, frame, required in (
        ("misconception_diagnosis.csv", diagnosis, required_diag),
        ("questions.csv", questions, required_questions),
        ("concepts.csv", concepts, required_concepts),
        ("responses_master.csv", master, required_master),
    ):
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{name} missing required columns: {missing}")

    if diagnosis["response_id"].duplicated().any():
        raise ValueError("Duplicate response_id values in misconception_diagnosis.csv")
    if diagnosis["response_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Empty response_id found")
    if diagnosis["student_answer"].astype(str).str.strip().eq("").any():
        raise ValueError("Empty student_answer found")

    statuses = set(diagnosis["diagnosis_status"].unique())
    if statuses != ALLOWED_STATUSES:
        raise ValueError(
            f"Expected exactly {sorted(ALLOWED_STATUSES)}; found {sorted(statuses)}"
        )

    if set(diagnosis["split"].unique()) != EXPECTED_SPLITS:
        raise ValueError(
            f"Expected splits {sorted(EXPECTED_SPLITS)}; found {sorted(set(diagnosis['split'].unique()))}"
        )

    if set(diagnosis["correctness_label"].unique()) - {"incorrect", "partially_correct"}:
        raise ValueError("Eligibility-gate source must contain only incorrect/partially_correct rows")

    diagnosed_mask = diagnosis["diagnosis_status"].eq("diagnosed_single")
    unclassified_mask = diagnosis["diagnosis_status"].eq("unclassified_error")
    if diagnosis.loc[diagnosed_mask, "primary_misconception_id"].eq("").any():
        raise ValueError("diagnosed_single row has an empty primary_misconception_id")
    if diagnosis.loc[unclassified_mask, "primary_misconception_id"].ne("").any():
        raise ValueError("unclassified_error row has a non-empty primary_misconception_id")

    if master["response_id"].duplicated().any():
        raise ValueError("Duplicate response_id values in responses_master.csv")
    master_by_id = master.set_index("response_id")
    missing_master_ids = sorted(set(diagnosis["response_id"]) - set(master["response_id"]))
    if missing_master_ids:
        raise ValueError(f"Diagnosis rows missing from responses_master.csv: {len(missing_master_ids)}")
    source_meta = master_by_id.loc[diagnosis["response_id"], ["response_origin", "review_status"]].reset_index(drop=True)
    if set(source_meta["response_origin"].unique()) != {"synthetic_procedural"}:
        raise ValueError("Gate source contains non-synthetic or unexpected response_origin values")
    if set(source_meta["review_status"].unique()) != {"pending_human_review"}:
        raise ValueError("Gate source is not entirely pending_human_review")

    if questions["question_id"].duplicated().any():
        raise ValueError("Duplicate question_id values in questions.csv")
    if concepts["concept_id"].duplicated().any():
        raise ValueError("Duplicate concept_id values in concepts.csv")

    qmap = questions[["question_id", "concept_id", "question_text"]]
    cmap = concepts[["concept_id", "concept_name"]]
    merged = diagnosis.merge(qmap, on="question_id", how="left", suffixes=("", "_question"), validate="many_to_one")
    merged = merged.merge(cmap, on="concept_id", how="left", validate="many_to_one")

    if merged["question_text"].isna().any() or merged["concept_name"].isna().any():
        raise ValueError("Missing question or concept metadata after joins")
    if not (merged["concept_id"] == merged["concept_id_question"]).all():
        raise ValueError("Response concept_id does not match its question's concept_id")

    # Keep only canonical fields required for modeling and audit.
    merged = merged.drop(columns=["concept_id_question"])

    id_sets = {
        split: set(merged.loc[merged["split"].eq(split), "response_id"])
        for split in EXPECTED_SPLITS
    }
    split_names = sorted(id_sets)
    for i, left in enumerate(split_names):
        for right in split_names[i + 1 :]:
            overlap = id_sets[left] & id_sets[right]
            if overlap:
                raise ValueError(f"Response IDs overlap between {left} and {right}: {len(overlap)}")

    summary = {
        "rows": int(len(merged)),
        "status_distribution": {str(k): int(v) for k, v in merged["diagnosis_status"].value_counts().items()},
        "correctness_distribution": {str(k): int(v) for k, v in merged["correctness_label"].value_counts().items()},
        "split_distribution": {str(k): int(v) for k, v in merged["split"].value_counts().items()},
        "concept_distribution_by_status": {
            str(concept): {str(status): int(count) for status, count in counts.items()}
            for concept, counts in merged.groupby("concept_id")["diagnosis_status"].value_counts().unstack(fill_value=0).to_dict(orient="index").items()
        },
        "response_origin_distribution": {str(k): int(v) for k, v in source_meta["response_origin"].value_counts().items()},
        "review_status_distribution": {str(k): int(v) for k, v in source_meta["review_status"].value_counts().items()},
        "all_synthetic_pending_review": True,
        "duplicate_response_ids": 0,
    }
    return merged, summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train an AI-assisted binary diagnosis eligibility gate for Adaptive Tutor AI v0.3.0."
    )
    parser.add_argument("--root", type=Path, default=Path("."), help="Project root")
    parser.add_argument(
        "--acknowledge-synthetic-data",
        action="store_true",
        help="Acknowledge that all current labels/responses are synthetic and pending human review.",
    )
    args = parser.parse_args()

    if not args.acknowledge_synthetic_data:
        parser.error("Pass --acknowledge-synthetic-data to confirm prototype-only use.")

    root = args.root.resolve()
    data, input_summary = validate_input(root)

    train = data.loc[data["split"].eq("train")].copy()
    validation = data.loc[data["split"].eq("validation")].copy()
    test = data.loc[data["split"].eq("test_unseen_questions")].copy()

    for name, frame in (("train", train), ("validation", validation), ("test", test)):
        if set(frame["diagnosis_status"].unique()) != ALLOWED_STATUSES:
            raise ValueError(f"Split {name} does not contain both eligibility classes")

    candidates = []
    pipelines: dict[str, Pipeline] = {}
    variants = ["answer_only", "question_answer", "question_concept_answer"]
    model_names = ["logistic_regression", "linear_svc"]
    class_weights: list[str | None] = [None, "balanced"]

    # Selection stage: fit on train only; compare on validation only.
    for variant in variants:
        x_train = build_text(train, variant)
        x_val = build_text(validation, variant)
        y_train = train["diagnosis_status"].astype(str)
        y_val = validation["diagnosis_status"].astype(str)

        for model_name in model_names:
            for class_weight in class_weights:
                pipeline = build_pipeline(model_name, class_weight)
                pipeline.fit(x_train, y_train)
                val_pred = pipeline.predict(x_val)
                metrics = calculate_metrics(y_val, val_pred)
                candidate_id = f"{model_name}__{variant}__{class_weight or 'none'}"
                pipelines[candidate_id] = pipeline
                candidates.append(
                    {
                        "candidate_id": candidate_id,
                        "model": model_name,
                        "input_variant": variant,
                        "class_weight": class_weight or "none",
                        "training_rows": int(len(train)),
                        "validation_rows": int(len(validation)),
                        "validation_accuracy": metrics["accuracy"],
                        "validation_macro_f1": metrics["macro_f1"],
                        "validation_weighted_f1": metrics["weighted_f1"],
                        "validation_balanced_accuracy": metrics["balanced_accuracy"],
                    }
                )

    candidate_frame = pd.DataFrame(candidates).sort_values(
        ["validation_macro_f1", "validation_balanced_accuracy", "validation_accuracy", "candidate_id"],
        ascending=[False, False, False, True],
        kind="mergesort",
    )
    selected_row = candidate_frame.iloc[0]
    selected_id = str(selected_row["candidate_id"])

    # Final candidate refit on train only (not train+validation) and one test evaluation.
    selected_pipeline = pipelines[selected_id]
    y_test = test["diagnosis_status"].astype(str)
    test_variant = str(selected_row["input_variant"])
    x_test = build_text(test, test_variant)
    test_pred = selected_pipeline.predict(x_test)
    test_metrics = calculate_metrics(y_test, test_pred)
    cm = confusion_matrix(y_test, test_pred, labels=LABEL_ORDER)

    timestamp = utc_stamp()
    output_dir = root / "artifacts" / f"diagnosis_gate_v{DATASET_VERSION.replace('.', '_')}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    candidate_frame.to_csv(output_dir / "validation_candidate_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cm, index=LABEL_ORDER, columns=LABEL_ORDER).rename_axis("actual\\predicted").to_csv(
        output_dir / "test_confusion_matrix.csv", encoding="utf-8-sig"
    )

    prediction_frame = pd.DataFrame(
        {
            "response_id": test["response_id"].astype(str).to_numpy(),
            "question_id": test["question_id"].astype(str).to_numpy(),
            "concept_id": test["concept_id"].astype(str).to_numpy(),
            "correctness_label": test["correctness_label"].astype(str).to_numpy(),
            "true_eligibility_status": y_test.to_numpy(),
            "predicted_eligibility_status": np.asarray(test_pred, dtype=str),
            "split": test["split"].astype(str).to_numpy(),
        }
    )
    prediction_frame.to_csv(output_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

    bundle = {
        "pipeline": selected_pipeline,
        "task": "diagnosis_eligibility_gate",
        "dataset_version": DATASET_VERSION,
        "build_version": BUILD_VERSION,
        "model_name": str(selected_row["model"]),
        "input_variant": test_variant,
        "input_column": test_variant,
        "classes": LABEL_ORDER,
        "training_rows": int(len(train)),
        "training_split_only": True,
        "validation_selection_metric": "macro_f1",
        "validation_macro_f1": float(selected_row["validation_macro_f1"]),
        "data_status": "synthetic_procedural",
        "human_review": "PENDING",
        "taxonomy_status": "pending_sme_review",
        "limitations": [
            "This gate distinguishes diagnosed_single from unclassified_error only.",
            "It is intended to run only after correctness routing has determined the answer is incorrect or partially_correct.",
            "It does not handle correct, insufficient_evidence, or off_topic responses.",
            "All current responses are synthetic and pending human/SME review.",
            "The test result is not evidence of real-student generalization.",
        ],
    }
    joblib.dump(bundle, output_dir / "diagnosis_eligibility_gate.joblib")

    report = {
        "status": "PASS",
        "task": "diagnosis_eligibility_gate",
        "dataset_version": DATASET_VERSION,
        "build_version": BUILD_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "input_summary": input_summary,
        "split_rows": {"train": int(len(train)), "validation": int(len(validation)), "test": int(len(test))},
        "candidate_fits": int(len(candidates)),
        "selection": {
            "candidate_id": selected_id,
            "model": str(selected_row["model"]),
            "input_variant": test_variant,
            "class_weight": str(selected_row["class_weight"]),
            "validation_macro_f1": float(selected_row["validation_macro_f1"]),
            "validation_balanced_accuracy": float(selected_row["validation_balanced_accuracy"]),
            "selection_used_test": False,
        },
        "test_metrics": test_metrics,
        "test_confusion_matrix_labels": LABEL_ORDER,
        "test_confusion_matrix": cm.tolist(),
        "test_evaluations": 1,
        "test_rows": int(len(test)),
        "data_changed": False,
        "baseline_models_changed": False,
        "human_review": "PENDING",
        "synthetic_data_notice": "Prototype-only result on synthetic, pending-review responses; not evidence of real-student generalization.",
        "scope_warning": "This is an eligibility gate for diagnosed_single vs unclassified_error among incorrect/partially_correct responses only.",
    }
    (output_dir / "diagnosis_gate_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    model_card = f"""# Diagnosis Eligibility Gate — Adaptive Tutor AI v{DATASET_VERSION}

- Selected model: `{selected_row['model']}`
- Input variant: `{test_variant}`
- Class weight: `{selected_row['class_weight']}`
- Training rows: {len(train)}
- Validation rows: {len(validation)}
- Test rows: {len(test)}
- Validation Macro-F1: {selected_row['validation_macro_f1']:.4f}
- Test Macro-F1: {test_metrics['macro_f1']:.4f}
- Test Accuracy: {test_metrics['accuracy']:.4f}

## Intended use

This binary gate distinguishes `diagnosed_single` from `unclassified_error` only, after the correctness model has routed an answer to the incorrect/partially-correct branch. It must not be used to decide whether `correct`, `insufficient_evidence`, or `off_topic` responses are diagnosis-eligible.

## Method

Six candidates were evaluated using three input variants, two classifiers, and two class-weight settings. Candidates were fitted on `train` only and selected by validation Macro-F1. The selected pipeline was evaluated once on the original unseen-question test split. No test rows were used in candidate selection.

## Limitations

All responses and labels are synthetic and pending human review. Taxonomy review remains pending SME approval. These metrics do not establish generalization to real students.
"""
    (output_dir / "MODEL_CARD.md").write_text(model_card, encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
