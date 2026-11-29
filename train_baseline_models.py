#!/usr/bin/env python3
"""Train leakage-conscious TF-IDF baselines for Adaptive Tutor AI v0.3.0.

This script trains two prototype tasks:
1) five-class correctness classification;
2) twelve-class primary misconception diagnosis.

Model/input selection uses validation macro-F1 only. The unseen-question test
split is evaluated once per selected task and is never used for selection.
All training data are synthetic and currently pending human review.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

VERSION = "0.3.0"
RANDOM_STATE = 240517
CORRECTNESS_LABELS = [
    "correct",
    "partially_correct",
    "incorrect",
    "insufficient_evidence",
    "off_topic",
]
MISCONCEPTION_TO_CONCEPT = {
    "GD_M01_HIGH_LR_ALWAYS_BETTER": "GD_01",
    "GD_M02_GRADIENT_DIRECTION_CONFUSION": "GD_01",
    "GD_M03_LR_EPOCHS_CONFUSION": "GD_01",
    "OG_M01_TRAIN_SCORE_GUARANTEES_GENERALIZATION": "OG_01",
    "OG_M02_COMPLEXITY_ALWAYS_BETTER": "OG_01",
    "OG_M03_OVERFIT_UNDERFIT_REVERSED": "OG_01",
    "RC_M01_TARGET_TYPE_REVERSAL": "RC_01",
    "RC_M02_LOGISTIC_NAME_CONFUSION": "RC_01",
    "RC_M03_FIXED_THRESHOLD_ALWAYS_OPTIMAL": "RC_01",
    "TV_M01_VALIDATION_FITS_WEIGHTS": "TV_01",
    "TV_M02_TEST_SET_TUNING": "TV_01",
    "TV_M03_SPLITS_INTERCHANGEABLE": "TV_01",
}
MISCONCEPTION_LABELS = sorted(MISCONCEPTION_TO_CONCEPT)
SPLITS = ("train", "validation", "test_unseen_questions")
INPUT_COLUMNS = {
    "answer_only": "input_answer_only",
    "question_answer": "input_question_answer",
    "question_concept_answer": "input_question_concept_answer",
}


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    return pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")


def assert_columns(df: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def assert_unique_ids(df: pd.DataFrame, name: str) -> None:
    if "response_id" not in df.columns:
        raise ValueError(f"{name} has no response_id column")
    dupes = int(df.response_id.duplicated().sum())
    if dupes:
        raise ValueError(f"{name} contains {dupes} duplicate response_id values")


def assert_nonempty_text(df: pd.DataFrame, column: str, name: str) -> None:
    if column not in df.columns:
        raise ValueError(f"{name} is missing text column {column}")
    empty = int(df[column].astype(str).str.strip().eq("").sum())
    if empty:
        raise ValueError(f"{name}.{column} contains {empty} empty values")


def validate_provenance(dfs: dict[str, pd.DataFrame], master: pd.DataFrame) -> None:
    if set(master.response_origin) != {"synthetic_procedural"}:
        raise ValueError("Expected all master responses to be synthetic_procedural")
    if set(master.review_status) != {"pending_human_review"}:
        raise ValueError("Expected all master responses to be pending_human_review")

    master_meta = master.set_index("response_id")[["response_origin", "review_status", "split"]]
    for name, df in dfs.items():
        if "review_status" in df and set(df.review_status) != {"pending_human_review"}:
            raise ValueError(f"{name} contains an unexpected review_status")
        if "response_origin" in df and set(df.response_origin) != {"synthetic_procedural"}:
            raise ValueError(f"{name} contains a non-synthetic response")
        if not set(df.response_id) <= set(master_meta.index):
            raise ValueError(f"{name} contains response IDs absent from responses_master.csv")
        meta = master_meta.loc[df.response_id]
        if set(meta.review_status) != {"pending_human_review"}:
            raise ValueError(f"{name} references a record not pending human review")
        if set(meta.response_origin) != {"synthetic_procedural"}:
            raise ValueError(f"{name} references a non-synthetic record")
        if "split" in df and not (df.split.to_numpy() == meta.split.to_numpy()).all():
            raise ValueError(f"{name} split values do not match the master records")


def validate_correctness_data(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    balanced: pd.DataFrame,
) -> None:
    required = {"response_id", "correctness_label", "split", *INPUT_COLUMNS.values()}
    for name, df in [("train", train), ("validation", validation), ("test", test), ("balanced_train", balanced)]:
        assert_columns(df, required, name)
        assert_unique_ids(df, name)
        if set(df.correctness_label) != set(CORRECTNESS_LABELS):
            raise ValueError(f"{name} does not contain all five correctness classes")
        if name == "train" and set(df.split) != {"train"}:
            raise ValueError("train.csv contains a non-training split")
        if name == "validation" and set(df.split) != {"validation"}:
            raise ValueError("validation.csv contains a non-validation split")
        if name == "test" and set(df.split) != {"test_unseen_questions"}:
            raise ValueError("test_unseen_questions.csv has unexpected split values")
        if name == "balanced_train" and set(df.split) != {"train"}:
            raise ValueError("correctness_train_balanced.csv must contain training rows only")
        for col in INPUT_COLUMNS.values():
            assert_nonempty_text(df, col, name)

    ids_train, ids_val, ids_test = set(train.response_id), set(validation.response_id), set(test.response_id)
    if ids_train & ids_val or ids_train & ids_test or ids_val & ids_test:
        raise ValueError("Correctness train/validation/test response IDs overlap")
    if not set(balanced.response_id) <= ids_train:
        raise ValueError("Balanced correctness file contains IDs outside train.csv")
    if balanced.response_id.duplicated().any():
        raise ValueError("Balanced correctness file contains duplicate response IDs")

    expected_balanced = {label: 420 for label in CORRECTNESS_LABELS}
    if balanced.correctness_label.value_counts().to_dict() != expected_balanced:
        raise ValueError("Balanced correctness set is not exactly 420 rows per class")


def build_misconception_inputs(
    misconception: pd.DataFrame,
    questions: pd.DataFrame,
    concepts: pd.DataFrame,
) -> pd.DataFrame:
    required = {"response_id", "question_id", "concept_id", "student_answer", "primary_misconception_id", "split", "review_status"}
    assert_columns(misconception, required, "misconception_training")
    assert_unique_ids(misconception, "misconception_training")
    assert_columns(questions, {"question_id", "concept_id", "question_text"}, "questions")
    assert_columns(concepts, {"concept_id", "concept_name"}, "concepts")
    assert_nonempty_text(misconception, "student_answer", "misconception_training")

    if set(misconception.split) != set(SPLITS):
        raise ValueError(f"Misconception training file must contain exactly splits {SPLITS}")
    unknown = set(misconception.primary_misconception_id) - set(MISCONCEPTION_LABELS)
    if unknown:
        raise ValueError(f"Unknown misconception labels: {sorted(unknown)}")
    if set(misconception.primary_misconception_id) != set(MISCONCEPTION_LABELS):
        raise ValueError("Misconception data must contain all 12 taxonomy classes")
    if set(misconception.review_status) != {"pending_human_review"}:
        raise ValueError("Misconception training data is not uniformly pending human review")

    qmap = questions.set_index("question_id").to_dict("index")
    cmap = concepts.set_index("concept_id").concept_name.to_dict()
    q_texts: list[str] = []
    concept_names: list[str] = []
    for row in misconception.itertuples(index=False):
        q = qmap.get(row.question_id)
        if q is None:
            raise ValueError(f"Missing question_id in questions.csv: {row.question_id}")
        if q["concept_id"] != row.concept_id:
            raise ValueError(f"Question/concept mismatch for response {row.response_id}")
        if row.primary_misconception_id not in MISCONCEPTION_TO_CONCEPT:
            raise ValueError(f"Unknown misconception ID: {row.primary_misconception_id}")
        if MISCONCEPTION_TO_CONCEPT[row.primary_misconception_id] != row.concept_id:
            raise ValueError(f"Misconception/concept mismatch for response {row.response_id}")
        if row.concept_id not in cmap:
            raise ValueError(f"Missing concept_id in concepts.csv: {row.concept_id}")
        q_texts.append(str(q["question_text"]))
        concept_names.append(str(cmap[row.concept_id]))

    out = misconception.copy()
    out["input_answer_only"] = out.student_answer.astype(str)
    out["input_question_answer"] = [
        f"Question: {q}\nStudent answer: {a}"
        for q, a in zip(q_texts, out.student_answer.astype(str))
    ]
    out["input_question_concept_answer"] = [
        f"Question: {q}\nConcept: {c}\nStudent answer: {a}"
        for q, c, a in zip(q_texts, concept_names, out.student_answer.astype(str))
    ]
    for col in INPUT_COLUMNS.values():
        assert_nonempty_text(out, col, "misconception_training")
    return out


def make_pipeline(model_name: str, class_weight: str | None) -> Pipeline:
    # Word n-grams capture terminology; character n-grams make the baseline
    # more robust to small spelling and morphology variations.
    features = FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=100_000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    dtype=np.float32,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=100_000,
                    sublinear_tf=True,
                    dtype=np.float32,
                ),
            ),
        ],
        n_jobs=1,
    )
    if model_name == "logistic_regression":
        classifier = LogisticRegression(
            C=2.0,
            max_iter=3000,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
        )
    elif model_name == "linear_svc":
        classifier = LinearSVC(
            C=1.0,
            class_weight=class_weight,
            max_iter=5000,
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return Pipeline([("features", features), ("classifier", classifier)])


def metric_pack(y_true: list[str], y_pred: np.ndarray, labels: list[str]) -> dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def majority_baseline(y_train: list[str], y_eval: list[str], labels: list[str]) -> dict[str, Any]:
    majority_label = pd.Series(y_train).value_counts().sort_values(ascending=False).index[0]
    predictions = np.full(len(y_eval), majority_label, dtype=object)
    return {
        "predicted_class": str(majority_label),
        "accuracy": float(accuracy_score(y_eval, predictions)),
        "macro_f1": float(f1_score(y_eval, predictions, labels=labels, average="macro", zero_division=0)),
    }


def fit_candidates(
    *,
    task_name: str,
    train_sources: list[tuple[str, pd.DataFrame, str | None]],
    validation: pd.DataFrame,
    labels: list[str],
    target_column: str,
    model_names: tuple[str, ...] = ("logistic_regression", "linear_svc"),
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    best_key: tuple[float, float, float] | None = None

    for source_name, train_df, class_weight in train_sources:
        for input_name, input_col in INPUT_COLUMNS.items():
            x_train = train_df[input_col].astype(str).tolist()
            y_train = train_df[target_column].astype(str).tolist()
            x_val = validation[input_col].astype(str).tolist()
            y_val = validation[target_column].astype(str).tolist()
            for model_name in model_names:
                pipeline = make_pipeline(model_name, class_weight)
                started = time.perf_counter()
                pipeline.fit(x_train, y_train)
                fit_seconds = time.perf_counter() - started
                val_pred = pipeline.predict(x_val)
                metrics = metric_pack(y_val, val_pred, labels)
                row = {
                    "task": task_name,
                    "training_source": source_name,
                    "input_variant": input_name,
                    "model": model_name,
                    "class_weight": class_weight or "none",
                    "train_rows": len(train_df),
                    "validation_rows": len(validation),
                    "validation_accuracy": metrics["accuracy"],
                    "validation_macro_f1": metrics["macro_f1"],
                    "validation_weighted_f1": metrics["weighted_f1"],
                    "validation_balanced_accuracy": metrics["balanced_accuracy"],
                    "fit_seconds": round(fit_seconds, 3),
                }
                records.append(row)
                # Select on validation macro-F1; use balanced accuracy then
                # accuracy only as deterministic tie-breakers. Never inspect test.
                key = (
                    metrics["macro_f1"],
                    metrics["balanced_accuracy"],
                    metrics["accuracy"],
                )
                if best_key is None or key > best_key:
                    best_key = key
                    best = {
                        "pipeline": pipeline,
                        "training_source": source_name,
                        "input_variant": input_name,
                        "input_column": input_col,
                        "model": model_name,
                        "class_weight": class_weight,
                        "train_rows": len(train_df),
                        "labels": labels,
                        "validation_metrics": metrics,
                        "fit_seconds": fit_seconds,
                    }
                del pipeline

    if best is None:
        raise RuntimeError(f"No successful candidates for {task_name}")
    return best, records


def evaluate_selected(
    best: dict[str, Any],
    test: pd.DataFrame,
    target_column: str,
    task_name: str,
    output_dir: Path,
) -> dict[str, Any]:
    labels = best["labels"]
    input_col = best["input_column"]
    y_test = test[target_column].astype(str).tolist()
    y_pred = best["pipeline"].predict(test[input_col].astype(str).tolist())
    metrics = metric_pack(y_test, y_pred, labels)
    metrics["majority_baseline"] = majority_baseline(
        best["_baseline_train_labels"], y_test, labels
    )
    metrics["test_rows"] = len(test)

    cm = pd.DataFrame(metrics["confusion_matrix"], index=labels, columns=labels)
    cm.index.name = "actual\\predicted"
    cm.to_csv(output_dir / f"{task_name}_test_confusion_matrix.csv", encoding="utf-8-sig")

    pred_df = pd.DataFrame(
        {
            "response_id": test.response_id.astype(str),
            "question_id": test.question_id.astype(str),
            "true_label": y_test,
            "predicted_label": y_pred.astype(str),
        }
    )
    pred_df.to_csv(output_dir / f"{task_name}_test_predictions.csv", index=False, encoding="utf-8-sig")
    return metrics


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train baseline Adaptive Tutor AI models on synthetic v0.3.0 data")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root (default: current directory)")
    parser.add_argument(
        "--acknowledge-synthetic-data",
        action="store_true",
        help="Confirm that data are synthetic and pending human/SME review",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    if not args.acknowledge_synthetic_data:
        parser.error("This dataset is synthetic and pending review. Re-run with --acknowledge-synthetic-data for prototype experiments.")

    data_proc = root / "data" / "processed"
    split_dir = root / "data" / "splits"
    required_paths = [
        data_proc / "responses_master.csv",
        data_proc / "questions.csv",
        data_proc / "concepts.csv",
        data_proc / "answer_assessment.csv",
        data_proc / "misconception_training.csv",
        split_dir / "train.csv",
        split_dir / "validation.csv",
        split_dir / "test_unseen_questions.csv",
        split_dir / "correctness_train_balanced.csv",
    ]
    missing = [str(p) for p in required_paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing required project files:\n" + "\n".join(missing))

    master = read_csv(data_proc / "responses_master.csv")
    questions = read_csv(data_proc / "questions.csv")
    concepts = read_csv(data_proc / "concepts.csv")
    answer_assessment = read_csv(data_proc / "answer_assessment.csv")
    misconception_raw = read_csv(data_proc / "misconception_training.csv")
    train = read_csv(split_dir / "train.csv")
    validation = read_csv(split_dir / "validation.csv")
    test = read_csv(split_dir / "test_unseen_questions.csv")
    balanced = read_csv(split_dir / "correctness_train_balanced.csv")

    assert_columns(
        master,
        {"response_id", "question_id", "concept_id", "student_answer", "correctness_label", "primary_misconception_id", "response_origin", "review_status", "split"},
        "responses_master",
    )
    assert_columns(answer_assessment, {"response_id", "question_id", "correctness_label", "split", *INPUT_COLUMNS.values()}, "answer_assessment")
    assert_unique_ids(master, "responses_master")
    assert_unique_ids(answer_assessment, "answer_assessment")
    validate_provenance(
        {
            "train": train,
            "validation": validation,
            "test": test,
            "balanced_train": balanced,
            "answer_assessment": answer_assessment,
            "misconception_training": misconception_raw,
        },
        master,
    )
    validate_correctness_data(train, validation, test, balanced)

    # The misconception table must be an exact projection of all primary-
    # diagnosed master rows, with no changed IDs, labels, or source fields.
    master_diagnosed = master[master.primary_misconception_id.astype(str).str.strip() != ""].copy()
    if set(misconception_raw.response_id) != set(master_diagnosed.response_id):
        raise ValueError("misconception_training response IDs do not exactly match diagnosed master IDs")
    master_diagnosed_index = master_diagnosed.set_index("response_id")
    misconception_index = misconception_raw.set_index("response_id")
    for col in ["question_id", "concept_id", "student_answer", "primary_misconception_id", "split"]:
        left = misconception_index.loc[master_diagnosed_index.index, col].astype(str).to_numpy()
        right = master_diagnosed_index[col].astype(str).to_numpy()
        if not (left == right).all():
            raise ValueError(f"misconception_training.{col} differs from diagnosed rows in responses_master.csv")

    expected_split_sizes = {"train": 4620, "validation": 990, "test_unseen_questions": 990}
    for name, df in [("train", train), ("validation", validation), ("test_unseen_questions", test)]:
        if len(df) != expected_split_sizes[name]:
            raise ValueError(f"{name} row count expected {expected_split_sizes[name]}, found {len(df)}")

    # Ensure prebuilt assessment inputs and split files refer to the same
    # records/targets; use split CSVs below as the source of train/validation/test.
    assessment_map = answer_assessment.set_index("response_id")
    for name, df in [("train", train), ("validation", validation), ("test", test)]:
        missing_ids = set(df.response_id) - set(assessment_map.index)
        if missing_ids:
            raise ValueError(f"{name} has {len(missing_ids)} IDs missing from answer_assessment.csv")
        matched = assessment_map.loc[df.response_id]
        if not (matched.correctness_label.to_numpy() == df.correctness_label.to_numpy()).all():
            raise ValueError(f"Correctness labels differ between {name} and answer_assessment.csv")
        for col in INPUT_COLUMNS.values():
            if not (matched[col].astype(str).to_numpy() == df[col].astype(str).to_numpy()).all():
                raise ValueError(f"Input field {col} differs between {name} and answer_assessment.csv")

    # Classifier candidates see only explicitly whitelisted input text columns.
    correctness_sources = [
        ("train_full_unweighted", train, None),
        ("train_full_class_weight_balanced", train, "balanced"),
        ("correctness_train_balanced_subset", balanced, None),
    ]
    correctness_labels = CORRECTNESS_LABELS
    best_correctness, correctness_candidates = fit_candidates(
        task_name="correctness",
        train_sources=correctness_sources,
        validation=validation,
        labels=correctness_labels,
        target_column="correctness_label",
    )
    best_correctness["_baseline_train_labels"] = train.correctness_label.astype(str).tolist()

    # Misconception data are split before model fitting. The test records are
    # never included in candidate fitting or validation-based model selection.
    misconception = build_misconception_inputs(misconception_raw, questions, concepts)
    mis_train = misconception[misconception.split == "train"].copy()
    mis_val = misconception[misconception.split == "validation"].copy()
    mis_test = misconception[misconception.split == "test_unseen_questions"].copy()
    expected_counts = {"train": 2520, "validation": 540, "test_unseen_questions": 540}
    actual_counts = misconception.split.value_counts().to_dict()
    if actual_counts != expected_counts:
        raise ValueError(f"Unexpected misconception split counts: {actual_counts}; expected {expected_counts}")
    for label in MISCONCEPTION_LABELS:
        counts = misconception.groupby("split").primary_misconception_id.apply(lambda s: int((s == label).sum()))
        expected_per_split = {"train": 210, "validation": 45, "test_unseen_questions": 45}
        for split_name, expected_count in expected_per_split.items():
            actual = int(counts.get(split_name, 0))
            if actual != expected_count:
                raise ValueError(f"{label} in {split_name}: expected {expected_count}, found {actual}")

    mis_sources = [("misconception_training_train_only", mis_train, None)]
    best_misconception, misconception_candidates = fit_candidates(
        task_name="misconception",
        train_sources=mis_sources,
        validation=mis_val,
        labels=MISCONCEPTION_LABELS,
        target_column="primary_misconception_id",
    )
    best_misconception["_baseline_train_labels"] = mis_train.primary_misconception_id.astype(str).tolist()

    # Timestamped output prevents overwriting earlier experimental artifacts.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = root / "artifacts" / f"baseline_v0_3_0_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    # Only the two validation-selected candidates are evaluated on test.
    correctness_test_metrics = evaluate_selected(
        best_correctness, test, "correctness_label", "correctness", output_dir
    )
    misconception_test_metrics = evaluate_selected(
        best_misconception, mis_test, "primary_misconception_id", "misconception", output_dir
    )

    # Save trained-on-train artifacts. Validation is used only for selection;
    # test is used only for the one final evaluation above.
    correctness_bundle = {
        "pipeline": best_correctness["pipeline"],
        "task": "five_class_correctness_classification",
        "dataset_version": VERSION,
        "model_name": best_correctness["model"],
        "input_variant": best_correctness["input_variant"],
        "input_column": best_correctness["input_column"],
        "classes": correctness_labels,
        "training_source": best_correctness["training_source"],
        "training_rows": best_correctness["train_rows"],
        "training_split_only": True,
        "data_status": "synthetic_procedural_pending_human_review",
        "taxonomy_status": "pending_sme_review",
    }
    misconception_bundle = {
        "pipeline": best_misconception["pipeline"],
        "task": "twelve_class_primary_misconception_diagnosis",
        "dataset_version": VERSION,
        "model_name": best_misconception["model"],
        "input_variant": best_misconception["input_variant"],
        "input_column": best_misconception["input_column"],
        "classes": MISCONCEPTION_LABELS,
        "training_source": best_misconception["training_source"],
        "training_rows": best_misconception["train_rows"],
        "training_split_only": True,
        "data_status": "synthetic_procedural_pending_human_review",
        "taxonomy_status": "pending_sme_review",
    }
    joblib.dump(correctness_bundle, output_dir / "correctness_baseline.joblib", compress=3)
    joblib.dump(misconception_bundle, output_dir / "misconception_baseline.joblib", compress=3)

    candidates = pd.DataFrame(correctness_candidates + misconception_candidates)
    candidates.to_csv(output_dir / "validation_candidate_comparison.csv", index=False, encoding="utf-8-sig")

    def selected_summary(best: dict[str, Any], validation_rows: int, test_rows: int) -> dict[str, Any]:
        return {
            "model": best["model"],
            "training_source": best["training_source"],
            "input_variant": best["input_variant"],
            "class_weight": best["class_weight"] or "none",
            "training_rows": best["train_rows"],
            "validation_rows": validation_rows,
            "test_rows": test_rows,
            "selection_metric": "validation_macro_f1; tie-breakers=validation_balanced_accuracy,validation_accuracy",
            "validation_metrics": best["validation_metrics"],
        }

    results = {
        "project": "Adaptive Tutor AI",
        "dataset_version": VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "sklearn_version": sklearn.__version__,
        "data_provenance": {
            "all_responses_synthetic": True,
            "review_status": "pending_human_review",
            "taxonomy_review_status": "pending_sme_review",
            "human_validation_claimed": False,
            "real_student_generalization_claimed": False,
        },
        "methodology": {
            "features": "word TF-IDF (1-2 grams) + character TF-IDF (char_wb 3-5 grams)",
            "candidate_models": ["LogisticRegression", "LinearSVC"],
            "input_variants": list(INPUT_COLUMNS),
            "selection": "validation macro-F1; deterministic tie-breakers balanced accuracy then accuracy",
            "test_policy": "The unseen-question test split was not used for fitting or model selection; one selected candidate per task was evaluated on test.",
            "text_fields_only": True,
            "target_columns_excluded_from_features": True,
        },
        "correctness": {
            "selected": selected_summary(best_correctness, len(validation), len(test)),
            "test_metrics": correctness_test_metrics,
            "majority_baseline": correctness_test_metrics["majority_baseline"],
            "candidate_count": len(correctness_candidates),
        },
        "misconception": {
            "selected": selected_summary(best_misconception, len(mis_val), len(mis_test)),
            "test_metrics": misconception_test_metrics,
            "majority_baseline": misconception_test_metrics["majority_baseline"],
            "candidate_count": len(misconception_candidates),
            "class_count": len(MISCONCEPTION_LABELS),
        },
    }
    (output_dir / "baseline_training_metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8"
    )

    model_card = f"""# Adaptive Tutor AI — Baseline Model Card

- Dataset: `{VERSION}`
- Run: `{output_dir.name}`
- Data: synthetic procedural responses only
- Review: pending human review; taxonomy pending SME review
- Human validation: not performed
- Real-student generalization: not established

## Correctness model
- Model: `{best_correctness['model']}`
- Input: `{best_correctness['input_variant']}`
- Training source: `{best_correctness['training_source']}`
- Train rows: {best_correctness['train_rows']}
- Validation macro-F1: {best_correctness['validation_metrics']['macro_f1']:.4f}
- Unseen-question test macro-F1: {correctness_test_metrics['macro_f1']:.4f}
- Unseen-question test accuracy: {correctness_test_metrics['accuracy']:.4f}

## Misconception model
- Model: `{best_misconception['model']}`
- Input: `{best_misconception['input_variant']}`
- Train rows: {best_misconception['train_rows']}
- Validation macro-F1: {best_misconception['validation_metrics']['macro_f1']:.4f}
- Unseen-question test macro-F1: {misconception_test_metrics['macro_f1']:.4f}
- Unseen-question test accuracy: {misconception_test_metrics['accuracy']:.4f}

## Method and limitations
Candidate selection used validation macro-F1, with balanced accuracy and accuracy as tie-breakers. Test data were reserved for final evaluation after selection. The stored pipelines were fitted on training rows only. These results are prototype baselines on synthetic, procedurally composed responses; they do not demonstrate clinical/educational validity, human agreement, SME approval, or generalization to real learners.
"""
    (output_dir / "MODEL_CARD.md").write_text(model_card, encoding="utf-8")

    print(json.dumps({
        "status": "PASS",
        "output_dir": str(output_dir),
        "correctness_selected": {
            "model": best_correctness["model"],
            "input_variant": best_correctness["input_variant"],
            "training_source": best_correctness["training_source"],
            "validation_macro_f1": best_correctness["validation_metrics"]["macro_f1"],
            "test_macro_f1": correctness_test_metrics["macro_f1"],
            "test_accuracy": correctness_test_metrics["accuracy"],
        },
        "misconception_selected": {
            "model": best_misconception["model"],
            "input_variant": best_misconception["input_variant"],
            "validation_macro_f1": best_misconception["validation_metrics"]["macro_f1"],
            "test_macro_f1": misconception_test_metrics["macro_f1"],
            "test_accuracy": misconception_test_metrics["accuracy"],
        },
        "candidate_models_evaluated_on_validation": len(correctness_candidates) + len(misconception_candidates),
        "test_evaluations": 2,
        "human_review": "PENDING",
        "synthetic_data_notice": "Results are prototype-only and not evidence of real-student generalization.",
    }, ensure_ascii=False, indent=2, default=json_default))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
