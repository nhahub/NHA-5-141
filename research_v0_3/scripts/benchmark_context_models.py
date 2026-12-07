"""Question-held-out context benchmark for the synthetic v0.3 research data.

Only ``diagnosed_single`` rows with a non-empty primary label are candidates.
The evaluation label set is the intersection of candidate labels across train,
validation, and unseen-question test. Every split is filtered to that exact set
before any model is fit or scored. This is a research benchmark; the source
responses are synthetic and pending human review.
"""
from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


RESEARCH_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = RESEARCH_ROOT / "data" / "splits"
DEFAULT_OUTPUT_DIR = RESEARCH_ROOT / "staging" / "context_benchmark"
CANONICAL_TAXONOMY_PATH = RESEARCH_ROOT / "data" / "processed" / "misconceptions.csv"
CANONICAL_LABEL_COLUMN = "misconception_id"
SPLITS = {
    "train": "train.csv",
    "validation": "validation.csv",
    "test_unseen_questions": "test_unseen_questions.csv",
}
INPUTS = {
    "answer_only": "input_answer_only",
    "question_answer": "input_question_answer",
    "question_concept_answer": "input_question_concept_answer",
}
LABEL_COLUMN = "primary_misconception_id"
STATUS_COLUMN = "diagnosis_status"
QUESTION_COLUMN = "question_id"
STUDENT_COLUMN = "student_id"
DIAGNOSIS_STATUS = "diagnosed_single"
REQUIRED_COLUMNS = {
    QUESTION_COLUMN, "student_answer", LABEL_COLUMN, STATUS_COLUMN, *INPUTS.values()
}
MIN_ELIGIBLE_CLASSES = 2
MIN_TRAIN_SAMPLES_PER_CLASS = 2
MIN_EVALUATION_SAMPLES_PER_CLASS = 1
SEED = 42


def load_split(path: Path) -> pd.DataFrame:
    """Load one split and reject malformed schemas without silently repairing them."""
    path = Path(path)
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"{path} is empty and has no CSV columns") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Could not parse split CSV {path}: {exc}") from exc
    validate_required_columns(frame, str(path))
    return frame


def validate_required_columns(frame: pd.DataFrame, split_name: str = "split") -> None:
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"{split_name} is missing required columns: {missing}")


def _nonempty_text(values: pd.Series) -> pd.Series:
    return values.fillna("").astype(str).str.strip()


def load_canonical_labels(path: Path = CANONICAL_TAXONOMY_PATH) -> frozenset[str]:
    """Load canonical misconception IDs from the v0.3 taxonomy source of truth."""
    path = Path(path)
    try:
        taxonomy = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise ValueError(f"Could not load canonical misconception taxonomy at {path}: {exc}") from exc
    if CANONICAL_LABEL_COLUMN not in taxonomy.columns:
        raise ValueError(
            f"Canonical misconception taxonomy at {path} is missing required column "
            f"{CANONICAL_LABEL_COLUMN!r}"
        )
    labels = _nonempty_text(taxonomy[CANONICAL_LABEL_COLUMN]).tolist()
    if not labels or any(not label for label in labels):
        raise ValueError(f"Canonical misconception taxonomy at {path} contains empty IDs")
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    if duplicates:
        raise ValueError(f"Canonical misconception taxonomy at {path} contains duplicate IDs: {duplicates}")
    return frozenset(labels)


def ensure_output_directory_is_empty(output_dir: Path) -> None:
    """Reject existing benchmark artifacts before a run can write any output."""
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return
    if not output_dir.is_dir():
        raise FileExistsError(f"Benchmark output path is not a directory: {output_dir}")
    try:
        next(output_dir.iterdir())
    except StopIteration:
        return
    raise FileExistsError(
        f"Benchmark output directory is not empty: {output_dir}. "
        "Choose a new or empty --output-dir; existing benchmark artifacts are never replaced."
    )


@contextmanager
def reserve_output_directory(output_dir: Path):
    """Atomically reserve an empty output directory for one benchmark run."""
    output_dir = Path(output_dir)
    ensure_output_directory_is_empty(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reservation_path = output_dir / ".benchmark.lock"
    try:
        reservation = reservation_path.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise FileExistsError(
            f"Benchmark output directory is already reserved by another run: {output_dir}"
        ) from exc

    try:
        reservation.write("This directory is reserved by an active benchmark run.\n")
        reservation.flush()
        unexpected_entries = [path.name for path in output_dir.iterdir() if path != reservation_path]
        if unexpected_entries:
            raise FileExistsError(
                f"Benchmark output directory became nonempty while reserving it: {output_dir}; "
                f"found {sorted(unexpected_entries)}"
            )
        yield output_dir
    finally:
        reservation.close()
        reservation_path.unlink(missing_ok=True)


def validate_grouped_splits(raw_splits: Mapping[str, pd.DataFrame]) -> None:
    """Enforce question-held-out partitions before filtering labels or rows."""
    expected = set(SPLITS)
    if set(raw_splits) != expected:
        raise ValueError(f"Expected splits {sorted(expected)}, got {sorted(raw_splits)}")
    for split_name, frame in raw_splits.items():
        validate_required_columns(frame, split_name)
        question_ids = _nonempty_text(frame[QUESTION_COLUMN])
        if question_ids.eq("").any():
            raise ValueError(f"{split_name} contains {int(question_ids.eq('').sum())} rows with empty question_id")

    names = list(SPLITS)
    for index, left_name in enumerate(names):
        left = raw_splits[left_name]
        left_questions = set(_nonempty_text(left[QUESTION_COLUMN]))
        for right_name in names[index + 1:]:
            right = raw_splits[right_name]
            overlap = left_questions & set(_nonempty_text(right[QUESTION_COLUMN]))
            if overlap:
                sample = sorted(overlap)[:5]
                raise ValueError(
                    f"Question-group leakage between {left_name} and {right_name}: "
                    f"{len(overlap)} shared question_id values (examples: {sample})"
                )

    student_presence = [STUDENT_COLUMN in raw_splits[name].columns for name in names]
    if any(student_presence) and not all(student_presence):
        raise ValueError(f"{STUDENT_COLUMN} must be present in all splits or none")
    if all(student_presence):
        for index, left_name in enumerate(names):
            left_students = set(_nonempty_text(raw_splits[left_name][STUDENT_COLUMN])) - {""}
            for right_name in names[index + 1:]:
                overlap = left_students & (set(_nonempty_text(raw_splits[right_name][STUDENT_COLUMN])) - {""})
                if overlap:
                    raise ValueError(
                        f"Response-group leakage between {left_name} and {right_name}: "
                        f"{len(overlap)} shared {STUDENT_COLUMN} values"
                    )


def _diagnosis_candidates(frame: pd.DataFrame, split_name: str) -> tuple[pd.DataFrame, dict]:
    status = _nonempty_text(frame[STATUS_COLUMN])
    labels = _nonempty_text(frame[LABEL_COLUMN])
    diagnosed = status.eq(DIAGNOSIS_STATUS)
    has_label = labels.ne("")
    candidates = diagnosed & has_label
    missing_label_rows = int((diagnosed & ~has_label).sum())
    status_excluded = ~diagnosed
    audit = {
        "input_rows": int(len(frame)),
        "diagnosis_status_counts": {str(k): int(v) for k, v in status.value_counts().sort_index().items()},
        "diagnosed_single_rows": int(diagnosed.sum()),
        "excluded_non_diagnosed_rows": int(status_excluded.sum()),
        "excluded_missing_primary_label_rows": missing_label_rows,
        "candidate_rows_before_shared_label_filter": int(candidates.sum()),
        "candidate_label_counts": {
            str(k): int(v) for k, v in labels.loc[candidates].value_counts().sort_index().items()
        },
    }
    candidate_frame = frame.loc[candidates].copy().reset_index(drop=True)
    student_answers = _nonempty_text(candidate_frame["student_answer"])
    empty_answers = student_answers.eq("")
    if empty_answers.any():
        rows = (np.flatnonzero(empty_answers.to_numpy())[:5] + 2).tolist()
        raise ValueError(
            f"{split_name}.student_answer has {int(empty_answers.sum())} empty values on diagnosed labeled rows "
            f"(CSV row examples: {rows}); provide the canonical answer text before benchmarking."
        )
    for column in INPUTS.values():
        content = _nonempty_text(candidate_frame[column])
        bad = content.eq("")
        if bad.any():
            rows = (np.flatnonzero(bad.to_numpy())[:5] + 2).tolist()
            raise ValueError(
                f"{split_name}.{column} has {int(bad.sum())} empty values on diagnosed labeled rows "
                f"(CSV row examples: {rows}); rebuild the input field instead of silently dropping responses."
            )
        candidate_frame[column] = content
    answer_only = candidate_frame[INPUTS["answer_only"]]
    mismatched_answers = answer_only.ne(student_answers)
    if mismatched_answers.any():
        rows = (np.flatnonzero(mismatched_answers.to_numpy())[:5] + 2).tolist()
        raise ValueError(
            f"{split_name}.input_answer_only does not match student_answer on "
            f"{int(mismatched_answers.sum())} diagnosed labeled rows "
            f"(CSV row examples: {rows}); rebuild input_answer_only from student_answer."
        )
    candidate_frame["student_answer"] = student_answers
    candidate_frame[LABEL_COLUMN] = labels.loc[candidates].to_numpy()
    return candidate_frame, audit


def filter_splits_to_labels(
    candidates: Mapping[str, pd.DataFrame],
    eligible_labels: Sequence[str],
    audits: Mapping[str, dict] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    """Filter all splits to one declared label set and report every exclusion."""
    labels = tuple(sorted({str(label).strip() for label in eligible_labels if str(label).strip()}))
    if len(labels) < MIN_ELIGIBLE_CLASSES:
        raise ValueError(
            f"Need at least {MIN_ELIGIBLE_CLASSES} eligible classes after shared-label filtering; got {len(labels)}: {list(labels)}"
        )
    filtered = {}
    report = {}
    for split_name in SPLITS:
        if split_name not in candidates:
            raise ValueError(f"Missing candidate split {split_name!r}")
        frame = candidates[split_name]
        labels_in_split = _nonempty_text(frame[LABEL_COLUMN])
        keep = labels_in_split.isin(labels)
        selected = frame.loc[keep].copy().reset_index(drop=True)
        excluded = frame.loc[~keep]
        excluded_label_counts = {
            str(k): int(v) for k, v in _nonempty_text(excluded[LABEL_COLUMN]).value_counts().sort_index().items()
        }
        if selected.empty:
            raise ValueError(
                f"{split_name} is empty after filtering to eligible labels {list(labels)}; "
                f"candidate labels were {sorted(set(labels_in_split))}"
            )
        audit = dict((audits or {}).get(split_name, {}))
        audit.update({
            "eligible_rows": int(len(selected)),
            "excluded_shared_label_rows": int(len(excluded)),
            "excluded_shared_label_counts": excluded_label_counts,
            "excluded_shared_labels": sorted(excluded_label_counts),
            "eligible_label_counts": {
                str(k): int(v) for k, v in _nonempty_text(selected[LABEL_COLUMN]).value_counts().sort_index().items()
            },
            "excluded_total_rows": int(audit.get("excluded_non_diagnosed_rows", 0)
                                        + audit.get("excluded_missing_primary_label_rows", 0)
                                        + len(excluded)),
        })
        report[split_name] = audit
        filtered[split_name] = selected
    return filtered, report


def prepare_evaluation_splits(
    raw_splits: Mapping[str, pd.DataFrame],
    *,
    min_train_per_class: int = MIN_TRAIN_SAMPLES_PER_CLASS,
    min_evaluation_per_class: int = MIN_EVALUATION_SAMPLES_PER_CLASS,
    min_classes: int = MIN_ELIGIBLE_CLASSES,
) -> tuple[dict[str, pd.DataFrame], tuple[str, ...], dict[str, dict]]:
    """Validate the split contract, choose shared labels, and filter every split."""
    validate_grouped_splits(raw_splits)
    candidates = {}
    audits = {}
    for split_name in SPLITS:
        candidates[split_name], audits[split_name] = _diagnosis_candidates(
            raw_splits[split_name], split_name
        )
    canonical_labels = load_canonical_labels()
    observed_labels = set().union(*(
        set(_nonempty_text(frame[LABEL_COLUMN])) for frame in candidates.values()
    ))
    invalid_labels = sorted(observed_labels - canonical_labels)
    if invalid_labels:
        raise ValueError(
            "Found unknown or placeholder primary_misconception_id values not present in the "
            f"canonical taxonomy at {CANONICAL_TAXONOMY_PATH}: {invalid_labels}"
        )
    label_sets = {
        split_name: set(_nonempty_text(frame[LABEL_COLUMN]))
        for split_name, frame in candidates.items()
    }
    eligible_labels = tuple(sorted(set.intersection(*(label_sets[name] for name in SPLITS))))
    if len(eligible_labels) < min_classes:
        counts = {name: sorted(labels) for name, labels in label_sets.items()}
        raise ValueError(
            f"Need at least {min_classes} labels present in train, validation, and unseen-question test; "
            f"found {len(eligible_labels)} shared labels {list(eligible_labels)}. Per-split candidate labels: {counts}"
        )
    filtered, report = filter_splits_to_labels(candidates, eligible_labels, audits)

    per_class_limits = {
        "train": min_train_per_class,
        "validation": min_evaluation_per_class,
        "test_unseen_questions": min_evaluation_per_class,
    }
    for split_name, frame in filtered.items():
        limit = per_class_limits[split_name]
        counts = _nonempty_text(frame[LABEL_COLUMN]).value_counts().reindex(eligible_labels, fill_value=0)
        below = {label: int(count) for label, count in counts.items() if count < limit}
        if len(frame) < min_classes or below:
            raise ValueError(
                f"{split_name} has insufficient eligible samples: {len(frame)} rows; "
                f"each eligible class requires at least {limit}, deficient counts: {below}"
            )
    return filtered, eligible_labels, report


def make_vectorizer() -> FeatureUnion:
    """Text vocabulary and IDF are fit within each training-only sklearn pipeline."""
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000)),
        ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2,
                                 sublinear_tf=True, max_features=50000)),
    ])


def model_factories():
    return {
        "LogisticRegression": lambda: Pipeline([
            ("tfidf", make_vectorizer()),
            ("model", LogisticRegression(max_iter=2500, class_weight="balanced", C=3.0,
                                          random_state=SEED)),
        ]),
        "LinearSVC": lambda: Pipeline([
            ("tfidf", make_vectorizer()),
            ("model", LinearSVC(C=1.0, class_weight="balanced", random_state=SEED)),
        ]),
        "RandomForest": lambda: Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                      max_features=20000, sublinear_tf=True)),
            ("model", RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample",
                                              random_state=SEED, n_jobs=-1, min_samples_leaf=2)),
        ]),
    }


def evaluate(y_true, y_pred, labels: Sequence[str]) -> dict:
    labels = tuple(labels)
    if not labels:
        raise ValueError("Cannot calculate metrics without an explicit evaluation label set")
    actual = set(map(str, y_true))
    predicted = set(map(str, y_pred))
    unexpected = sorted((actual | predicted) - set(labels))
    if unexpected:
        raise ValueError(f"Metric inputs contain labels outside the evaluation label set: {unexpected}")
    missing_support = sorted(set(labels) - actual)
    if missing_support:
        raise ValueError(f"Metric input is missing true samples for eligible labels: {missing_support}")
    report = classification_report(
        y_true, y_pred, labels=list(labels), output_dict=True, zero_division=0
    )
    per_class = {
        label: {
            "precision": float(report[label]["precision"]),
            "recall": float(report[label]["recall"]),
            "f1": float(report[label]["f1-score"]),
            "support": int(report[label]["support"]),
        }
        for label in labels
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0)),
        "per_class": per_class,
    }


def label_to_id(labels: Sequence[str]) -> dict[str, int]:
    ordered = tuple(labels)
    if not ordered or len(set(ordered)) != len(ordered):
        raise ValueError("The DL class mapping requires a non-empty, duplicate-free label sequence")
    if ordered != tuple(sorted(ordered)):
        raise ValueError("The DL class mapping must use the sorted shared evaluation label order")
    return {label: index for index, label in enumerate(ordered)}


def encode_labels(values: Sequence[str], labels: Sequence[str]) -> np.ndarray:
    mapping = label_to_id(labels)
    unexpected = sorted(set(map(str, values)) - set(mapping))
    if unexpected:
        raise ValueError(f"Cannot encode labels outside the shared evaluation set: {unexpected}")
    return np.asarray([mapping[str(value)] for value in values], dtype=np.int64)


def run_dl(train_text, y_train, val_text, y_val, test_text, y_test, labels, output_dir, feature_name):
    """Optional CNN/BiLSTM. Text vocabulary adapts on training rows only."""
    import tensorflow as tf
    from sklearn.utils.class_weight import compute_class_weight

    labels = tuple(labels)
    label_to_id(labels)  # validate and freeze the exact same mapping for both models.
    yt = encode_labels(y_train, labels)
    yv = encode_labels(y_val, labels)
    ytest = encode_labels(y_test, labels)
    if len(train_text) != len(yt) or len(val_text) != len(yv) or len(test_text) != len(ytest):
        raise ValueError("Text and label row counts do not match for the DL benchmark")

    tf.keras.utils.set_random_seed(SEED)
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=12000, output_sequence_length=160, standardize="lower_and_strip_punctuation"
    )
    vectorizer.adapt(tf.data.Dataset.from_tensor_slices(train_text).batch(128))
    x_train = vectorizer(tf.constant(train_text)).numpy()
    x_val = vectorizer(tf.constant(val_text)).numpy()
    x_test = vectorizer(tf.constant(test_text)).numpy()
    classes = np.arange(len(labels))
    weights = compute_class_weight("balanced", classes=classes, y=yt)
    class_weights = dict(enumerate(weights))
    results = []
    output_dir = Path(output_dir)
    for kind in ("CNN", "BiLSTM"):
        tf.keras.utils.set_random_seed(SEED)
        inputs = tf.keras.Input(shape=(160,), dtype="int64")
        x = tf.keras.layers.Embedding(12000, 96, mask_zero=(kind == "BiLSTM"))(inputs)
        if kind == "CNN":
            x = tf.keras.layers.Conv1D(128, 3, activation="relu")(x)
            x = tf.keras.layers.GlobalMaxPooling1D()(x)
        else:
            x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(48))(x)
        x = tf.keras.layers.Dropout(0.35)(x)
        outputs = tf.keras.layers.Dense(len(labels), activation="softmax")(x)
        model = tf.keras.Model(inputs, outputs)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=2e-3),
            loss="sparse_categorical_crossentropy", metrics=["accuracy"],
        )
        model.fit(
            x_train, yt, validation_data=(x_val, yv), epochs=12, batch_size=64,
            class_weight=class_weights,
            callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2,
                                                        restore_best_weights=True)],
            verbose=0,
        )
        val_ids = np.asarray(model.predict(x_val, verbose=0)).argmax(axis=1)
        test_ids = np.asarray(model.predict(x_test, verbose=0)).argmax(axis=1)
        val_pred = [labels[index] for index in val_ids]
        test_pred = [labels[index] for index in test_ids]
        results.append({
            "feature_set": feature_name, "model": kind, "classes": list(labels),
            "validation": evaluate(y_val, val_pred, labels),
            "test_unseen_questions": evaluate(y_test, test_pred, labels),
        })
        model.save(output_dir / f"{feature_name}_{kind.lower()}.keras")
    return results


def run_ml_benchmark(splits, labels, output_dir, factories=None):
    """Fit ML candidates on train only; validation/test are transform and score only."""
    factories = factories or model_factories()
    results = []
    train, validation, test = (splits[name] for name in SPLITS)
    y_train = _nonempty_text(train[LABEL_COLUMN]).tolist()
    y_validation = _nonempty_text(validation[LABEL_COLUMN]).tolist()
    y_test = _nonempty_text(test[LABEL_COLUMN]).tolist()
    for feature_name, column in INPUTS.items():
        x_train = _nonempty_text(train[column]).tolist()
        x_validation = _nonempty_text(validation[column]).tolist()
        x_test = _nonempty_text(test[column]).tolist()
        for model_name, factory in factories.items():
            model = factory()
            model.fit(x_train, y_train)
            model_classes = set(map(str, getattr(model, "classes_", ())))
            if model_classes != set(labels):
                raise ValueError(
                    f"{model_name} fitted classes {sorted(model_classes)} do not match "
                    f"the shared evaluation set {list(labels)}"
                )
            validation_prediction = model.predict(x_validation)
            test_prediction = model.predict(x_test)
            result = {
                "feature_set": feature_name,
                "input_column": column,
                "model": model_name,
                "classes": list(labels),
                "train_rows": len(train),
                "validation_rows": len(validation),
                "test_unseen_questions_rows": len(test),
                "validation": evaluate(y_validation, validation_prediction, labels),
                "test_unseen_questions": evaluate(y_test, test_prediction, labels),
            }
            results.append(result)
            joblib.dump(model, Path(output_dir) / f"{feature_name}_{model_name.lower()}.joblib")
    return results


def _summary_rows(results, split_report, labels):
    rows = []
    for item in results:
        if "validation" not in item:
            continue
        row = {
            "feature_set": item["feature_set"],
            "model": item["model"],
            "eligible_labels": json.dumps(list(labels)),
            "train_rows": item.get("train_rows", split_report["train"]["eligible_rows"]),
            "validation_rows": item.get("validation_rows", split_report["validation"]["eligible_rows"]),
            "test_unseen_questions_rows": item.get(
                "test_unseen_questions_rows", split_report["test_unseen_questions"]["eligible_rows"]
            ),
            "train_excluded_rows": split_report["train"]["excluded_total_rows"],
            "validation_excluded_rows": split_report["validation"]["excluded_total_rows"],
            "test_excluded_rows": split_report["test_unseen_questions"]["excluded_total_rows"],
        }
        for split_name, output_prefix in (("validation", "validation"),
                                          ("test_unseen_questions", "test_unseen_questions")):
            for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
                row[f"{output_prefix}_{metric}"] = item[split_name][metric]
        rows.append(row)
    # Validation metrics are the only ranking key. Test performance is never a selection/tie-break key.
    return sorted(rows, key=lambda row: (-row["validation_macro_f1"], row["feature_set"], row["model"]))


def _per_class_rows(results):
    rows = []
    for item in results:
        for split_name in ("validation", "test_unseen_questions"):
            metrics = item.get(split_name)
            if not metrics:
                continue
            for label, scores in metrics["per_class"].items():
                rows.append({
                    "feature_set": item["feature_set"],
                    "model": item["model"],
                    "split": split_name,
                    "label": label,
                    **scores,
                })
    return rows


def run_benchmark(data_dir=DEFAULT_DATA_DIR, output_dir=DEFAULT_OUTPUT_DIR, include_dl=False):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    ensure_output_directory_is_empty(output_dir)
    raw_splits = {
        split_name: load_split(data_dir / filename)
        for split_name, filename in SPLITS.items()
    }
    splits, labels, split_report = prepare_evaluation_splits(raw_splits)
    with reserve_output_directory(output_dir):
        return _run_benchmark_reserved(splits, labels, split_report, output_dir, include_dl)


def _run_benchmark_reserved(splits, labels, split_report, output_dir, include_dl):
    """Write benchmark results while holding the output-directory reservation."""
    results = run_ml_benchmark(splits, labels, output_dir)
    if include_dl:
        try:
            for feature_name, column in INPUTS.items():
                results.extend(run_dl(
                    _nonempty_text(splits["train"][column]).tolist(),
                    _nonempty_text(splits["train"][LABEL_COLUMN]).tolist(),
                    _nonempty_text(splits["validation"][column]).tolist(),
                    _nonempty_text(splits["validation"][LABEL_COLUMN]).tolist(),
                    _nonempty_text(splits["test_unseen_questions"][column]).tolist(),
                    _nonempty_text(splits["test_unseen_questions"][LABEL_COLUMN]).tolist(),
                    labels, output_dir, feature_name,
                ))
        except ImportError as exc:
            results.append({
                "model": "DL_UNAVAILABLE",
                "reason": f"TensorFlow optional dependency unavailable: {exc}",
            })

    payload = {
        "dataset_version": "0.3.0",
        "dataset_status": "synthetic_procedural; pending_human_review",
        "evaluation_protocol": (
            "Question-grouped train/validation/unseen-question test. Question and available student IDs "
            "must be disjoint across splits. Shared eligible labels are fixed before fitting and all splits "
            "are filtered to the same set. Vectorizers and DL vocabulary adapt on train only."
        ),
        "model_selection": "No hyperparameter/model selection uses unseen test. Summary rows sort by validation Macro-F1 only.",
        "warning": (
            "All v0.3 responses are procedural synthetic examples pending human review. "
            "These scores are not real-student validation or classroom generalization evidence."
        ),
        "eligible_labels": list(labels),
        "split_audit": split_report,
        "results": results,
    }
    (output_dir / "context_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    summary_rows = _summary_rows(results, split_report, labels)
    pd.DataFrame(summary_rows).to_csv(output_dir / "context_benchmark_summary.csv", index=False)
    pd.DataFrame(_per_class_rows(results)).to_csv(
        output_dir / "context_benchmark_per_class.csv", index=False
    )
    (output_dir / "context_benchmark_split_audit.json").write_text(
        json.dumps({"eligible_labels": list(labels), "splits": split_report}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "saved_to": str(output_dir),
        "eligible_labels": list(labels),
        "split_rows": {name: report["eligible_rows"] for name, report in split_report.items()},
        "excluded_rows": {name: report["excluded_total_rows"] for name, report in split_report.items()},
        "model_runs": len([item for item in results if "validation" in item]),
    }, indent=2))
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--include-dl", action="store_true", help="Also run optional TensorFlow CNN and BiLSTM models.")
    args = parser.parse_args(argv)
    run_benchmark(args.data_dir, args.output_dir, include_dl=args.include_dl)


if __name__ == "__main__":
    main()

