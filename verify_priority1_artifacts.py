"""Verify integrity, loadability, and metric consistency of Priority 1 artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from context_features import contextual_inputs

ROOT = Path(__file__).resolve().parent
P1 = ROOT / "results" / "priority1"
CTX = ROOT / "results" / "contextual"
TOLERANCE = 1e-10


def require_files(paths):
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required artifact is missing: {path.relative_to(ROOT)}")
        if path.stat().st_size == 0:
            raise ValueError(f"Required artifact is empty: {path.relative_to(ROOT)}")


def close(actual, expected, label):
    if not np.isclose(float(actual), float(expected), atol=TOLERANCE, rtol=0):
        raise AssertionError(f"{label}: saved={expected}, recomputed={actual}")


def verify_primary_predictions():
    metrics = pd.read_csv(P1 / "contextual_benchmark.csv")
    predictions = pd.read_csv(P1 / "group_split_predictions.csv", keep_default_na=False)
    labels = sorted(pd.read_csv(ROOT / "data" / "misconceptions.csv").label.astype(str).unique())
    per_class = pd.read_csv(P1 / "per_class_evaluation.csv")
    all_cm = pd.read_csv(P1 / "confusion_matrices.csv")
    for (model, features, split), group in predictions.groupby(["model", "features", "split"]):
        saved = metrics[(metrics.model == model) & (metrics.features == features)
                        & metrics[f"{'validation' if split == 'validation' else 'test'}_accuracy"].notna()]
        if len(saved) != 1:
            raise AssertionError(f"Expected one benchmark row for {model}/{features}")
        row = saved.iloc[0]
        truth, pred = group.true_label, group.predicted_label
        prefix = "validation" if split == "validation" else "test"
        cm_split = "validation" if split == "validation" else "group_test"
        close(accuracy_score(truth, pred), row[f"{prefix}_accuracy"], f"{model}/{features} {split} accuracy")
        close(f1_score(truth, pred, labels=labels, average="macro", zero_division=0),
              row[f"{prefix}_macro_f1"], f"{model}/{features} {split} macro-F1")
        close(f1_score(truth, pred, labels=labels, average="weighted", zero_division=0),
              row[f"{prefix}_weighted_f1"], f"{model}/{features} {split} weighted-F1")

        saved_cm = all_cm[(all_cm.model == model) & (all_cm.features == features)
                          & (all_cm.split == cm_split)]
        expected_cm = confusion_matrix(truth, pred, labels=labels)
        saved_cm = saved_cm.pivot(index="true_label", columns="predicted_label", values="count")
        saved_cm = saved_cm.reindex(index=labels, columns=labels, fill_value=0).to_numpy()
        if not np.array_equal(expected_cm, saved_cm):
            raise AssertionError(f"{split} confusion matrix does not match predictions for {model}/{features}")
        saved_class = per_class[(per_class.model == model) & (per_class.features == features)
                                & (per_class.split == cm_split)].set_index("label").reindex(labels)
        actual_class = pd.DataFrame({
            "precision": [sum((truth == label) & (pred == label)) / max(1, sum(pred == label)) for label in labels],
            "recall": [sum((truth == label) & (pred == label)) / max(1, sum(truth == label)) for label in labels],
            "support": [sum(truth == label) for label in labels],
        }, index=labels)
        actual_class["f1"] = 2 * actual_class.precision * actual_class.recall / (
            actual_class.precision + actual_class.recall
        ).replace(0, np.nan)
        for metric in ("precision", "recall", "f1"):
            if not np.allclose(actual_class[metric].fillna(0), saved_class[metric].fillna(0), atol=TOLERANCE, rtol=0):
                raise AssertionError(f"{split} per-class {metric} does not match predictions for {model}/{features}")
        if not np.array_equal(actual_class.support.to_numpy(), saved_class.support.to_numpy()):
            raise AssertionError(f"{split} per-class support does not match predictions for {model}/{features}")

    unseen_metrics = pd.read_csv(P1 / "unseen_question_benchmark.csv")
    unseen = pd.read_csv(P1 / "unseen_question_predictions.csv", keep_default_na=False)
    unseen_class = per_class
    for key, group in unseen.groupby(["model", "features", "direction"]):
        model, features, direction = key
        saved = unseen_metrics[(unseen_metrics.model == model)
                               & (unseen_metrics.features == features)
                               & (unseen_metrics.direction == direction)]
        if len(saved) != 1:
            raise AssertionError(f"Expected one unseen-question score row for {key}")
        row = saved.iloc[0]
        close(accuracy_score(group.true_label, group.predicted_label), row.unseen_accuracy,
              f"{key} unseen accuracy")
        close(f1_score(group.true_label, group.predicted_label, labels=labels,
                       average="macro", zero_division=0), row.unseen_macro_f1,
              f"{key} unseen macro-F1")
        close(f1_score(group.true_label, group.predicted_label, labels=labels,
                       average="weighted", zero_division=0), row.unseen_weighted_f1,
              f"{key} unseen weighted-F1")
        split_name = f"unseen_question_{direction}"
        saved_cm = all_cm[(all_cm.model == model) & (all_cm.features == features)
                          & (all_cm.split == split_name)]
        saved_cm = saved_cm.pivot(index="true_label", columns="predicted_label", values="count")
        saved_cm = saved_cm.reindex(index=labels, columns=labels, fill_value=0).to_numpy()
        expected_cm = confusion_matrix(group.true_label, group.predicted_label, labels=labels)
        if not np.array_equal(expected_cm, saved_cm):
            raise AssertionError(f"Unseen-question confusion matrix does not match predictions for {key}")
        saved_class = unseen_class[(unseen_class.model == model) & (unseen_class.features == features)
                                   & (unseen_class.split == split_name)].set_index("label").reindex(labels)
        if not np.array_equal(saved_class.support.to_numpy(), expected_cm.sum(axis=1)):
            raise AssertionError(f"Unseen-question per-class support does not match predictions for {key}")


def verify_contextual_script_artifacts():
    for name in ("ml_benchmark.csv", "dl_benchmark.csv", "unseen_question_benchmark.csv"):
        pd.read_csv(CTX / name)
    metadata = json.loads((CTX / "run_metadata.json").read_text(encoding="utf-8"))
    per_class = pd.read_csv(CTX / "best_test_per_class.csv")
    matrix = pd.read_csv(CTX / "best_test_confusion_matrix.csv", index_col=0)
    if int(per_class.support.sum()) != metadata["test_rows"]:
        raise AssertionError("Contextual per-class support does not sum to its held-out test size")
    if int(matrix.to_numpy().sum()) != metadata["test_rows"]:
        raise AssertionError("Contextual confusion matrix does not sum to held-out test size")
    close(per_class.f1.mean(),
          pd.read_csv(CTX / "ml_benchmark.csv").iloc[0].test_macro_f1,
          "Contextual selected-model macro-F1")
    accuracy = np.trace(matrix.to_numpy()) / matrix.to_numpy().sum()
    close(accuracy, pd.read_csv(CTX / "ml_benchmark.csv").iloc[0].test_accuracy,
          "Contextual selected-model accuracy")


def verify_models():
    data = pd.read_csv(ROOT / "data" / "misconceptions.csv", keep_default_na=False)
    sample = data.iloc[[0]]
    checks = [
        (ROOT / "results" / "calibrated_model.joblib", [str(sample.student_answer.iloc[0])]),
        (P1 / "validation_selected_sklearn_candidate.joblib", [str(sample.student_answer.iloc[0])]),
        (CTX / "best_contextual_candidate.joblib", contextual_inputs(sample)),
    ]
    for path, model_input in checks:
        model = joblib.load(path)
        prediction = model.predict(model_input)
        if (len(prediction) != 1 or not str(prediction[0]).strip()
                or str(prediction[0]) not in {str(label) for label in model.classes_}):
            raise AssertionError(f"Model did not return one valid label: {path.relative_to(ROOT)}")
        if path.name == "calibrated_model.joblib":
            probability = model.predict_proba(model_input)
            if (probability.shape != (1, len(model.classes_))
                    or not np.isfinite(probability).all()
                    or not np.isclose(probability.sum(), 1.0)):
                raise AssertionError("Production calibrated model returned invalid probabilities")


def main():
    required = [
        P1 / name for name in (
            "contextual_benchmark.csv", "ml_benchmark.csv", "dl_benchmark.csv",
            "ablation_results.csv", "group_split_predictions.csv", "unseen_question_predictions.csv",
            "unseen_question_benchmark.csv", "confusion_matrices.csv", "per_class_evaluation.csv",
            "experiment_config.json", "dataset_audit.json", "research_dataset_audit.json",
            "dataset_taxonomy_audit.md", "validation_selected_sklearn_candidate.joblib",
            "../calibrated_model.joblib",
        )
    ] + [CTX / name for name in (
        "best_contextual_candidate.joblib", "best_test_confusion_matrix.csv",
        "best_test_per_class.csv", "ml_benchmark.csv", "dl_benchmark.csv",
        "unseen_question_benchmark.csv", "run_metadata.json", "dl_run_metadata.json",
    )]
    require_files(required)
    for path in (P1 / "experiment_config.json", P1 / "dataset_audit.json",
                 P1 / "research_dataset_audit.json", CTX / "run_metadata.json",
                 CTX / "dl_run_metadata.json"):
        json.loads(path.read_text(encoding="utf-8"))
    research = json.loads((P1 / "research_dataset_audit.json").read_text(encoding="utf-8"))
    if not research["all_synthetic"] or not research["all_pending_review"] or research["used_in_active_model_data"]:
        raise AssertionError("Research data audit does not confirm synthetic pending-review data remained excluded")
    verify_primary_predictions()
    verify_contextual_script_artifacts()
    verify_models()
    print(f"Verified {len(required)} required artifacts; production and both sklearn research models loaded and predicted.")
    print("Primary and unseen-question metrics/confusion matrices match saved predictions.")


if __name__ == "__main__":
    main()
