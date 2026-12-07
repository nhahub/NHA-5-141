"""Reproducible paired answer-only/context ablation benchmark.

All compared candidates use identical group-aware train/validation/test indices.
Validation selects candidate models; the held-out test is reported once. The
separate q1<->q2 transfer experiment asserts question and base_id disjointness.
Outputs are isolated under results/priority1/ and never overwrite production.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from common import features
from context_features import contextual_inputs

BASE = Path(__file__).resolve().parent
OUT = BASE / "results" / "priority1"
SEED = 42
SPLIT_NAMES = ("answer_only", "question_answer", "concept_answer", "question_concept_answer")
FEATURES = {
    "answer_only": (False, False),
    "question_answer": (True, False),
    "concept_answer": (False, True),
    "question_concept_answer": (True, True),
}


def _models():
    return {
        "LinearSVC": LinearSVC(C=1.0, class_weight="balanced"),
        "LogisticRegression": LogisticRegression(max_iter=2000, C=10, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1
        ),
    }


def _score(y, pred, classes):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, labels=classes, average="macro", zero_division=0
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y, pred, labels=classes, average="weighted", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "weighted_f1": float(weighted_f1),
    }


def _model_complexity(estimator):
    if hasattr(estimator, "coef_"):
        return int(estimator.coef_.size + estimator.intercept_.size), "linear_parameters"
    if hasattr(estimator, "estimators_"):
        return int(sum(tree.tree_.node_count for tree in estimator.estimators_)), "tree_nodes"
    if hasattr(estimator, "count_params"):
        return int(estimator.count_params()), "neural_parameters"
    return None, "not_available"


def _rows_text(frame, include_question, include_concept):
    if not include_question and not include_concept:
        return frame.student_answer.astype(str).to_numpy()
    return np.asarray(contextual_inputs(
        frame, include_question=include_question, include_concept=include_concept
    ), dtype=str)


def _make_dl(kind, vocab, maxlen, embedding, num_classes):
    import tensorflow as tf

    inputs = tf.keras.Input(shape=(maxlen,), dtype="int64")
    x = tf.keras.layers.Embedding(vocab, embedding, mask_zero=(kind == "BiLSTM"))(inputs)
    if kind == "CNN":
        x = tf.keras.layers.Conv1D(128, 3, activation="relu")(x)
        x = tf.keras.layers.GlobalMaxPooling1D()(x)
    else:
        x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64))(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def _fit_dl(kind, texts, y, train_idx, val_idx, test_idx, classes, seed):
    import tensorflow as tf
    from sklearn.utils.class_weight import compute_class_weight

    vocab, maxlen, embedding = 5000, 96, 64
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    started = time.perf_counter()
    vectorizer = tf.keras.layers.TextVectorization(max_tokens=vocab, output_sequence_length=maxlen)
    vectorizer.adapt(texts[train_idx])
    x_train = vectorizer(texts[train_idx]).numpy()
    x_val = vectorizer(texts[val_idx]).numpy()
    x_test = vectorizer(texts[test_idx]).numpy()
    weights = compute_class_weight("balanced", classes=np.arange(len(classes)), y=y[train_idx])
    model = _make_dl(kind, vocab, maxlen, embedding, len(classes))
    model.fit(
        x_train, y[train_idx], validation_data=(x_val, y[val_idx]), epochs=60,
        batch_size=32, class_weight=dict(enumerate(weights)),
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)],
        verbose=0,
    )
    elapsed = time.perf_counter() - started
    val_pred = model.predict(x_val, verbose=0).argmax(axis=1)
    test_pred = model.predict(x_test, verbose=0).argmax(axis=1)
    return model, val_pred, test_pred, elapsed


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data_path = BASE / "data" / "misconceptions.csv"
    df = pd.read_csv(data_path, keep_default_na=False)
    required = {"base_id", "concept", "question_id", "question", "student_answer", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Active dataset is missing fields: {sorted(missing)}")
    if df[list(required)].astype(str).apply(lambda col: col.str.strip().eq("")).any().any():
        raise ValueError("Benchmark input contains missing/empty required fields")

    labels = sorted(df.label.astype(str).unique())
    label_to_id = {label: i for i, label in enumerate(labels)}
    y = df.label.map(label_to_id).to_numpy(dtype=np.int64)
    groups = df.base_id.astype(str).to_numpy()
    split = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    folds = [test for _, test in split.split(df, y, groups)]
    test_idx, val_idx = folds[0], folds[1]
    train_idx = np.concatenate(folds[2:])
    for name, left, right in (("train/validation", train_idx, val_idx),
                              ("train/test", train_idx, test_idx),
                              ("validation/test", val_idx, test_idx)):
        overlap = set(groups[left]) & set(groups[right])
        if overlap:
            raise AssertionError(f"base_id leakage in {name}: {len(overlap)} groups")
    split_summary = {
        "seed": SEED, "dataset": str(data_path.relative_to(BASE)), "rows": len(df),
        "classes": labels, "train_rows": len(train_idx), "validation_rows": len(val_idx),
        "test_rows": len(test_idx), "split_unit": "base_id", "fold_indices": "StratifiedGroupKFold(5)",
        "selection_metric": "validation_macro_f1", "test_used_for_selection": False,
        "features": list(SPLIT_NAMES),
    }
    (OUT / "experiment_config.json").write_text(json.dumps(split_summary, indent=2), encoding="utf-8")

    records, class_rows, cm_rows, prediction_rows = [], [], [], []
    fitted = {}
    start_all = time.perf_counter()
    for feature_name, (use_question, use_concept) in FEATURES.items():
        texts = _rows_text(df, use_question, use_concept)
        # Each sklearn Pipeline fits its own TF-IDF vocabulary on train rows only.
        for model_name, estimator in _models().items():
            pipe = Pipeline([("feat", features()), ("clf", estimator)])
            started = time.perf_counter()
            pipe.fit(texts[train_idx], y[train_idx])
            fit_seconds = time.perf_counter() - started
            val_pred = pipe.predict(texts[val_idx])
            test_pred = pipe.predict(texts[test_idx])
            train_metrics = _score(y[val_idx], val_pred, np.arange(len(labels)))
            test_metrics = _score(y[test_idx], test_pred, np.arange(len(labels)))
            complexity, complexity_unit = _model_complexity(pipe.named_steps["clf"])
            key = (model_name, feature_name)
            fitted[key] = pipe
            records.append({
                "model": model_name, "features": feature_name,
                **{f"validation_{k}": v for k, v in train_metrics.items()},
                **{f"test_{k}": v for k, v in test_metrics.items()},
                "training_time_seconds": fit_seconds,
                "model_complexity": complexity, "complexity_unit": complexity_unit,
            })
            for split_name, idx, pred in (("validation", val_idx, val_pred), ("group_test", test_idx, test_pred)):
                for label_i, (precision, recall, f1, support) in enumerate(zip(
                    *precision_recall_fscore_support(y[idx], pred, labels=np.arange(len(labels)), zero_division=0)
                )):
                    class_rows.append({"model": model_name, "features": feature_name, "split": split_name,
                                       "label": labels[label_i], "precision": float(precision),
                                       "recall": float(recall), "f1": float(f1), "support": int(support)})
                cm = confusion_matrix(y[idx], pred, labels=np.arange(len(labels)))
                for i, true_label in enumerate(labels):
                    for j, predicted_label in enumerate(labels):
                        cm_rows.append({"model": model_name, "features": feature_name, "split": split_name,
                                        "true_label": true_label, "predicted_label": predicted_label,
                                        "count": int(cm[i, j])})
                prediction_rows.extend({"model": model_name, "features": feature_name, "split": split_name,
                                        "row_index": int(row_i), "base_id": str(groups[row_i]),
                                        "question_id": str(df.question_id.iloc[row_i]),
                                        "true_label": labels[y[row_i]], "predicted_label": labels[p]}
                                       for row_i, p in zip(idx, pred))

    # CNN and BiLSTM use the same split and train-only vocabulary adaptation.
    import tensorflow as tf
    for feature_name, (use_question, use_concept) in FEATURES.items():
        texts = _rows_text(df, use_question, use_concept)
        for model_name in ("CNN", "BiLSTM"):
            numeric_y = y.copy()
            model, val_pred, test_pred, fit_seconds = _fit_dl(
                model_name, texts, numeric_y, train_idx, val_idx, test_idx, labels, SEED
            )
            validation_metrics = _score(y[val_idx], val_pred, np.arange(len(labels)))
            test_metrics = _score(y[test_idx], test_pred, np.arange(len(labels)))
            records.append({
                "model": model_name, "features": feature_name,
                **{f"validation_{k}": v for k, v in validation_metrics.items()},
                **{f"test_{k}": v for k, v in test_metrics.items()},
                "training_time_seconds": fit_seconds,
                "model_complexity": _model_complexity(model)[0], "complexity_unit": "neural_parameters",
            })
            for split_name, idx, pred in (("validation", val_idx, val_pred), ("group_test", test_idx, test_pred)):
                per_class = precision_recall_fscore_support(y[idx], pred, labels=np.arange(len(labels)), zero_division=0)
                for label_i, (precision, recall, f1, support) in enumerate(zip(*per_class)):
                    class_rows.append({"model": model_name, "features": feature_name, "split": split_name,
                                       "label": labels[label_i], "precision": float(precision),
                                       "recall": float(recall), "f1": float(f1), "support": int(support)})
                cm = confusion_matrix(y[idx], pred, labels=np.arange(len(labels)))
                for i, true_label in enumerate(labels):
                    for j, predicted_label in enumerate(labels):
                        cm_rows.append({"model": model_name, "features": feature_name, "split": split_name,
                                        "true_label": true_label, "predicted_label": predicted_label,
                                        "count": int(cm[i, j])})
                prediction_rows.extend({"model": model_name, "features": feature_name, "split": split_name,
                                        "row_index": int(row_i), "base_id": str(groups[row_i]),
                                        "question_id": str(df.question_id.iloc[row_i]),
                                        "true_label": labels[y[row_i]], "predicted_label": labels[p]}
                                       for row_i, p in zip(idx, pred))
            del model
            tf.keras.backend.clear_session()

    # Independent q1 -> q2 and q2 -> q1 transfer. Assert both question and group separation;
    # exact duplicate student answers across sides are also rejected before scoring.
    q_suffix = df.question_id.astype(str).str.extract(r"(_q[12])$")[0]
    if q_suffix.isna().any() or set(q_suffix.unique()) != {"_q1", "_q2"}:
        raise ValueError("Unseen-question evaluation requires question IDs ending in _q1/_q2")
    unseen_prediction_rows = []
    for source_suffix, target_suffix in (("_q1", "_q2"), ("_q2", "_q1")):
        tr = np.flatnonzero(q_suffix.eq(source_suffix).to_numpy())
        te = np.flatnonzero(q_suffix.eq(target_suffix).to_numpy())
        if set(df.question_id.iloc[tr]) & set(df.question_id.iloc[te]):
            raise AssertionError("Unseen-question split contains overlapping question IDs")
        if set(groups[tr]) & set(groups[te]):
            raise AssertionError("Unseen-question split contains overlapping base_id groups")
        answer_groups = df.student_answer.astype(str)
        if set(answer_groups.iloc[tr]) & set(answer_groups.iloc[te]):
            raise AssertionError("Unseen-question split contains exact student-answer duplicates")

        inner = StratifiedGroupKFold(4, shuffle=True, random_state=SEED)
        inner_folds = list(inner.split(df.iloc[tr], y[tr], groups[tr]))
        va_local = inner_folds[0][1]
        train_local = np.concatenate([fold[1] for fold in inner_folds[1:]])
        tr_groups = groups[tr]
        if set(tr_groups[train_local]) & set(tr_groups[va_local]):
            raise AssertionError("Unseen-question training/validation groups overlap")
        for feature_name, (use_question, use_concept) in FEATURES.items():
            texts = _rows_text(df, use_question, use_concept)
            for model_name, estimator in _models().items():
                pipe = Pipeline([("feat", features()), ("clf", estimator)])
                started = time.perf_counter()
                pipe.fit(texts[tr[train_local]], y[tr[train_local]])
                elapsed = time.perf_counter() - started
                pred = pipe.predict(texts[te])
                score = _score(y[te], pred, np.arange(len(labels)))
                unseen_split = f"unseen_question_{source_suffix}_to_{target_suffix}"
                per_class = precision_recall_fscore_support(y[te], pred, labels=np.arange(len(labels)), zero_division=0)
                for label_i, (precision, recall, f1, support) in enumerate(zip(*per_class)):
                    class_rows.append({"model": model_name, "features": feature_name, "split": unseen_split,
                                       "label": labels[label_i], "precision": float(precision),
                                       "recall": float(recall), "f1": float(f1), "support": int(support)})
                cm = confusion_matrix(y[te], pred, labels=np.arange(len(labels)))
                for i, true_label in enumerate(labels):
                    for j, predicted_label in enumerate(labels):
                        cm_rows.append({"model": model_name, "features": feature_name, "split": unseen_split,
                                        "true_label": true_label, "predicted_label": predicted_label,
                                        "count": int(cm[i, j])})
                records.append({"model": model_name, "features": feature_name,
                                "generalization": unseen_split,
                                **{f"unseen_{k}": v for k, v in score.items()},
                                "unseen_training_time_seconds": elapsed,
                                "unseen_train_rows": len(train_local), "unseen_test_rows": len(te)})
                unseen_prediction_rows.extend({"model": model_name, "features": feature_name,
                                              "direction": f"{source_suffix}_to_{target_suffix}",
                                              "row_index": int(row_i), "base_id": str(groups[row_i]),
                                              "question_id": str(df.question_id.iloc[row_i]),
                                              "true_label": labels[y[row_i]], "predicted_label": labels[p]}
                                             for row_i, p in zip(te, pred))

            # Deep learners: vocabulary is adapted on the inner question-training groups only.
            for model_name in ("CNN", "BiLSTM"):
                model, _, pred, elapsed = _fit_dl(
                    model_name, texts, y, tr[train_local], tr[va_local], te, labels,
                    SEED + (1 if source_suffix == "_q1" else 2),
                )
                score = _score(y[te], pred, np.arange(len(labels)))
                unseen_split = f"unseen_question_{source_suffix}_to_{target_suffix}"
                per_class = precision_recall_fscore_support(y[te], pred, labels=np.arange(len(labels)), zero_division=0)
                for label_i, (precision, recall, f1, support) in enumerate(zip(*per_class)):
                    class_rows.append({"model": model_name, "features": feature_name, "split": unseen_split,
                                       "label": labels[label_i], "precision": float(precision),
                                       "recall": float(recall), "f1": float(f1), "support": int(support)})
                cm = confusion_matrix(y[te], pred, labels=np.arange(len(labels)))
                for i, true_label in enumerate(labels):
                    for j, predicted_label in enumerate(labels):
                        cm_rows.append({"model": model_name, "features": feature_name, "split": unseen_split,
                                        "true_label": true_label, "predicted_label": predicted_label,
                                        "count": int(cm[i, j])})
                records.append({"model": model_name, "features": feature_name,
                                "generalization": unseen_split,
                                **{f"unseen_{k}": v for k, v in score.items()},
                                "unseen_training_time_seconds": elapsed,
                                "unseen_train_rows": len(train_local), "unseen_test_rows": len(te)})
                unseen_prediction_rows.extend({"model": model_name, "features": feature_name,
                                              "direction": f"{source_suffix}_to_{target_suffix}",
                                              "row_index": int(row_i), "base_id": str(groups[row_i]),
                                              "question_id": str(df.question_id.iloc[row_i]),
                                              "true_label": labels[y[row_i]], "predicted_label": labels[p]}
                                             for row_i, p in zip(te, pred))
                del model
                tf.keras.backend.clear_session()

    result = pd.DataFrame(records)
    group_results = result[result.get("validation_macro_f1").notna()].copy()
    # Select only among standard group-aware candidates using validation macro-F1.
    chosen = group_results.sort_values("validation_macro_f1", ascending=False).iloc[0]
    chosen_key = (chosen.model, chosen.features)
    if chosen_key in fitted:
        joblib.dump(fitted[chosen_key], OUT / "validation_selected_sklearn_candidate.joblib")
        artifact_type = "sklearn_pipeline"
    else:
        artifact_type = "deep_learning_weights_not_promoted"
    result.to_csv(OUT / "contextual_benchmark.csv", index=False)
    group_results[group_results.model.isin(["LinearSVC", "LogisticRegression", "RandomForest"])].to_csv(
        OUT / "ml_benchmark.csv", index=False
    )
    group_results[group_results.model.isin(["CNN", "BiLSTM"])].to_csv(OUT / "dl_benchmark.csv", index=False)
    class_report = pd.DataFrame(class_rows)
    class_report.to_csv(OUT / "per_class_evaluation.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(OUT / "confusion_matrices.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(OUT / "group_split_predictions.csv", index=False)
    pd.DataFrame(unseen_prediction_rows).to_csv(OUT / "unseen_question_predictions.csv", index=False)

    # Paired group bootstrap CIs for test macro-F1 deltas. Resample whole base_id
    # groups to preserve within-response augmentation dependence.
    test_predictions = pd.DataFrame(prediction_rows)
    test_predictions = test_predictions[test_predictions.split.eq("group_test")]
    rng = np.random.default_rng(SEED)
    bootstrap_rows = []

    def paired_group_ci(left, right, comparison):
        left = left.set_index("row_index").sort_index()
        right = right.set_index("row_index").sort_index()
        if not left.index.equals(right.index):
            raise AssertionError(f"paired test rows differ for {comparison}")
        group_map = left.base_id.groupby(left.base_id).apply(lambda s: list(s.index)).to_dict()
        group_ids = np.asarray(list(group_map))
        truth = left.true_label.to_numpy()
        labels_order = labels
        y_true_full = np.asarray([label_to_id[x] for x in truth])
        left_pred_full = np.asarray([label_to_id[x] for x in left.predicted_label])
        right_pred_full = np.asarray([label_to_id[x] for x in right.predicted_label])
        row_pos = {row_id: pos for pos, row_id in enumerate(left.index)}
        deltas = []
        for _ in range(1000):
            sampled_groups = rng.choice(group_ids, size=len(group_ids), replace=True)
            positions = [row_pos[row_id] for group_id in sampled_groups for row_id in group_map[group_id]]
            deltas.append(
                f1_score(y_true_full[positions], right_pred_full[positions], labels=np.arange(len(labels_order)), average="macro", zero_division=0)
                - f1_score(y_true_full[positions], left_pred_full[positions], labels=np.arange(len(labels_order)), average="macro", zero_division=0)
            )
        observed = f1_score(y_true_full, right_pred_full, labels=np.arange(len(labels_order)), average="macro", zero_division=0) - f1_score(
            y_true_full, left_pred_full, labels=np.arange(len(labels_order)), average="macro", zero_division=0
        )
        bootstrap_rows.append({"comparison": comparison, "metric": "test_macro_f1_delta", "observed_delta": observed,
                               "ci_2_5": float(np.percentile(deltas, 2.5)), "ci_97_5": float(np.percentile(deltas, 97.5)),
                               "bootstrap_resamples": 1000, "resampling_unit": "base_id"})

    for model_name in ("LinearSVC", "LogisticRegression", "RandomForest", "CNN", "BiLSTM"):
        base = test_predictions[(test_predictions.model == model_name) & (test_predictions.features == "answer_only")]
        for feature_name in SPLIT_NAMES[1:]:
            candidate = test_predictions[(test_predictions.model == model_name) & (test_predictions.features == feature_name)]
            paired_group_ci(base, candidate, f"{model_name}:{feature_name}-answer_only")
    selected_row = result[result.get("validation_macro_f1").notna()].sort_values("validation_macro_f1", ascending=False).iloc[0]
    baseline_svc = test_predictions[(test_predictions.model == "LinearSVC") & (test_predictions.features == "answer_only")]
    selected_predictions = test_predictions[(test_predictions.model == selected_row.model) & (test_predictions.features == selected_row.features)]
    if (selected_row.model, selected_row.features) != ("LinearSVC", "answer_only"):
        paired_group_ci(baseline_svc, selected_predictions, f"validation_selected:{selected_row.model}+{selected_row.features}-LinearSVC_answer_only")
    pd.DataFrame(bootstrap_rows).to_csv(OUT / "paired_group_bootstrap_ci.csv", index=False)

    # Paired test-score deltas are descriptive only; validation chooses the model.
    group_results = group_results.set_index(["model", "features"])
    ablation_rows = []
    for model_name in ("LinearSVC", "LogisticRegression", "RandomForest", "CNN", "BiLSTM"):
        base = group_results.loc[(model_name, "answer_only")]
        for feature_name in SPLIT_NAMES:
            row = group_results.loc[(model_name, feature_name)]
            ablation_rows.append({
                "model": model_name, "features": feature_name,
                "validation_macro_f1": row.validation_macro_f1,
                "test_accuracy": row.test_accuracy, "test_macro_f1": row.test_macro_f1,
                "test_weighted_f1": row.test_weighted_f1,
                "test_macro_f1_delta_vs_answer_only": row.test_macro_f1 - base.test_macro_f1,
                "validation_macro_f1_delta_vs_answer_only": row.validation_macro_f1 - base.validation_macro_f1,
                "selected_by_validation": bool((chosen.model, chosen.features) == (model_name, feature_name)),
            })
    pd.DataFrame(ablation_rows).to_csv(OUT / "ablation_results.csv", index=False)

    unseen = pd.DataFrame(unseen_prediction_rows)
    unseen_scores = []
    for (model_name, feature_name, direction), part in unseen.groupby(["model", "features", "direction"]):
        true_ids = part.true_label.map(label_to_id).to_numpy()
        pred_ids = part.predicted_label.map(label_to_id).to_numpy()
        unseen_scores.append({"model": model_name, "features": feature_name, "direction": direction,
                              **{f"unseen_{k}": v for k, v in _score(true_ids, pred_ids, np.arange(len(labels))).items()},
                              "rows": len(part), "unique_questions": part.question_id.nunique(),
                              "unique_base_ids": part.base_id.nunique()})
    unseen_df = pd.DataFrame(unseen_scores)
    unseen_df.to_csv(OUT / "unseen_question_benchmark.csv", index=False)
    unseen_df.groupby(["model", "features"], as_index=False).agg(
        **{column: (column, "mean") for column in (
            "unseen_accuracy", "unseen_macro_precision", "unseen_macro_recall",
            "unseen_macro_f1", "unseen_weighted_f1",
        )},
        directions=("direction", "nunique"), rows=("rows", "sum"),
    ).to_csv(OUT / "unseen_question_summary.csv", index=False)
    config = json.loads((OUT / "experiment_config.json").read_text(encoding="utf-8"))
    config.update({"elapsed_total_seconds": time.perf_counter() - start_all,
                   "selected_candidate": {"model": str(chosen.model), "features": str(chosen.features),
                                          "validation_macro_f1": float(chosen.validation_macro_f1),
                                          "artifact_type": artifact_type},
                   "unseen_question_exact_answer_overlap": 0,
                   "bootstrap": {"resamples": 1000, "unit": "base_id", "interval": "percentile 95% paired macro-F1 difference"},
                   "production_model_replaced": False})
    (OUT / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(group_results.reset_index()[["model", "features", "validation_macro_f1", "test_accuracy",
                                      "test_macro_f1", "test_weighted_f1", "training_time_seconds"]]
          .sort_values(["model", "features"]).to_string(index=False))
    print(f"Selected by validation only: {chosen.model} + {chosen.features}")
    print(f"Artifacts: {OUT}")


if __name__ == "__main__":
    main()
