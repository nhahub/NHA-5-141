"""Question-aware ML benchmark on the active labelled dataset.

Uses question + concept + answer and the same base_id-grouped split as the
answer-only baseline. This is a research candidate only; it does not replace
results/diagnostic_model.joblib or alter the production threshold.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from common import features
from context_features import contextual_inputs
from experiment_utils import unseen_candidate_pipeline

BASE = Path(__file__).resolve().parent
SEED = 42
OUT = BASE / "results" / "contextual"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(BASE / "data" / "misconceptions.csv").fillna("")
required = {"base_id", "concept", "question_id", "question", "student_answer", "label"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Active dataset missing fields: {sorted(missing)}")
X = contextual_inputs(df)
y = df.label.astype(str).to_numpy()
groups = df.base_id.astype(str).to_numpy()
classes = sorted(set(y))

folds = [test for _, test in StratifiedGroupKFold(
    n_splits=5, shuffle=True, random_state=SEED
).split(X, y, groups)]
test_idx, val_idx = folds[0], folds[1]
train_idx = np.concatenate(folds[2:])
assert not set(groups[train_idx]) & set(groups[val_idx])
assert not set(groups[train_idx]) & set(groups[test_idx])
assert not set(groups[val_idx]) & set(groups[test_idx])

models = {
    "LinearSVC_context": LinearSVC(C=1.0, class_weight="balanced"),
    "LogisticRegression_context": LogisticRegression(
        max_iter=2000, C=10, class_weight="balanced"
    ),
    "RandomForest_context": RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1
    ),
}
rows, fitted = [], {}
for name, estimator in models.items():
    pipe = Pipeline([("feat", features()), ("clf", estimator)])
    pipe.fit([X[i] for i in train_idx], y[train_idx])
    pv = pipe.predict([X[i] for i in val_idx])
    pt = pipe.predict([X[i] for i in test_idx])
    rows.append({
        "model": name,
        "validation_accuracy": accuracy_score(y[val_idx], pv),
        "validation_macro_f1": f1_score(y[val_idx], pv, labels=classes, average="macro", zero_division=0),
        "test_accuracy": accuracy_score(y[test_idx], pt),
        "test_macro_f1": f1_score(y[test_idx], pt, labels=classes, average="macro", zero_division=0),
    })
    fitted[name] = (pipe, pt)

results = pd.DataFrame(rows).sort_values("validation_macro_f1", ascending=False)
results.to_csv(OUT / "ml_benchmark.csv", index=False)
best_name = str(results.iloc[0]["model"])
best_pipe, best_pred = fitted[best_name]
cm = pd.DataFrame(
    confusion_matrix(y[test_idx], best_pred, labels=classes),
    index=classes, columns=classes
)
cm.to_csv(OUT / "best_test_confusion_matrix.csv")
p, r, f, support = precision_recall_fscore_support(
    y[test_idx], best_pred, labels=classes, zero_division=0
)
pd.DataFrame({
    "label": classes, "precision": p, "recall": r, "f1": f, "support": support
}).to_csv(OUT / "best_test_per_class.csv", index=False)

# Unseen-question check: train on one question variant and test on its paired variant.
# Keep concept identity intact and use only the question IDs that have q1/q2 counterparts.
qnum = df.question_id.astype(str).str.extract(r"(_q[12])$")[0]
unseen_rows = []
for name, estimator in models.items():
    fold_scores = []
    for train_suffix, test_suffix in (("_q1", "_q2"), ("_q2", "_q1")):
        tr = np.where(qnum.eq(train_suffix).to_numpy())[0]
        te = np.where(qnum.eq(test_suffix).to_numpy())[0]
        if not len(tr) or not len(te):
            continue
        # The same estimators were already fitted for the held-out benchmark.
        # Never refit that object: best_pipe below retains the selected pipeline.
        candidate = unseen_candidate_pipeline(estimator)
        candidate.fit([X[i] for i in tr], y[tr])
        pred = candidate.predict([X[i] for i in te])
        fold_scores.append({
            "accuracy": accuracy_score(y[te], pred),
            "macro_f1": f1_score(y[te], pred, labels=classes, average="macro", zero_division=0),
        })
    unseen_rows.append({
        "model": name,
        "unseen_question_accuracy": float(np.mean([x["accuracy"] for x in fold_scores])) if fold_scores else np.nan,
        "unseen_question_macro_f1": float(np.mean([x["macro_f1"] for x in fold_scores])) if fold_scores else np.nan,
        "directions_evaluated": len(fold_scores),
    })
pd.DataFrame(unseen_rows).to_csv(OUT / "unseen_question_benchmark.csv", index=False)

# Save a research-only candidate. No production promotion or calibration is performed here.
joblib.dump(best_pipe, OUT / "best_contextual_candidate.joblib")
(OUT / "run_metadata.json").write_text(json.dumps({
    "seed": SEED, "rows": len(df), "classes": classes,
    "train_rows": len(train_idx), "validation_rows": len(val_idx), "test_rows": len(test_idx),
    "split_unit": "base_id", "input_fields": ["concept", "question", "student_answer"],
    "selected_by": "validation_macro_f1", "production_model_replaced": False,
    "artifact_integrity_fix": "clone classifier before unseen-question refits",
}, indent=2), encoding="utf-8")
print(results.to_string(index=False))
print(f"Best candidate: {best_name}; artifacts: {OUT}")
