"""
train_ml.py  -  Benchmark of classical ML models for misconception diagnosis.
Input features: student_answer text only (TF-IDF word 1-2gram + char 3-5gram).
Two evaluations:
  A) Group split: val/test contain answers (and all their augmented variants) never seen in train.
  B) Unseen-question: train on question 1 of each concept, test on question 2 (and vice versa).
     This is the realistic one, because in production the student sees NEW questions.
Outputs -> results/
"""
import os, json, joblib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from common import features
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix, ConfusionMatrixDisplay

os.makedirs("results", exist_ok=True)
df = pd.read_csv("data/misconceptions.csv")
labels = sorted(df.label.unique())
SEED = 42




def models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=2000, C=10, class_weight="balanced"),
        "LinearSVC": LinearSVC(C=1.0, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1),
        "DecisionTree": DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
    }


def evaluate(pipe, X, y):
    p = pipe.predict(X)
    return dict(
        accuracy=accuracy_score(y, p),
        macro_f1=f1_score(y, p, average="macro"),
        per_class_recall=dict(zip(labels, recall_score(y, p, labels=labels, average=None, zero_division=0))),
        pred=p,
    )


# ---------- A) group-aware 60/20/20 split ----------
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = [te for _, te in sgkf.split(df, df.label, groups=df.base_id)]
test_idx, val_idx = folds[0], folds[1]
train_idx = np.concatenate(folds[2:])
tr, va, te = df.iloc[train_idx], df.iloc[val_idx], df.iloc[test_idx]
assert not set(tr.base_id) & set(te.base_id) and not set(tr.base_id) & set(va.base_id)
print(f"train={len(tr)} val={len(va)} test={len(te)}")

rows, fitted = [], {}
for name, clf in models().items():
    pipe = Pipeline([("feat", features()), ("clf", clf)]).fit(tr.student_answer, tr.label)
    v, t = evaluate(pipe, va.student_answer, va.label), evaluate(pipe, te.student_answer, te.label)
    fitted[name] = (pipe, t)
    rows.append(dict(model=name, val_macro_f1=v["macro_f1"], test_accuracy=t["accuracy"], test_macro_f1=t["macro_f1"]))

# ---------- B) unseen-question evaluation ----------
df["qnum"] = df.question_id.str[-2:]  # q1 / q2
for r in rows:
    accs, f1s = [], []
    for a, b in (("q1", "q2"), ("q2", "q1")):
        trn, tst = df[df.qnum == a], df[df.qnum == b]
        pipe = Pipeline([("feat", features()), ("clf", models()[r["model"]])]).fit(trn.student_answer, trn.label)
        m = evaluate(pipe, tst.student_answer, tst.label)
        accs.append(m["accuracy"]); f1s.append(m["macro_f1"])
    r["unseenQ_accuracy"], r["unseenQ_macro_f1"] = np.mean(accs), np.mean(f1s)

res = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False).round(3)
res.to_csv("results/ml_benchmark.csv", index=False)
print(res.to_string(index=False))

best = res.iloc[0].model  # chosen on VALIDATION macro-F1, never on test
pipe, t = fitted[best]
print(f"\nBest (by val macro-F1): {best}")
print("Per-class recall on test:")
print(pd.Series(t["per_class_recall"]).round(2).to_string())

# confusion matrix
cm = confusion_matrix(te.label, t["pred"], labels=labels)
fig, ax = plt.subplots(figsize=(9, 8))
ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, xticks_rotation=60, colorbar=False)
ax.set_title(f"Confusion matrix - {best} (test)")
plt.tight_layout(); plt.savefig("results/confusion_matrix.png", dpi=130)

# fit best on train+val and save the artifact (this is what goes to S3 / SageMaker)
trv = pd.concat([tr, va])
final = Pipeline([("feat", features()), ("clf", models()[best])]).fit(trv.student_answer, trv.label)
joblib.dump(final, "results/diagnostic_model.joblib")
json.dump(labels, open("results/labels.json", "w"))
print("saved results/diagnostic_model.joblib")
