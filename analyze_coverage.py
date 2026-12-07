"""
analyze_coverage.py - why do some classes get low automatic coverage?
Uses TRAIN statistics and VALIDATION predictions only (nothing here is tuned on test).
Prints: A) data volume per class, B) confidence behaviour on validation (under-confident vs wrong-top),
        C) lexical overlap with other classes, D) calibration variants (validation ECE / log-loss).
"""
import json
import numpy as np, pandas as pd
from collections import Counter
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import log_loss
from decision_layer import (BASE, CORRECT, REVIEW, get_splits, fit_calibrated, decide, reliability_table,
                            inner_group_folds, _svc_pipe)

df, tr, va, te = get_splits()
cal = fit_calibrated(tr)
classes = list(cal.classes_)
cfg = json.load(open(BASE / "results" / "threshold.json"))
tau = cfg["tau"]
Pv = cal.predict_proba(va.student_answer)
pred, conf, dec = decide(Pv, classes, tau)
yv = va.label.values
idx = {c: i for i, c in enumerate(classes)}

# ---------------- A) data volume
A = pd.DataFrame([dict(
    cls=c,
    train_rows=int((tr.label == c).sum()),
    train_unique_answers=int(tr[tr.label == c].base_id.nunique()),
    train_questions=int(tr[tr.label == c].question_id.nunique()),
    train_generated_reviewed=int(((tr.label == c) & (tr.source == "generated_reviewed")).sum()),
    val_n=int((va.label == c).sum()), test_n=int((te.label == c).sum())) for c in classes])
print("A) Training data per class"); print(A.to_string(index=False))

# ---------------- B) confidence behaviour on validation
rows = []
for c in classes:
    m = yv == c
    p_true = Pv[m, idx[c]]
    rev = m & (dec == REVIEW)
    top_ok_rev = int((pred[rev] == c).sum())            # reviewed although the top class was right  -> under-confidence
    wrong_top = Counter(pred[rev & (pred != c)])         # reviewed because the top class was another class
    rows.append(dict(cls=c, n=int(m.sum()), top1_correct=(pred[m] == c).mean(), mean_p_true=p_true.mean(),
                     mean_top_conf=conf[m].mean(), review_rate=(dec[m] == REVIEW).mean(),
                     review_but_top_was_right=top_ok_rev, review_top_was_other=int(rev.sum()) - top_ok_rev,
                     main_rival=(wrong_top.most_common(1)[0][0] if wrong_top else "-")))
B = pd.DataFrame(rows)
print(f"\nB) Validation confidence behaviour (global tau={tau})"); print(B.round(2).to_string(index=False))

# ---------------- C) lexical overlap: nearest other class in TF-IDF space (train answers)
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(tr.student_answer)
Xtr, Xva = vec.transform(tr.student_answer), vec.transform(va.student_answer)
S = (Xva @ Xtr.T).toarray()
ytr = tr.label.values
def class_sim(c, k=3):  # mean of the k highest similarities to train answers of class c
    cols = np.where(ytr == c)[0]
    return np.sort(S[:, cols], axis=1)[:, -k:].mean(1)
sim = np.column_stack([class_sim(c) for c in classes])
rows = []
for c in classes:
    m = yv == c
    own = sim[m, idx[c]]
    other = np.delete(sim[m], idx[c], axis=1)
    rival = [classes[j] for j in np.delete(np.arange(len(classes)), idx[c])]
    rows.append(dict(cls=c, own_class_sim=own.mean(), best_other_sim=other.max(1).mean(),
                     margin=(own - other.max(1)).mean(),
                     share_closer_to_other=(own < other.max(1)).mean(),
                     nearest_other_class=Counter(rival[j] for j in other.argmax(1)).most_common(1)[0][0]))
C = pd.DataFrame(rows)
print("\nC) Lexical overlap on validation (TF-IDF cosine, mean of top-3 neighbours per class)"); print(C.round(2).to_string(index=False))

pd.concat([A.set_index("cls"), B.set_index("cls").drop(columns="n"), C.set_index("cls")], axis=1).to_csv(BASE / "results" / "coverage_diagnosis_val.csv")

# ---------------- D) calibration variants (validation only)
def variant(name, **kw):
    m = CalibratedClassifierCV(_svc_pipe(), **kw).fit(tr.student_answer, tr.label)
    P = m.predict_proba(va.student_answer)
    _, e = reliability_table(P, va.label, classes)
    return dict(variant=name, ece=e, log_loss=log_loss(va.label, P, labels=classes), top1_acc=(np.asarray(classes)[P.argmax(1)] == yv).mean())
folds3, folds5 = inner_group_folds(tr, 3), inner_group_folds(tr, 5)
D = pd.DataFrame([
    variant("sigmoid cv3 ensemble (previous)", method="sigmoid", cv=folds3),
    variant("sigmoid cv3 refit-on-all (CURRENT)", method="sigmoid", cv=folds3, ensemble=False),
    variant("sigmoid cv5 ensemble", method="sigmoid", cv=folds5),
    variant("sigmoid cv5 refit-on-all", method="sigmoid", cv=folds5, ensemble=False),
    variant("isotonic cv5 refit-on-all", method="isotonic", cv=folds5, ensemble=False),
])
print("\nD) Calibration variants (validation)"); print(D.round(3).to_string(index=False))
D.to_csv(BASE / "results" / "calibration_variants_val.csv", index=False)
