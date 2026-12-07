"""
decision_layer.py
Confidence-based decision layer for the diagnostic model (LinearSVC kept as the base model).

Decisions (needs_review is NEVER mapped to correct):
  accept_correct     : calibrated P(top class) >= tau and top class == "correct"
  misconception_hint : calibrated P(top class) >= tau (or the class-specific tau) and top class is a misconception
  needs_review       : otherwise. No diagnosis is shown to the student.

Protocol
  * group-aware split by base_id (same as train_ml.py)
  * calibration: CalibratedClassifierCV(LinearSVC, sigmoid), TRAIN only, group-aware inner folds
    (asserted: no base_id appears on both sides of any inner fold)
  * global tau and optional class-specific taus are chosen on VALIDATION only
  * TEST is evaluated once per candidate config; baseline = uncalibrated LinearSVC argmax (same test rows)

Macro-F1 note: `macro_f1_auto_all10` is computed on AUTOMATIC predictions only, over the FIXED list of all 10 classes
(a class with zero automatic predictions contributes F1 = 0, it is not hidden).
`macro_f1_strict_all10` additionally counts every needs_review row as a miss.
"""
import json, joblib
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

BASE = Path(__file__).resolve().parent
SEED, CORRECT = 42, "correct"
ACCEPT, HINT, REVIEW = "accept_correct", "misconception_hint", "needs_review"
TAUS = np.round(np.arange(0.40, 0.951, 0.05), 2)
MAX_FP, MAX_FN = 0.05, 0.05   # safety limits: FP<=5% of correct answers, FN<=5% of misconception answers (validation)


# ----------------------------------------------------------------------------- data / models
def get_splits(path=None):
    df = pd.read_csv(path or BASE / "data" / "misconceptions.csv")
    folds = [te for _, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(df, df.label, groups=df.base_id)]
    te, va = df.iloc[folds[0]], df.iloc[folds[1]]
    tr = df.iloc[np.concatenate(folds[2:])].reset_index(drop=True)
    assert not set(tr.base_id) & (set(va.base_id) | set(te.base_id)) and not set(va.base_id) & set(te.base_id)
    return df, tr, va, te


def _svc_pipe():
    from common import features  # lazy: policy/metrics functions import without the training stack
    return Pipeline([("feat", features()), ("clf", LinearSVC(C=1.0, class_weight="balanced"))])


def inner_group_folds(tr, n=3):
    folds = list(StratifiedGroupKFold(n, shuffle=True, random_state=SEED).split(tr, tr.label, groups=tr.base_id))
    for a, b in folds:  # leakage guard
        assert not set(tr.base_id.iloc[a]) & set(tr.base_id.iloc[b]), "calibration folds share base_id (leakage)"
    return folds


def fit_baseline(tr):
    return _svc_pipe().fit(tr.student_answer, tr.label)


def fit_calibrated(tr, ensemble=False):
    """Sigmoid calibration with group-aware inner folds. ensemble=False: the SVC is refit on all TRAIN rows and the
    sigmoid is fitted on out-of-fold decision values (validation ECE 0.108 vs 0.185 for the 3-model ensemble)."""
    return CalibratedClassifierCV(_svc_pipe(), method="sigmoid", cv=inner_group_folds(tr), ensemble=ensemble).fit(tr.student_answer, tr.label)


# ----------------------------------------------------------------------------- decision policy
def decide(proba, classes, tau, class_taus=None):
    classes = np.asarray(classes)
    top = proba.argmax(1)
    pred, conf = classes[top], proba.max(1)
    thr = np.full(len(pred), float(tau))
    for c, t in (class_taus or {}).items():   # class-specific tau applies to the PREDICTED class
        thr[pred == c] = t
    dec = np.where(conf < thr, REVIEW, np.where(pred == CORRECT, ACCEPT, HINT))
    return pred, conf, dec


# ----------------------------------------------------------------------------- metrics
def metrics(y, pred, dec, classes):
    y, pred, dec, classes = np.asarray(y), np.asarray(pred), np.asarray(dec), list(classes)
    auto = dec != REVIEW
    is_c, is_m = y == CORRECT, y != CORRECT
    f1_auto = f1_score(y[auto], pred[auto], labels=classes, average="macro", zero_division=0) if auto.any() else np.nan
    f1_strict = f1_score(y, np.where(auto, pred, REVIEW), labels=classes, average="macro", zero_division=0)
    return dict(
        false_positive=((dec == HINT) & is_c).sum() / max(is_c.sum(), 1),             # correct answer -> misconception
        false_negative=((dec == ACCEPT) & is_m).sum() / max(is_m.sum(), 1),           # misconception -> accepted as correct
        wrong_type=((dec == HINT) & is_m & (pred != y)).sum() / max(is_m.sum(), 1),   # misconception -> other misconception
        review_rate=(~auto).mean(), coverage=auto.mean(),
        auto_error_rate=((pred != y) & auto).sum() / max(auto.sum(), 1),
        macro_f1_auto_all10=f1_auto,
        macro_f1_strict_all10=f1_strict,
        classes_with_zero_auto=sum(not (auto & (y == c)).any() for c in classes),
    )


def per_class(y, pred, dec, classes):
    """One row per class of the FIXED class list (never dropped, even with zero automatic decisions)."""
    y, pred, dec = np.asarray(y), np.asarray(pred), np.asarray(dec)
    auto, rows = dec != REVIEW, []
    for c in classes:
        m = y == c
        n, auto_n = int(m.sum()), int((auto & m).sum())
        pred_c = int((auto & (pred == c)).sum())
        tp = int((auto & (pred == c) & m).sum())
        rows.append(dict(
            cls=c, n=n,
            auto_n=auto_n, auto_pct=auto_n / n if n else np.nan,
            review_n=n - auto_n, review_pct=(n - auto_n) / n if n else np.nan,
            auto_precision=tp / pred_c if pred_c else np.nan,        # NaN = no automatic prediction of this class
            auto_recall=tp / auto_n if auto_n else np.nan,           # recall among automatically decided rows
            recall_strict=tp / n if n else np.nan,                   # review counts as NOT diagnosed
            fp=pred_c - tp,                                          # auto-predicted c but true class differs
            fn=auto_n - tp,                                          # true c, auto-decided as another class
        ))
    return pd.DataFrame(rows)


def confusion_with_review(y, pred, dec, classes):
    y, shown = np.asarray(y), np.where(np.asarray(dec) == REVIEW, REVIEW, np.asarray(pred))
    cols = list(classes) + [REVIEW]
    return pd.DataFrame([[int(((y == r) & (shown == c)).sum()) for c in cols] for r in classes], index=list(classes), columns=cols)


def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.imshow(cm.values, cmap="viridis")
    ax.set_xticks(range(cm.shape[1]), cm.columns, rotation=60, ha="right"); ax.set_yticks(range(cm.shape[0]), cm.index)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm.values[i, j], ha="center", va="center", color="w" if cm.values[i, j] < cm.values.max() * .6 else "k", fontsize=9)
    ax.axvline(cm.shape[1] - 1.5, color="w", lw=2)
    ax.set_xlabel("Decision (last column = needs_review, not a diagnosis)"); ax.set_ylabel("True label"); ax.set_title(title)
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close(fig)


def reliability_table(P, y, classes, bins=10):
    conf, ok = P.max(1), (np.asarray(classes)[P.argmax(1)] == np.asarray(y)).astype(float)
    edges, rows, e = np.linspace(0, 1, bins + 1), [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            rows.append(dict(bin=f"({lo:.1f},{hi:.1f}]", n=int(m.sum()), mean_confidence=conf[m].mean(), accuracy=ok[m].mean()))
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return pd.DataFrame(rows), e


# ----------------------------------------------------------------------------- class-specific thresholds (validation only)
def wilson_lower(successes, n, z=1.96):
    if n == 0:
        return 0.0
    p = successes / n
    return (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def tune_class_taus(Pv, yv, classes, tau, floor=0.40, step=0.05, min_precision_lb=0.90):
    """For each misconception class pick the LOWEST tau_c in [floor, tau) whose automatic predictions of that class
    have a Wilson 95% LOWER bound of precision >= min_precision_lb ON VALIDATION (so 9/9 is NOT enough evidence:
    its lower bound is ~0.70). Never touches the 'correct' class."""
    yv, out, diag = np.asarray(yv), {}, []
    for c in classes:
        if c == CORRECT:
            continue
        chosen, best_lb = None, 0.0
        for t in np.round(np.arange(floor, tau - 1e-9, step), 2):
            pred, conf, dec = decide(Pv, classes, tau, {c: t})
            m = (pred == c) & (dec == HINT)
            n, k = int(m.sum()), int((yv[m] == c).sum())
            lb = wilson_lower(k, n); best_lb = max(best_lb, lb)
            if n and lb >= min_precision_lb:
                chosen = (t, n, k / n, lb); break
        diag.append(dict(cls=c, tau_c=chosen[0] if chosen else None, val_support=chosen[1] if chosen else None,
                         val_precision=chosen[2] if chosen else None, wilson_lb=chosen[3] if chosen else best_lb))
        if chosen and chosen[0] < tau:
            out[c] = chosen[0]
    return out, pd.DataFrame(diag)


def feasible(m):
    return m["false_positive"] <= MAX_FP and m["false_negative"] <= MAX_FN


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    res = BASE / "results"
    df, tr, va, te = get_splits()
    base, cal = fit_baseline(tr), fit_calibrated(tr)
    classes = list(base.classes_)
    assert classes == list(cal.classes_) and len(classes) == 10, classes

    def base_eval(d):  # baseline: argmax, no abstention
        p = base.predict(d.student_answer)
        dec = np.where(p == CORRECT, ACCEPT, HINT)
        return p, dec

    pv_b, dv_b = base_eval(va); pt_b, dt_b = base_eval(te)
    base_val, base_test = metrics(va.label, pv_b, dv_b, classes), metrics(te.label, pt_b, dt_b, classes)
    base_test["accuracy"] = float((pt_b == te.label.values).mean())
    pd.Series(base_test).to_frame("baseline_test").to_csv(res / "baseline_test.csv")

    # calibration quality (validation)
    Pv, Pt = cal.predict_proba(va.student_answer), cal.predict_proba(te.student_answer)
    rel, ece_v = reliability_table(Pv, va.label, classes)
    rel.to_csv(res / "calibration_reliability_val.csv", index=False)
    print(f"Calibration (validation): ECE={ece_v:.3f}  log-loss={log_loss(va.label, Pv, labels=classes):.3f}")
    print(rel.round(3).to_string(index=False))

    # global tau sweep (validation only)
    rows = []
    for t in TAUS:
        pred, conf, dec = decide(Pv, classes, t)
        rows.append(dict(tau=t, **metrics(va.label, pred, dec, classes)))
    sweep = pd.DataFrame(rows); sweep.to_csv(res / "threshold_sweep_validation.csv", index=False)
    print("\nVALIDATION sweep (n=%d)" % len(va)); print(sweep.round(3).to_string(index=False))
    feas = sweep[(sweep.false_positive <= MAX_FP) & (sweep.false_negative <= MAX_FN)]
    if len(feas):
        tau, how = float(feas.sort_values(["coverage", "tau"], ascending=[False, True]).iloc[0].tau), f"max coverage s.t. FP<={MAX_FP:.0%} and FN<={MAX_FN:.0%} (validation)"
    else:
        tau, how = float(sweep.assign(c=sweep.false_positive + sweep.false_negative).sort_values(["c", "tau"]).iloc[0].tau), "no tau met limits; min(FP+FN)"
    print(f"\nGlobal tau = {tau:.2f}  ({how})")

    # class-specific taus (validation only, Wilson-bound evidence rule) + adoption rule
    class_taus, diag = tune_class_taus(Pv, va.label, classes, tau)
    print("\nClass-specific tau candidates (validation):"); print(diag.round(3).to_string(index=False))
    pg, _, dg = decide(Pv, classes, tau)
    mv_global = metrics(va.label, pg, dg, classes)
    adopted, why = {}, "no class-specific taus found"
    if class_taus:
        p_, _, d_ = decide(Pv, classes, tau, class_taus)
        mv_cls = metrics(va.label, p_, d_, classes)
        ok = feasible(mv_cls) and mv_cls["coverage"] > mv_global["coverage"] and mv_cls["auto_error_rate"] <= mv_global["auto_error_rate"]
        why = (f"val: coverage {mv_global['coverage']:.3f}->{mv_cls['coverage']:.3f}, FP {mv_cls['false_positive']:.3f}, "
               f"FN {mv_cls['false_negative']:.3f}, auto_error {mv_global['auto_error_rate']:.3f}->{mv_cls['auto_error_rate']:.3f}")
        adopted = class_taus if ok else {}
        why = ("ADOPTED  " if ok else "REJECTED (violates safety limits, no coverage gain, or higher auto error)  ") + why
    print(f"Class-specific taus: {why}\n  proposed={class_taus}\n  adopted={adopted}")

    # TEST: each candidate config evaluated once (baseline / global tau / class taus if proposed)
    cfgs = {"decision_layer_global_tau": {}}
    if class_taus:
        cfgs["decision_layer_class_tau"] = class_taus
    comp, pcs = {"baseline_test": base_test}, {}
    for name, ct in cfgs.items():
        pred, conf, dec = decide(Pt, classes, tau, ct)
        comp[name] = metrics(te.label, pred, dec, classes); pcs[name] = (pred, dec)
    comp = pd.DataFrame(comp).T.drop(columns=["accuracy"], errors="ignore")
    comp.to_csv(res / "decision_layer_test.csv")
    print(f"\nTEST (n={len(te)}, same rows for every row of this table)"); print(comp.round(3).to_string())

    final = "decision_layer_class_tau" if adopted else "decision_layer_global_tau"
    pred, dec = pcs[final]
    pc = per_class(te.label, pred, dec, classes)
    pc.merge(per_class(te.label, pt_b, dt_b, classes)[["cls", "recall_strict"]].rename(columns={"recall_strict": "baseline_recall"}), on="cls") \
      .to_csv(res / "per_class_report_test.csv", index=False)
    print(f"\nPer-class report (test) for adopted config = {final}"); print(pc.round(2).to_string(index=False))
    if final != "decision_layer_global_tau":
        per_class(te.label, *pcs["decision_layer_global_tau"], classes).to_csv(res / "per_class_report_test_global_tau.csv", index=False)
    cm = confusion_with_review(te.label, pred, dec, classes)
    cm.to_csv(res / "confusion_matrix_decision_layer.csv"); plot_confusion(cm, f"Decision layer on test ({final}, tau={tau:.2f})", res / "confusion_matrix_decision_layer.png")

    joblib.dump(cal, res / "calibrated_model.joblib")
    json.dump(dict(tau=tau, class_taus=adopted, selection_rule=how, class_tau_decision=why, classes=classes), open(res / "threshold.json", "w"), indent=1)
    print("\nsaved: calibrated_model.joblib, threshold.json, per_class_report_test.csv, confusion_matrix_decision_layer.png/csv, baseline_test.csv")
