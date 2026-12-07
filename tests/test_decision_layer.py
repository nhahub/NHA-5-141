import json
from pathlib import Path
import numpy as np, pandas as pd, pytest
from adaptive_engine import DecisionEngine, HINTS
from decision_layer import (decide, metrics, per_class, confusion_with_review, get_splits, inner_group_folds,
                            fit_calibrated, MAX_FP, MAX_FN, TAUS, ACCEPT, HINT, REVIEW, CORRECT)
from review_store import SQLiteReviewStore

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
needs_data = pytest.mark.skipif(not (ROOT / "data" / "misconceptions.csv").exists() or not (ROOT / "common.py").exists(),
                                reason="needs data/misconceptions.csv and common.py")
CLASSES = ["backprop_vs_forward", "complexity_vs_generalization", "conv_vs_pool", "correct", "k_effect_knn",
           "learning_rate_gd", "loss_vs_accuracy", "margin_vs_memorization", "pooling_function_confusion",
           "regression_vs_classification"]
TAU = 0.65


class StubModel:
    """predict_proba puts `p` on `top` and spreads the rest evenly."""
    def __init__(self, top, p):
        self.row = np.full(len(CLASSES), (1 - p) / (len(CLASSES) - 1)); self.row[CLASSES.index(top)] = p
    def predict_proba(self, X):
        return np.tile(self.row, (len(X), 1))


def engine(tmp_path, top, p, class_taus=None):
    store = SQLiteReviewStore(tmp_path / "r.db", CLASSES)
    cfg = dict(tau=TAU, class_taus=class_taus or {}, classes=CLASSES)
    return DecisionEngine(model=StubModel(top, p), cfg=cfg, review_store=store), store


# ---------------------------------------------------------------- engine decisions
def test_high_confidence_correct_is_accepted(tmp_path):
    e, store = engine(tmp_path, CORRECT, 0.90)
    r = e.decide("some answer", "q1")
    assert r["decision"] == ACCEPT and r["update_mastery"] is True and not r["queue_for_human"]
    assert store.list_all() == []


def test_high_confidence_misconception_returns_its_hint(tmp_path):
    e, store = engine(tmp_path, "k_effect_knn", 0.90)
    r = e.decide("bigger k is always better", "q1")
    assert r["decision"] == HINT and r["misconception"] == "k_effect_knn" and r["hint"] == HINTS["k_effect_knn"]
    assert r["update_mastery"] is True
    assert store.list_all() == []


@pytest.mark.parametrize("top", [CORRECT, "k_effect_knn"])
def test_low_confidence_returns_needs_review_for_both_correct_and_misconception(tmp_path, top):
    e, store = engine(tmp_path, top, 0.45)
    r = e.decide("unsure answer", "q7")
    assert r["decision"] == REVIEW and r["decision"] != ACCEPT
    assert r["update_mastery"] is False and r["queue_for_human"] is True and "hint" not in r
    assert "not been judged right or wrong" in r["student_message"]


def test_low_confidence_is_persisted_with_all_fields(tmp_path):
    e, store = engine(tmp_path, CORRECT, 0.45)
    r = e.decide("unsure answer", "q7")
    rec = store.get(r["review_id"])
    assert (rec["student_answer"], rec["question_id"], rec["predicted_class"]) == ("unsure answer", "q7", CORRECT)
    assert rec["confidence"] == pytest.approx(0.45) and rec["status"] == "pending" and rec["created_at"]
    assert rec["final_label"] is None                      # NOT silently converted to correct
    # the record outlives the engine / store object
    assert SQLiteReviewStore(tmp_path / "r.db", CLASSES).get(r["review_id"])["status"] == "pending"


def test_human_review_resolves_the_record(tmp_path):
    e, store = engine(tmp_path, "k_effect_knn", 0.45)
    r = e.decide("unsure answer", "q7")
    done = e.apply_review(r["review_id"], "conv_vs_pool", reviewer_id="t1")
    assert done["final_label"] == "conv_vs_pool" and done["status"] == "reviewed"


def test_question_and_teacher_feedback_are_saved_with_review(tmp_path):
    e, store = engine(tmp_path, "k_effect_knn", 0.45)
    r = e.decide("large k is always best", "q_knn", question="How does k affect KNN?")
    assert store.get(r["review_id"])["question"] == "How does k affect KNN?"
    done = e.apply_review(r["review_id"], "correct", reviewer_id="teacher", reviewer_feedback="Your answer is correct.")
    assert done["final_label"] == "correct"
    assert done["reviewer_feedback"] == "Your answer is correct."


def test_optional_hint_provider_does_not_change_the_three_outcome_policy(tmp_path):
    e, _ = engine(tmp_path, "k_effect_knn", 0.90)

    class HintProvider:
        def generate_hint(self, misconception, question, answer, fallback):
            return "Try comparing small and large values of k."

    e.hint_provider = HintProvider()
    result = e.decide("large k is always best", "q_knn", question="How does k affect KNN?")
    assert result["decision"] == HINT
    assert result["predicted"] == "k_effect_knn"
    assert result["hint"] == "Try comparing small and large values of k."


def test_question_id_is_required(tmp_path):
    e, _ = engine(tmp_path, CORRECT, 0.9)
    with pytest.raises(ValueError):
        e.decide("answer", "")


def test_class_specific_tau_only_changes_the_listed_class():
    P = np.vstack([np.eye(10)[CLASSES.index("k_effect_knn")] * 0.5 + 0.05,       # top=k_effect_knn conf .5
                   np.eye(10)[CLASSES.index("conv_vs_pool")] * 0.5 + 0.05,       # top=conv_vs_pool conf .5
                   np.eye(10)[CLASSES.index(CORRECT)] * 0.5 + 0.05])             # top=correct conf .5
    _, _, dec = decide(P, CLASSES, TAU)
    assert list(dec) == [REVIEW, REVIEW, REVIEW]
    _, _, dec = decide(P, CLASSES, TAU, {"k_effect_knn": 0.45})
    assert list(dec) == [HINT, REVIEW, REVIEW]


def test_decide_never_accepts_or_hints_below_tau():
    P = np.random.default_rng(0).dirichlet(np.ones(10) * 0.6, size=5000)
    for tau in TAUS:
        pred, conf, dec = decide(P, CLASSES, tau)
        assert (dec[conf < tau] == REVIEW).all()
        assert ((dec == ACCEPT) <= ((conf >= tau) & (pred == CORRECT))).all()


# ---------------------------------------------------------------- metrics / reports
def _ten_class_arrays(review_class=None):
    y = np.repeat(CLASSES, 2); pred = y.copy()
    dec = np.where(pred == CORRECT, ACCEPT, HINT).astype(object)
    if review_class:
        dec[y == review_class] = REVIEW
    return y, pred, dec


def test_macro_f1_uses_the_fixed_10_classes():
    y, pred, dec = _ten_class_arrays("learning_rate_gd")       # a whole class goes to review
    m = metrics(y, pred, dec, CLASSES)
    assert m["macro_f1_auto_all10"] == pytest.approx(0.9)      # 9 perfect classes + one class with F1=0
    assert m["classes_with_zero_auto"] == 1
    assert m["macro_f1_strict_all10"] == pytest.approx(0.9)
    y, pred, dec = _ten_class_arrays()
    assert metrics(y, pred, dec, CLASSES)["macro_f1_auto_all10"] == pytest.approx(1.0)


def test_per_class_report_lists_all_10_classes_even_with_zero_automatic_predictions():
    y = np.repeat(CLASSES, 3); pred = y.copy(); dec = np.full(len(y), REVIEW, dtype=object)
    rep = per_class(y, pred, dec, CLASSES)
    assert list(rep.cls) == CLASSES and len(rep) == 10
    assert (rep.auto_n == 0).all() and (rep.review_pct == 1.0).all() and (rep.recall_strict == 0).all()
    assert rep.auto_precision.isna().all()                      # shown as NaN, not dropped or filled with 1.0
    assert {"n", "auto_n", "auto_pct", "review_n", "review_pct", "auto_precision", "auto_recall", "recall_strict", "fp", "fn"} <= set(rep.columns)


def test_per_class_counts_fp_fn_and_strict_recall():
    y = np.array(["conv_vs_pool"] * 4 + [CORRECT] * 2)
    pred = np.array(["conv_vs_pool", "conv_vs_pool", CORRECT, "conv_vs_pool", "conv_vs_pool", CORRECT])
    dec = np.array([HINT, HINT, ACCEPT, REVIEW, HINT, ACCEPT], dtype=object)
    r = per_class(y, pred, dec, CLASSES).set_index("cls")
    c = r.loc["conv_vs_pool"]
    assert (c.n, c.auto_n, c.review_n, c.fp, c.fn) == (4, 3, 1, 1, 1)
    assert c.auto_precision == pytest.approx(2 / 3) and c.auto_recall == pytest.approx(2 / 3) and c.recall_strict == pytest.approx(2 / 4)


def test_reviewed_answers_are_not_counted_as_automatically_correct():
    # misconception answers whose top class is "correct" but with low confidence
    P = np.tile(np.eye(10)[CLASSES.index(CORRECT)] * 0.4 + 0.06, (6, 1))
    y = np.array(["conv_vs_pool"] * 3 + ["k_effect_knn"] * 3)
    pred, conf, dec = decide(P, CLASSES, TAU)
    assert (dec == REVIEW).all() and not (dec == ACCEPT).any()
    m = metrics(y, pred, dec, CLASSES)
    assert m["false_negative"] == 0 and m["review_rate"] == 1.0 and m["coverage"] == 0.0
    rep = per_class(y, pred, dec, CLASSES).set_index("cls")
    assert rep.loc[CORRECT, "auto_n"] == 0 and rep.loc[CORRECT, "fp"] == 0
    assert (confusion_with_review(y, pred, dec, CLASSES)[REVIEW].sum()) == 6


# ---------------------------------------------------------------- evaluation methodology (real data / artifacts)
@needs_data
def test_splits_and_calibration_folds_have_no_group_leakage():
    df, tr, va, te = get_splits()
    assert not set(tr.base_id) & set(va.base_id) and not set(tr.base_id) & set(te.base_id) and not set(va.base_id) & set(te.base_id)
    assert len(tr) + len(va) + len(te) == len(df)
    folds = inner_group_folds(tr)                                # asserts internally that no base_id straddles a fold
    assert len(folds) == 3


@needs_data
@pytest.mark.skipif(not (RES / "threshold.json").exists(), reason="run decision_layer.py first")
def test_saved_threshold_is_reproduced_from_validation_only():
    df, tr, va, te = get_splits()
    cal = fit_calibrated(tr)
    classes = list(cal.classes_); assert classes == CLASSES
    Pv = cal.predict_proba(va.student_answer)
    rows = []
    for t in TAUS:
        pred, conf, dec = decide(Pv, classes, t); rows.append(dict(tau=t, **metrics(va.label, pred, dec, classes)))
    sw = pd.DataFrame(rows)
    ok = sw[(sw.false_positive <= MAX_FP) & (sw.false_negative <= MAX_FN)]
    expected = float(ok.sort_values(["coverage", "tau"], ascending=[False, True]).iloc[0].tau)
    assert json.load(open(RES / "threshold.json"))["tau"] == pytest.approx(expected)


@needs_data
@pytest.mark.skipif(not (RES / "calibrated_model.joblib").exists(), reason="run decision_layer.py first")
def test_real_model_policy_is_consistent_and_every_review_is_persisted(tmp_path):
    cfg = json.load(open(RES / "threshold.json"))
    store = SQLiteReviewStore(tmp_path / "r.db", cfg["classes"])
    e = DecisionEngine(review_store=store)
    _, _, va, _ = get_splits()
    n_review, seen_accept, seen_hint = 0, False, False
    for i, row in va.head(60).iterrows():
        r = e.decide(row.student_answer, row.question_id)
        thr = e.class_taus.get(r["predicted"], e.tau)
        if abs(r["confidence"] - thr) > 2e-3:               # confidence is rounded to 3 decimals in the response
            assert (r["decision"] == REVIEW) == (r["confidence"] < thr)
        if r["decision"] == REVIEW:
            n_review += 1; assert store.get(r["review_id"])["final_label"] is None
        seen_accept |= r["decision"] == ACCEPT
        if r["decision"] == HINT:
            seen_hint = True; assert r["hint"] == HINTS[r["predicted"]]
    assert len(store.list_all()) == n_review and n_review > 0
    assert seen_accept and seen_hint


@pytest.mark.parametrize("answer", ["basmala", "mmmmmmmmm"])
@pytest.mark.skipif(not (RES / "calibrated_model.joblib").exists(), reason="run decision_layer.py first")
def test_real_model_does_not_accept_answers_with_no_training_vocabulary(answer, tmp_path):
    cfg = json.load(open(RES / "threshold.json"))
    store = SQLiteReviewStore(tmp_path / "out_of_domain.db", cfg["classes"])
    engine = DecisionEngine(review_store=store)
    result = engine.decide(
        answer,
        "cnn_edges",
        question="Which layer in a CNN contains the learnable filters that detect edges?",
        student_id="demo-student",
    )

    assert result["decision"] == REVIEW
    assert result["review_reason"] == "answer_not_recognized"
    assert result["update_mastery"] is False
    assert store.get(result["review_id"])["student_answer"] == answer


@pytest.mark.parametrize("answer", ["I don't know", "I'm not sure", "I do not understand"])
@pytest.mark.skipif(not (RES / "calibrated_model.joblib").exists(), reason="run decision_layer.py first")
def test_real_model_routes_explicit_uncertainty_to_teacher_review(answer, tmp_path):
    cfg = json.load(open(RES / "threshold.json"))
    store = SQLiteReviewStore(tmp_path / "uncertain.db", cfg["classes"])
    engine = DecisionEngine(review_store=store)
    result = engine.decide(answer, "cnn_edges", question="Which layer learns filters?", student_id="demo-student")

    assert result["decision"] == REVIEW
    assert result["review_reason"] == "explicit_uncertainty"
    assert result["update_mastery"] is False
    assert store.get(result["review_id"])["status"] == "pending"


@pytest.mark.skipif(not (RES / "calibrated_model.joblib").exists(), reason="run decision_layer.py first")
def test_real_model_vocabulary_guard_recognizes_course_language():
    cfg = json.load(open(RES / "threshold.json"))
    engine = DecisionEngine(cfg=cfg)
    assert engine._has_known_model_terms("The convolution layer learns filters to detect edges.")


@pytest.mark.skipif(not (RES / "per_class_report_test.csv").exists(), reason="run decision_layer.py first")
def test_saved_per_class_report_has_all_10_classes():
    rep = pd.read_csv(RES / "per_class_report_test.csv")
    assert list(rep.cls) == CLASSES
