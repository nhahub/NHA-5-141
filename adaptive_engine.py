"""
adaptive_engine.py - runtime confidence-based decision layer (same policy code as the evaluation: decision_layer.decide).

decide(answer, question_id) returns one of three decisions:
  accept_correct     -> confident the answer is correct. Adds positive mastery evidence.
  misconception_hint -> confident about a misconception type. Return its hint and add negative mastery evidence.
  needs_review       -> confidence below the (class) threshold. The attempt is WRITTEN to the persistent review store
                        (review_id returned), the student gets NO diagnosis, mastery is NOT updated.
                        It is never treated as correct.
Human decisions come back through apply_review(review_id, final_label).
"""
import json
from pathlib import Path
import re
import numpy as np
import joblib
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from decision_layer import decide as policy_decide, ACCEPT, HINT, REVIEW, CORRECT
from review_store import SQLiteReviewStore

BASE = Path(__file__).resolve().parent

# Static first-line hints (placeholder content: have a teacher review them; Bedrock can personalize them later).
HINTS = {
    "complexity_vs_generalization": "A more complex model fits the training data better, but that does not guarantee it works on new data. What happens when a model starts to memorize noise?",
    "k_effect_knn": "Think about what changes in the decision boundary when k grows. Is the biggest k always best, or should you compare k values on validation data?",
    "pooling_function_confusion": "Pooling summarizes a window of the feature map. Does it make the map larger or smaller? Try computing the output size for a 2x2 window with stride 2.",
    "backprop_vs_forward": "Forward propagation produces the prediction. Which step then uses the chain rule to compute gradients so the weights can be updated?",
    "regression_vs_classification": "Look at the output of Logistic Regression: what range does the sigmoid produce, and what do you do with that number?",
    "margin_vs_memorization": "A wide margin keeps the boundary far from both classes. Does that help or hurt on unseen points compared with a boundary that hugs the training data?",
    "loss_vs_accuracy": "Loss and accuracy are different quantities. Can training loss keep falling while validation performance gets worse? When?",
    "learning_rate_gd": "The learning rate is the step size of each weight update. What could happen to the loss if the steps are too large?",
    "conv_vs_pool": "Which of the two layers has weights that are learned during training, and which one only summarizes values in a window?",
}


class DecisionEngine:
    # On the validation split, all responses had at least 67% vocabulary coverage and two content terms.
    # Real student answers may be noisier, so these limits need review on the first teacher-labelled set.
    MIN_TOKEN_COVERAGE = 0.60
    MIN_CONTENT_TERMS = 2

    def __init__(self, model=None, cfg=None, review_store=None, hint_provider=None,
                 model_path=BASE / "results" / "calibrated_model.joblib", cfg_path=BASE / "results" / "threshold.json"):
        self.model = model if model is not None else joblib.load(model_path)
        cfg = cfg if cfg is not None else json.load(open(cfg_path))
        self.tau, self.class_taus = float(cfg["tau"]), dict(cfg.get("class_taus") or {})
        self.classes = np.array(cfg["classes"])
        self.hint_provider = hint_provider
        self.word_vocabulary = self._word_vocabulary(self.model)
        # reviews are always persisted: default is a file-backed SQLite store, pass DynamoDBReviewStore in AWS
        self.reviews = review_store if review_store is not None else SQLiteReviewStore(BASE / "data" / "reviews.db", list(self.classes))
        self.teacher_labels = list(getattr(self.reviews, "valid_final_labels", self.classes))

    @staticmethod
    def _word_vocabulary(model):
        """Get the fitted word-vectorizer vocabulary for a conservative OOD input check."""
        configured_vocabulary = getattr(model, "word_vocabulary", None)
        if configured_vocabulary is not None:
            return frozenset(configured_vocabulary)
        estimators = [model]
        for calibrated in getattr(model, "calibrated_classifiers_", ()):
            estimator = getattr(calibrated, "estimator", None) or getattr(calibrated, "base_estimator", None)
            if estimator is not None:
                estimators.append(estimator)
        for estimator in estimators:
            pipeline = getattr(estimator, "named_steps", {})
            features = pipeline.get("feat") if hasattr(pipeline, "get") else None
            for _, vectorizer in getattr(features, "transformer_list", ()):
                vocabulary = getattr(vectorizer, "vocabulary_", None)
                if vocabulary and getattr(vectorizer, "analyzer", None) == "word":
                    return frozenset(vocabulary)
        return None

    def _has_known_model_terms(self, answer):
        # Test doubles and models without inspectable word features keep the old behavior.
        if self.word_vocabulary is None:
            return True
        # Match the word vectorizer's token rule: one-character tokens are not features.
        tokens = [token for token in re.findall(r"[a-z0-9]+", str(answer).casefold()) if len(token) > 1]
        if not tokens:
            return False
        known = [token for token in tokens if token in self.word_vocabulary]
        content = [token for token in known if token not in ENGLISH_STOP_WORDS]
        return (
            len(known) / len(tokens) >= self.MIN_TOKEN_COVERAGE
            and len(content) >= self.MIN_CONTENT_TERMS
        )

    def _input_review_reason(self, answer):
        normalized = " ".join(re.findall(r"[a-z0-9]+", str(answer).casefold().replace("'", "").replace("’", "")))
        uncertain_phrases = {
            "i dont know", "i do not know", "idk", "no idea", "not sure", "im not sure",
            "i am not sure", "i am unsure", "im unsure", "i dont understand", "i do not understand",
        }
        if any(re.search(rf"\b{re.escape(phrase)}\b", normalized) for phrase in uncertain_phrases):
            return "explicit_uncertainty"
        if not self._has_known_model_terms(answer):
            return "answer_not_recognized"
        return None

    def decide(self, answer: str, question_id: str, question: str | None = None, student_id: str | None = None,
               persist_review: bool = True) -> dict:
        if not str(question_id).strip():
            raise ValueError("question_id is required (needed for the review record)")
        proba = self.model.predict_proba([answer])
        pred, conf, dec = policy_decide(proba, self.classes, self.tau, self.class_taus)
        label, conf, dec = str(pred[0]), float(conf[0]), str(dec[0])
        base = dict(predicted=label, confidence=round(conf, 3), tau=self.class_taus.get(label, self.tau))
        review_reason = self._input_review_reason(answer)
        if review_reason:
            # Calibrated confidence only describes answers similar to the English training set.
            # A confident class guess for an entirely unfamiliar string is not useful evidence.
            dec = REVIEW
        if dec == REVIEW:
            rid = None
            if persist_review:
                rid = self.reviews.add(student_answer=answer, question_id=question_id, predicted_class=label,
                                       confidence=conf, question=question, student_id=student_id)
            messages = {
                "answer_not_recognized": (
                    "The model couldn't confidently interpret this response. It has not been judged right or wrong. "
                    "Please explain your reasoning or ask your teacher to review it."
                ),
                "explicit_uncertainty": (
                    "The model is unsure how to assess this response. It has not been judged right or wrong. "
                    "Add your reasoning or ask your teacher to review it."
                ),
            }
            default_message = (
                "The model is uncertain. This response has not been judged right or wrong. This research check was not saved."
                if not persist_review else
                "The model is uncertain. This response has not been judged right or wrong. Your answer was saved for teacher review."
            )
            message = default_message if not persist_review else messages.get(review_reason, default_message)
            return dict(decision=REVIEW, update_mastery=False, queue_for_human=True, review_id=rid,
                        student_message=message,
                        review_reason=review_reason, **base)
        if dec == ACCEPT:
            return dict(decision=ACCEPT, update_mastery=True, queue_for_human=False, student_message=None, **base)
        hint = HINTS[label]
        if self.hint_provider is not None:
            hint = self.hint_provider.generate_hint(label, question, answer, hint)
        return dict(decision=HINT, misconception=label, hint=hint, update_mastery=True, queue_for_human=False, **base)

    def apply_review(self, review_id: str, final_label: str, reviewer_id=None, reviewer_feedback=None) -> dict:
        """Record the human decision. The returned record carries final_label, which is what mastery should use."""
        return self.reviews.resolve(review_id, final_label, reviewer_id, reviewer_feedback)


if __name__ == "__main__":
    import tempfile, os
    eng = DecisionEngine(review_store=SQLiteReviewStore(os.path.join(tempfile.mkdtemp(), "demo_reviews.db"), json.load(open(BASE / "results" / "threshold.json"))["classes"]))
    demo = [
        ("pooling_q1", "It increases the spatial resolution of the feature map."),
        ("pooling_q1", "It downsamples the feature map and keeps the strongest activations in each window."),
        ("backprop_q1", "Backprop is the same as forward pass, both just move data through the layers."),
        ("generic_q1", "It depends on the data, I am not sure what to say here."),
    ]
    for qid, a in demo:
        r = eng.decide(a, qid)
        print(f"\n> [{qid}] {a}\n  {r['decision']}  (pred={r['predicted']}, conf={r['confidence']}, tau={r['tau']})" + (f"  review_id={r['review_id'][:8]}..." if r.get('review_id') else ""))
        if r.get("hint"):
            print("  hint:", r["hint"])
    print("\npending reviews in the store:", [(p["question_id"], p["predicted_class"], round(p["confidence"], 3), p["status"], p["final_label"]) for p in eng.reviews.list_pending()])
