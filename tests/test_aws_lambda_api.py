import json

from aws_lambda import app


class FakeReviews:
    def list_pending(self, limit=100):
        return [{"review_id": "r1", "status": "pending"}]

    def list_all(self):
        return [{"review_id": "r1", "status": "reviewed"}]


class FakeEngine:
    def __init__(self, decision="needs_review"):
        self.decision = decision
        self.reviews = FakeReviews()
        self.applied = None

    def decide(self, answer, question_id, question=None, student_id=None):
        result = {
            "decision": self.decision, "predicted": "private_model_guess", "confidence": .51,
            "tau": .65, "review_id": "r1", "student_message": "Your answer was saved for review.",
        }
        if hasattr(self, "review_reason"):
            result["review_reason"] = self.review_reason
        return result

    def apply_review(self, review_id, final_label, reviewer_id=None, reviewer_feedback=None):
        self.applied = (review_id, final_label, reviewer_id, reviewer_feedback)
        return {"review_id": review_id, "status": "reviewed", "final_label": final_label}


class FakeBank:
    def get(self, question_id):
        return {"concept": "Concept A"}


class FakePolicy:
    bank = FakeBank()

    def recommend(self, *args):
        return {"action": "await_teacher_review", "message": "Wait for review.", "question": None}


class FakeLearners:
    def __init__(self):
        self.attempt = None
        self.review = None

    def record_attempt(self, *args, **kwargs):
        self.attempt = (args, kwargs)

    def apply_teacher_review(self, review):
        self.review = review
        return True


def install_runtime(monkeypatch, decision="needs_review"):
    engine = FakeEngine(decision)
    learners = FakeLearners()
    monkeypatch.setattr(app, "_RUNTIME", (engine, learners, FakePolicy()))
    return engine, learners


def test_student_predict_response_hides_model_guess_for_needs_review(monkeypatch):
    engine, learners = install_runtime(monkeypatch)
    response = app.lambda_handler({
        "httpMethod": "POST", "path": "/v1/predict",
        "body": json.dumps({"student_id": "anon-1", "question_id": "q1", "question": "Question?", "answer": "Unsure"}),
    }, None)
    payload = json.loads(response["body"])
    assert response["statusCode"] == 200
    assert payload["decision"] == "needs_review"
    assert "predicted" not in payload and "private_model_guess" not in response["body"]
    assert payload["review_id"] == "r1"
    assert learners.attempt is not None


def test_student_predict_hides_unreliable_confidence_for_unrecognized_answer(monkeypatch):
    engine, _ = install_runtime(monkeypatch)
    engine.review_reason = "answer_not_recognized"
    response = app.lambda_handler({
        "httpMethod": "POST", "path": "/v1/predict",
        "body": json.dumps({"student_id": "anon-1", "question_id": "q1", "question": "Question?", "answer": "basmala"}),
    }, None)
    payload = json.loads(response["body"])

    assert payload["decision"] == "needs_review"
    assert payload["confidence"] is None
    assert payload["threshold"] is None


def test_review_routes_and_teacher_resolution():
    engine, learners = FakeEngine(), FakeLearners()
    app._RUNTIME = (engine, learners, FakePolicy())
    try:
        queue = app.lambda_handler({"httpMethod": "GET", "path": "/v1/reviews"}, None)
        assert json.loads(queue["body"])["reviews"][0]["review_id"] == "r1"

        saved = app.lambda_handler({
            "httpMethod": "POST", "path": "/v1/reviews/r1",
            "body": json.dumps({"final_label": "correct", "reviewer_id": "teacher-1", "reviewer_feedback": "Good explanation."}),
        }, None)
        body = json.loads(saved["body"])
        assert saved["statusCode"] == 200
        assert body["review"]["final_label"] == "correct"
        assert body["learner_history_linked"] is True
        assert engine.applied == ("r1", "correct", "teacher-1", "Good explanation.")
    finally:
        app._RUNTIME = None


def test_api_rejects_invalid_payloads_and_unknown_routes():
    invalid = app.lambda_handler({"httpMethod": "POST", "path": "/predict", "body": "[]"}, None)
    assert invalid["statusCode"] == 400
    missing = app.lambda_handler({"httpMethod": "POST", "path": "/reviews/r1", "body": "{}"}, None)
    assert missing["statusCode"] == 400
    unknown = app.lambda_handler({"httpMethod": "DELETE", "path": "/reviews/r1"}, None)
    assert unknown["statusCode"] == 404
