"""IAM-protected Lambda API for predictions and teacher review operations."""
import base64
import json
import logging
import os
import re
from pathlib import Path

from adaptive_engine import DecisionEngine
from adaptive_policy import AdaptivePolicy
from aws_integration import build_hint_provider
from learner_store import DynamoDBLearnerStore
from question_bank import QuestionBank
from review_store import DynamoDBReviewStore
from sagemaker_client import SageMakerEndpointModel

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
BASE = Path(__file__).resolve().parent.parent
_RUNTIME = None


def _runtime():
    global _RUNTIME
    if _RUNTIME is None:
        cfg_path = BASE / "results" / "threshold.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        reviews = DynamoDBReviewStore(os.environ["REVIEWS_TABLE"], cfg["classes"])
        learners = DynamoDBLearnerStore(os.environ["LEARNER_HISTORY_TABLE"])
        model_path = BASE / "results" / "calibrated_model.joblib"
        endpoint_name = os.environ.get("SAGEMAKER_ENDPOINT_NAME", "").strip()
        model = None
        if endpoint_name:
            import joblib

            packaged_model = joblib.load(model_path)
            model = SageMakerEndpointModel(
                endpoint_name,
                cfg["classes"],
                word_vocabulary=DecisionEngine._word_vocabulary(packaged_model),
            )
        engine = DecisionEngine(
            model=model,
            cfg=cfg,
            review_store=reviews,
            hint_provider=build_hint_provider(),
            model_path=model_path,
            cfg_path=cfg_path,
        )
        bank = QuestionBank.from_question_template(BASE / "data" / "question_bank.csv")
        _RUNTIME = engine, learners, AdaptivePolicy(learners, bank)
    return _RUNTIME


def _response(status, payload):
    return {
        "statusCode": int(status),
        "headers": {"content-type": "application/json; charset=utf-8", "cache-control": "no-store"},
        "body": json.dumps(payload, ensure_ascii=False, default=str),
    }


def _body(event):
    raw = event.get("body") or "{}"
    if event.get("isBase64Encoded"):
        raw = base64.b64decode(raw).decode("utf-8")
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Request body must be valid JSON") from exc
    if not isinstance(value, dict):
        raise ValueError("Request body must be a JSON object")
    return value


def _path_and_method(event):
    method = event.get("httpMethod") or event.get("requestContext", {}).get("http", {}).get("method") or ""
    path = event.get("path") or event.get("rawPath") or event.get("requestContext", {}).get("resourcePath") or ""
    return str(method).upper(), "/" + str(path).strip("/")


def _predict(event):
    body = _body(event)
    student_id = str(body.get("student_id", "")).strip()
    question_id = str(body.get("question_id", "")).strip()
    question = str(body.get("question", "")).strip()
    answer = str(body.get("answer", "")).strip()
    if not student_id or len(student_id) > 64:
        raise ValueError("student_id is required and must be 64 characters or fewer")
    if not question_id or len(question_id) > 128:
        raise ValueError("question_id is required and must be 128 characters or fewer")
    if not question or len(question) > 2000:
        raise ValueError("question is required and must be 2000 characters or fewer")
    if not answer or len(answer) > 8000:
        raise ValueError("answer is required and must be 8000 characters or fewer")

    engine, learners, policy = _runtime()
    result = engine.decide(answer, question_id, question=question, student_id=student_id)
    bank = policy.bank.get(question_id)
    concept = bank["concept"] if bank else None
    learners.record_attempt(student_id, question_id, question, answer, result, concept=concept)
    recommendation = policy.recommend(student_id, question_id, result["decision"], result["predicted"])

    # Keep the model's uncertain class hidden from student-facing responses.
    unrecognized = bool(result.get("review_reason"))
    payload = {
        "decision": result["decision"],
        "confidence": None if unrecognized else result["confidence"],
        "threshold": None if unrecognized else result["tau"],
        "feedback": result.get("hint") or result.get("student_message"),
        "next_activity": recommendation,
    }
    if result["decision"] == "misconception_hint":
        payload["misconception"] = result["misconception"]
    if result.get("review_id"):
        payload["review_id"] = result["review_id"]
    return _response(200, payload)


def _reviews(event):
    engine, _, _ = _runtime()
    query = event.get("queryStringParameters") or {}
    status = str(query.get("status", "pending")).strip().lower()
    if status not in {"pending", "reviewed", "all"}:
        raise ValueError("status must be pending, reviewed, or all")
    if status == "pending":
        records = engine.reviews.list_pending(limit=100)
    else:
        records = engine.reviews.list_all()
        if status == "reviewed":
            records = [record for record in records if record["status"] == "reviewed"]
        records = records[-100:]
    return _response(200, {"reviews": records, "count": len(records), "limit": 100})


def _resolve_review(event, review_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", review_id):
        raise ValueError("Invalid review_id")
    body = _body(event)
    final_label = str(body.get("final_label", "")).strip()
    if not final_label:
        raise ValueError("final_label is required")
    identity = event.get("requestContext", {}).get("identity", {}).get("userArn")
    reviewer = str(identity or body.get("reviewer_id", "")).strip()[:256] or None
    feedback = str(body.get("reviewer_feedback", "")).strip()
    if len(feedback) > 2000:
        raise ValueError("reviewer_feedback must be 2000 characters or fewer")
    engine, learners, _ = _runtime()
    resolved = engine.apply_review(
        review_id, final_label, reviewer_id=reviewer, reviewer_feedback=feedback or None,
    )
    linked = learners.apply_teacher_review(resolved)
    return _response(200, {"review": resolved, "learner_history_linked": linked})


def lambda_handler(event, context):
    try:
        method, path = _path_and_method(event)
        if method == "POST" and path.endswith("/predict"):
            return _predict(event)
        if method == "GET" and path.endswith("/reviews"):
            return _reviews(event)
        match = re.search(r"/reviews/([^/]+)$", path)
        if method == "POST" and match:
            return _resolve_review(event, match.group(1))
        return _response(404, {"error": "Route not found"})
    except ValueError as exc:
        return _response(400, {"error": str(exc)})
    except KeyError as exc:
        if str(exc).strip("'") == "review_id":
            return _response(404, {"error": "Review not found"})
        logger.exception("Adaptive Tutor API configuration or lookup error")
        return _response(500, {"error": "Server configuration or lookup error"})
    except Exception:
        # Never log request bodies or student answers.
        logger.exception("Adaptive Tutor API request failed")
        return _response(500, {"error": "Internal server error"})
