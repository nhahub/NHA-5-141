"""Small SageMaker real-time inference container for the unchanged calibrated LinearSVC pipeline."""
import json
import os
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, request

MODEL_DIR = Path(os.environ.get("SAGEMAKER_MODEL_DIR", "/opt/ml/model"))
MODEL_PATH = MODEL_DIR / "calibrated_model.joblib"
app = Flask(__name__)
MODEL = None
CLASSES = None


def load_model():
    global MODEL, CLASSES
    if MODEL is None:
        MODEL = joblib.load(MODEL_PATH)
        if not callable(getattr(MODEL, "predict_proba", None)):
            raise TypeError("Packaged calibrated model must implement predict_proba")
        CLASSES = [str(label) for label in MODEL.classes_]
        threshold = json.loads((MODEL_DIR / "threshold.json").read_text(encoding="utf-8"))
        if CLASSES != threshold.get("classes"):
            raise ValueError("Model classes do not match the packaged threshold configuration")
    return MODEL


@app.get("/ping")
def ping():
    try:
        load_model()
    except Exception:
        app.logger.exception("SageMaker model health check failed")
        return "model unavailable", 503
    return "ok", 200


@app.post("/invocations")
def invocations():
    if not request.is_json:
        return jsonify(error="Content-Type must be application/json"), 415
    body = request.get_json(silent=True)
    answers = body.get("answers") if isinstance(body, dict) else None
    if not isinstance(answers, list) or not answers or len(answers) > 32:
        return jsonify(error="answers must be a non-empty array of at most 32 strings"), 400
    if any(not isinstance(answer, str) or not answer.strip() or len(answer) > 8000 for answer in answers):
        return jsonify(error="Each answer must be non-empty text of at most 8000 characters"), 400
    try:
        model = load_model()
        probabilities = np.asarray(model.predict_proba(answers), dtype=float)
        if probabilities.shape != (len(answers), len(CLASSES)):
            raise ValueError("Model returned an unexpected probability shape")
        if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
            raise ValueError("Model returned invalid probability values")
        return jsonify(classes=CLASSES, probabilities=probabilities.tolist())
    except Exception:
        app.logger.exception("SageMaker model inference failed")
        return jsonify(error="Model inference failed"), 500


if __name__ == "__main__":
    from waitress import serve

    load_model()
    serve(app, host="0.0.0.0", port=8080, threads=4)
