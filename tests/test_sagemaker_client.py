import io
import json

import numpy as np
import pytest

from sagemaker_client import SageMakerEndpointModel
from adaptive_engine import DecisionEngine
from review_store import SQLiteReviewStore


class RuntimeStub:
    def __init__(self, payload):
        self.payload = payload
        self.request = None

    def invoke_endpoint(self, **kwargs):
        self.request = kwargs
        return {"Body": io.BytesIO(json.dumps(self.payload).encode("utf-8"))}


CLASSES = ["correct", "error"]


def test_endpoint_adapter_returns_valid_probabilities_and_preserves_unicode():
    runtime = RuntimeStub({"classes": CLASSES, "probabilities": [[0.8, 0.2], [0.1, 0.9]]})
    model = SageMakerEndpointModel("tutor-endpoint", CLASSES, runtime_client=runtime)

    probabilities = model.predict_proba(["Correct answer", "إجابة غير صحيحة"])

    np.testing.assert_allclose(probabilities, [[0.8, 0.2], [0.1, 0.9]])
    assert runtime.request["EndpointName"] == "tutor-endpoint"
    assert json.loads(runtime.request["Body"])["answers"][1] == "إجابة غير صحيحة"


def test_decision_engine_can_use_sagemaker_probabilities_without_changing_the_policy(tmp_path):
    runtime = RuntimeStub({"classes": CLASSES, "probabilities": [[0.9, 0.1]]})
    remote_model = SageMakerEndpointModel("tutor-endpoint", CLASSES, runtime_client=runtime)
    engine = DecisionEngine(
        model=remote_model,
        cfg={"tau": 0.65, "class_taus": {}, "classes": CLASSES},
        review_store=SQLiteReviewStore(tmp_path / "reviews.db", CLASSES),
    )

    result = engine.decide("A course answer", "q1")

    assert result["decision"] == "accept_correct"
    assert result["predicted"] == "correct"


@pytest.mark.parametrize("payload", [
    {"classes": ["error", "correct"], "probabilities": [[0.8, 0.2]]},
    {"classes": CLASSES, "probabilities": [[0.8, 0.1]]},
    {"classes": CLASSES, "probabilities": [[float("nan"), float("nan")]]},
    {"classes": CLASSES, "probabilities": [[0.5, 0.6]]},
])
def test_endpoint_adapter_rejects_bad_model_response(payload):
    model = SageMakerEndpointModel("tutor-endpoint", CLASSES, runtime_client=RuntimeStub(payload))
    with pytest.raises(ValueError):
        model.predict_proba(["answer"])
