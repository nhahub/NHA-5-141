"""Adapter that lets the existing DecisionEngine use a SageMaker probability endpoint."""
import json

import numpy as np


class SageMakerEndpointModel:
    """Drop-in predict_proba adapter; the local policy, guard, hints, and stores remain unchanged."""

    def __init__(self, endpoint_name, classes, word_vocabulary=None, runtime_client=None):
        if not str(endpoint_name).strip():
            raise ValueError("endpoint_name is required")
        self.endpoint_name = str(endpoint_name).strip()
        self.classes_ = np.asarray(classes, dtype=object)
        self.word_vocabulary = word_vocabulary
        self._runtime_client = runtime_client

    @property
    def runtime_client(self):
        if self._runtime_client is None:
            import boto3

            self._runtime_client = boto3.client("sagemaker-runtime")
        return self._runtime_client

    def predict_proba(self, answers):
        response = self.runtime_client.invoke_endpoint(
            EndpointName=self.endpoint_name,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps({"answers": [str(answer) for answer in answers]}, ensure_ascii=False).encode("utf-8"),
        )
        body = response["Body"].read()
        if isinstance(body, bytes):
            body = body.decode("utf-8")
        payload = json.loads(body)
        if payload.get("classes") != self.classes_.tolist():
            raise ValueError("SageMaker endpoint classes do not match results/threshold.json")
        probabilities = np.asarray(payload.get("probabilities"), dtype=float)
        if probabilities.shape != (len(answers), len(self.classes_)):
            raise ValueError(f"Unexpected SageMaker probability shape: {probabilities.shape}")
        if not np.isfinite(probabilities).all() or (probabilities < -1e-8).any() or (probabilities > 1 + 1e-8).any():
            raise ValueError("SageMaker endpoint returned invalid probabilities")
        if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
            raise ValueError("SageMaker probability rows must sum to 1")
        return probabilities
