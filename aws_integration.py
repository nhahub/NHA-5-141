"""Opt-in AWS adapters. Nothing creates cloud resources or calls Bedrock by default."""
import os
from pathlib import Path

from adaptive_engine import HINTS
from review_store import DynamoDBReviewStore, SQLiteReviewStore


class BedrockHintProvider:
    """Optional Bedrock hint adapter with static fallback and basic output checks."""

    def __init__(self, client, model_id):
        self.client = client
        self.model_id = model_id

    def generate_hint(self, misconception, question, answer, fallback):
        prompt = (
            "Give one short, age-appropriate Socratic hint for a student. Do not reveal the answer, "
            "do not grade the student, and use plain text only.\n"
            f"Conceptual category: {misconception}\nQuestion: {question or 'Not provided'}\n"
            f"Student answer: {answer}\nTeacher-reviewed reference hint: {fallback}"
        )
        try:
            response = self.client.converse(
                modelId=self.model_id,
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig={"maxTokens": 120, "temperature": 0.2},
            )
            text = "".join(
                block.get("text", "")
                for block in response["output"]["message"]["content"]
                if isinstance(block, dict)
            ).strip()
            if not text or len(text) > 700 or "<" in text or "http://" in text.lower() or "https://" in text.lower():
                return fallback
            return text
        except Exception:
            # Keep student feedback available if AWS is not configured or a request fails.
            return fallback


def build_review_store(classes, local_db_path: Path):
    """Create the configured backend client; DynamoDB tables must already exist."""
    backend = os.environ.get("ADAPTIVE_TUTOR_REVIEW_BACKEND", "sqlite").strip().lower()
    if backend == "sqlite":
        db_path = Path(os.environ.get("ADAPTIVE_TUTOR_REVIEW_DB", local_db_path))
        return SQLiteReviewStore(db_path, classes)
    if backend != "dynamodb":
        raise ValueError("ADAPTIVE_TUTOR_REVIEW_BACKEND must be 'sqlite' or 'dynamodb'")

    table_name = os.environ.get("ADAPTIVE_TUTOR_REVIEW_TABLE", "").strip()
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    if not table_name:
        raise ValueError("Set ADAPTIVE_TUTOR_REVIEW_TABLE to an existing DynamoDB table")
    import boto3

    resource = boto3.resource("dynamodb", region_name=region) if region else boto3.resource("dynamodb")
    return DynamoDBReviewStore(table_name, classes, dynamodb=resource)


def build_hint_provider():
    """Return None by default. Enabling this sends question and answer text to Bedrock."""
    enabled = os.environ.get("ADAPTIVE_TUTOR_ENABLE_BEDROCK", "false").strip().lower()
    if enabled not in {"1", "true", "yes"}:
        return None
    model_id = os.environ.get("ADAPTIVE_TUTOR_BEDROCK_MODEL_ID", "").strip()
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    if not model_id:
        raise ValueError("Set ADAPTIVE_TUTOR_BEDROCK_MODEL_ID to an enabled Bedrock model ID")
    import boto3

    client = boto3.client("bedrock-runtime", region_name=region) if region else boto3.client("bedrock-runtime")
    return BedrockHintProvider(client, model_id)
