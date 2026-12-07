from aws_integration import BedrockHintProvider, build_hint_provider, build_review_store


class FakeBedrockClient:
    def __init__(self, text):
        self.text = text
        self.request = None

    def converse(self, **kwargs):
        self.request = kwargs
        return {"output": {"message": {"content": [{"text": self.text}]}}}


def test_bedrock_hint_adapter_returns_plain_text_and_sends_context():
    client = FakeBedrockClient("Try comparing the input and output sizes.")
    provider = BedrockHintProvider(client, "test-model")
    hint = provider.generate_hint("pooling_function_confusion", "What does pooling do?", "It makes the map larger.", "Fallback")
    assert hint == "Try comparing the input and output sizes."
    assert client.request["modelId"] == "test-model"
    assert "What does pooling do?" in client.request["messages"][0]["content"][0]["text"]


def test_bedrock_hint_adapter_uses_fallback_for_invalid_output():
    provider = BedrockHintProvider(FakeBedrockClient("<script>bad</script>"), "test-model")
    assert provider.generate_hint("topic", "question", "answer", "Teacher hint") == "Teacher hint"


def test_bedrock_hint_adapter_uses_fallback_when_provider_fails():
    class UnavailableClient:
        def converse(self, **kwargs):
            raise RuntimeError("Bedrock unavailable")

    provider = BedrockHintProvider(UnavailableClient(), "test-model")
    assert provider.generate_hint("topic", "question", "answer", "Teacher hint") == "Teacher hint"


def test_aws_integrations_are_disabled_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("ADAPTIVE_TUTOR_ENABLE_BEDROCK", raising=False)
    monkeypatch.delenv("ADAPTIVE_TUTOR_REVIEW_BACKEND", raising=False)
    store = build_review_store(["correct"], tmp_path / "reviews.db")
    assert store.__class__.__name__ == "SQLiteReviewStore"
    assert build_hint_provider() is None


def test_dynamodb_review_store_factory_uses_an_existing_table(monkeypatch, tmp_path):
    import boto3
    import moto

    from review_store import DynamoDBReviewStore

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("ADAPTIVE_TUTOR_REVIEW_BACKEND", "dynamodb")
    monkeypatch.setenv("ADAPTIVE_TUTOR_REVIEW_TABLE", "existing-reviews")
    with moto.mock_aws():
        resource = boto3.resource("dynamodb", region_name="us-east-1")
        DynamoDBReviewStore.create_table(resource, "existing-reviews")
        store = build_review_store(["correct"], tmp_path / "local.db")
        review_id = store.add("student response", "q1", "correct", .9, student_id="student-1")
        assert store.get(review_id)["student_id"] == "student-1"

