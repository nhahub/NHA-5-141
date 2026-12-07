import boto3
import moto

from learner_store import DynamoDBLearnerStore
from review_store import DynamoDBReviewStore


def create_attempts_table(dynamodb):
    table = dynamodb.create_table(
        TableName="learner-history",
        BillingMode="PAY_PER_REQUEST",
        AttributeDefinitions=[
            {"AttributeName": "student_id", "AttributeType": "S"},
            {"AttributeName": "attempt_key", "AttributeType": "S"},
            {"AttributeName": "review_id", "AttributeType": "S"},
        ],
        KeySchema=[
            {"AttributeName": "student_id", "KeyType": "HASH"},
            {"AttributeName": "attempt_key", "KeyType": "RANGE"},
        ],
        GlobalSecondaryIndexes=[{
            "IndexName": "review_id-index",
            "KeySchema": [{"AttributeName": "review_id", "KeyType": "HASH"}],
            "Projection": {"ProjectionType": "ALL"},
        }],
    )
    table.wait_until_exists()
    return table


def result(predicted, decision, review_id=None):
    value = {"predicted": predicted, "decision": decision, "confidence": .9, "tau": .65,
             "update_mastery": decision in {"accept_correct", "misconception_hint"}}
    if review_id:
        value["review_id"] = review_id
    return value


def test_dynamodb_attempts_keep_mastery_and_teacher_review_semantics():
    with moto.mock_aws():
        resource = boto3.resource("dynamodb", region_name="us-east-1")
        create_attempts_table(resource)
        store = DynamoDBLearnerStore("learner-history", dynamodb=resource)

        store.record_attempt("s1", "q1", "Question", "Correct answer", result("correct", "accept_correct"), "Topic")
        store.record_attempt("s1", "q2", "Question", "Misconception", result("wrong_label", "misconception_hint"), "Topic")
        pending_id = store.record_attempt(
            "s1", "q3", "Question", "Unsure answer", result("correct", "needs_review", "review-1"), "Topic",
        )

        mastery = store.get_mastery("s1", "Topic")
        assert mastery["total_evidence"] == 2
        assert mastery["correct_evidence"] == 1
        assert mastery["score"] == .5
        assert len(store.list_for_student("s1")) == 3
        assert store.list_for_student("other") == []

        assert store.apply_teacher_review({"review_id": "review-1", "final_label": "wrong_label",
                                           "reviewer_feedback": "Try the hint.", "reviewed_at": "2026-11-27T10:00:00Z"})
        assert not store.apply_teacher_review({"review_id": "review-1", "final_label": "correct"})
        linked = next(row for row in store.list_for_student("s1") if row["attempt_id"] == pending_id)
        assert linked["final_label"] == "wrong_label"
        assert linked["reviewer_feedback"] == "Try the hint."
        assert store.get_mastery("s1", "Topic")["score"] == 1 / 3


def test_dynamodb_review_queue_uses_status_index_when_available():
    with moto.mock_aws():
        resource = boto3.resource("dynamodb", region_name="us-east-1")
        table = resource.create_table(
            TableName="reviews-with-status-index",
            BillingMode="PAY_PER_REQUEST",
            AttributeDefinitions=[
                {"AttributeName": "review_id", "AttributeType": "S"},
                {"AttributeName": "status", "AttributeType": "S"},
                {"AttributeName": "created_at", "AttributeType": "S"},
            ],
            KeySchema=[{"AttributeName": "review_id", "KeyType": "HASH"}],
            GlobalSecondaryIndexes=[{
                "IndexName": "status-created-index",
                "KeySchema": [
                    {"AttributeName": "status", "KeyType": "HASH"},
                    {"AttributeName": "created_at", "KeyType": "RANGE"},
                ],
                "Projection": {"ProjectionType": "ALL"},
            }],
        )
        table.wait_until_exists()
        store = DynamoDBReviewStore("reviews-with-status-index", ["correct"], dynamodb=resource)
        pending_id = store.add("answer", "q1", "correct", .5)
        reviewed_id = store.add("answer 2", "q2", "correct", .6)
        store.resolve(reviewed_id, "correct")
        pending = store.list_pending()
        assert [record["review_id"] for record in pending] == [pending_id]
