import os
import sqlite3
import pytest
from review_store import SQLiteReviewStore, DynamoDBReviewStore, PENDING, REVIEWED

LABELS = ["correct", "k_effect_knn", "conv_vs_pool", "pooling_function_confusion"]


@pytest.fixture(params=["sqlite", "dynamodb"])
def store(request, tmp_path, monkeypatch):
    if request.param == "sqlite":
        yield SQLiteReviewStore(tmp_path / "reviews.db", LABELS)
    else:
        boto3 = pytest.importorskip("boto3")
        moto = pytest.importorskip("moto")
        for k, v in dict(AWS_ACCESS_KEY_ID="x", AWS_SECRET_ACCESS_KEY="x", AWS_DEFAULT_REGION="us-east-1").items():
            monkeypatch.setenv(k, v)
        with moto.mock_aws():
            ddb = boto3.resource("dynamodb", region_name="us-east-1")
            DynamoDBReviewStore.create_table(ddb, "reviews")
            yield DynamoDBReviewStore("reviews", LABELS, dynamodb=ddb)


def test_record_contains_all_required_fields(store):
    rid = store.add("larger k is always better", "knn_q1", "k_effect_knn", 0.51)
    r = store.get(rid)
    assert r["student_answer"] == "larger k is always better"
    assert r["question_id"] == "knn_q1"
    assert r["predicted_class"] == "k_effect_knn"
    assert r["confidence"] == pytest.approx(0.51)
    assert r["status"] == PENDING
    assert r["created_at"]                 # timestamp present
    assert r["final_label"] is None        # no human label yet
    assert r["reviewed_at"] is None


def test_pending_list_and_resolve_sets_final_label(store):
    rid = store.add("a", "q1", "correct", 0.40)
    assert [p["review_id"] for p in store.list_pending()] == [rid]
    done = store.resolve(rid, "conv_vs_pool", reviewer_id="teacher1")
    assert done["status"] == REVIEWED and done["final_label"] == "conv_vs_pool"
    assert done["reviewed_at"] and done["reviewer_id"] == "teacher1"
    assert store.list_pending() == []


def test_predicted_class_is_never_copied_into_final_label(store):
    rid = store.add("a", "q1", "correct", 0.40)       # model guessed "correct" but was unsure
    assert store.get(rid)["final_label"] is None
    assert store.export_labeled() == []                # pending records are not training labels


def test_export_labeled_only_contains_human_reviewed_rows(store):
    r1, r2 = store.add("a", "q1", "correct", .4), store.add("b", "q1", "k_effect_knn", .5)
    store.resolve(r2, "k_effect_knn")
    out = store.export_labeled()
    assert [o["review_id"] for o in out] == [r2] and out[0]["final_label"] == "k_effect_knn"


def test_incorrect_is_a_human_only_label_not_a_model_prediction(store):
    rid = store.add("Unrelated answer", "q1", "correct", .8)
    with pytest.raises(ValueError):
        store.add("Unrelated answer", "q1", "incorrect", .8)

    saved = store.resolve(rid, "incorrect", reviewer_id="teacher")
    assert saved["final_label"] == "incorrect"
    assert "incorrect" not in store.valid_labels
    assert "incorrect" in store.valid_final_labels
    assert store.export_labeled() == []  # generic labels are not sent to model training


def test_invalid_inputs_and_double_resolve_are_rejected(store):
    rid = store.add("a", "q1", "correct", .4)
    with pytest.raises(ValueError): store.resolve(rid, "not_a_class")
    with pytest.raises(ValueError): store.add("a", "", "correct", .4)
    with pytest.raises(ValueError): store.add("a", "q1", "bogus", .4)
    with pytest.raises(ValueError): store.add("a", "q1", "correct", 1.5)
    store.resolve(rid, "correct")
    with pytest.raises(ValueError): store.resolve(rid, "conv_vs_pool")   # already reviewed
    with pytest.raises(KeyError): store.resolve("missing", "correct")
    with pytest.raises(KeyError): store.get("missing")


def test_sqlite_records_survive_a_new_process_like_reopen(tmp_path):
    path = tmp_path / "reviews.db"
    rid = SQLiteReviewStore(path, LABELS).add("a", "q1", "correct", .4)
    reopened = SQLiteReviewStore(path, LABELS)           # fresh object, same file
    assert os.path.exists(path) and reopened.get(rid)["student_answer"] == "a"


def test_question_and_teacher_feedback_round_trip(store):
    rid = store.add("Pooling makes the image larger", "q_pooling", "pooling_function_confusion", .48,
                    question="What does max pooling do?", student_id="student-1")
    pending = store.get(rid)
    assert pending["question"] == "What does max pooling do?"
    assert pending["student_id"] == "student-1"
    assert pending["reviewer_feedback"] is None
    saved = store.resolve(rid, "pooling_function_confusion", reviewer_id="teacher", reviewer_feedback="Review stride and window size.")
    assert saved["reviewer_feedback"] == "Review stride and window size."


def test_sqlite_store_adds_dashboard_columns_to_existing_database(tmp_path):
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as conn:
        conn.execute("""CREATE TABLE reviews (
            review_id TEXT PRIMARY KEY, student_answer TEXT NOT NULL, question_id TEXT NOT NULL,
            predicted_class TEXT NOT NULL, confidence REAL NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
            created_at TEXT NOT NULL, reviewed_at TEXT, final_label TEXT, reviewer_id TEXT)""")
    reopened = SQLiteReviewStore(path, LABELS)
    columns = {row[1] for row in sqlite3.connect(path).execute("PRAGMA table_info(reviews)")}
    assert {"question", "reviewer_feedback", "student_id"} <= columns
    assert reopened.list_all() == []
