"""
review_store.py - persistent human-review queue for low-confidence answers.

Record fields: review_id, student_answer, question_id, predicted_class, confidence, status ("pending"|"reviewed"),
               created_at (UTC ISO), reviewed_at, final_label (None until a human decides), reviewer_id,
               optional student_id, question text and reviewer_feedback.

Rules
  * `predicted_class` is only what the model guessed. It is NEVER copied into `final_label`.
  * only `resolve()` sets `final_label`. Human reviewers may also use `incorrect` when the wrong answer has
    no single known misconception; this human-only label is not a model prediction class.
  * pending records are excluded from `export_labeled()`, so they can never leak into training data as labels.

Backends: SQLiteReviewStore (local/dev, file-backed) and DynamoDBReviewStore (matches the project's AWS architecture;
the pending-list uses a Scan, add a GSI on `status` for production volumes).
"""
import sqlite3, uuid
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal

PENDING, REVIEWED = "pending", "reviewed"
HUMAN_ONLY_LABELS = ("incorrect",)


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class _Base:
    def __init__(self, valid_labels, human_only_labels=HUMAN_ONLY_LABELS):
        self.valid_labels = list(valid_labels)
        self.valid_final_labels = list(dict.fromkeys([*self.valid_labels, *human_only_labels]))

    def _check_add(self, student_answer, question_id, predicted_class, confidence):
        if not str(student_answer).strip():
            raise ValueError("student_answer is empty")
        if not str(question_id).strip():
            raise ValueError("question_id is required")
        if predicted_class not in self.valid_labels:
            raise ValueError(f"unknown predicted_class {predicted_class!r}")
        if not 0.0 <= float(confidence) <= 1.0:
            raise ValueError("confidence must be in [0, 1]")

    def _check_label(self, final_label):
        if final_label not in self.valid_final_labels:
            raise ValueError(f"final_label {final_label!r} is not one of {self.valid_final_labels}")

    def export_labeled(self):
        """Human-labeled records only (status == reviewed). Usable as new training rows."""
        return [r for r in self.list_all()
                if r["status"] == REVIEWED and r["final_label"] in self.valid_labels]


class SQLiteReviewStore(_Base):
    def __init__(self, path, valid_labels):
        super().__init__(valid_labels)
        self.path = str(path)
        with closing(sqlite3.connect(self.path)) as c, c:
            c.execute("""CREATE TABLE IF NOT EXISTS reviews (
                review_id TEXT PRIMARY KEY, student_answer TEXT NOT NULL, question_id TEXT NOT NULL,
                predicted_class TEXT NOT NULL, confidence REAL NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL, reviewed_at TEXT, final_label TEXT, reviewer_id TEXT,
                question TEXT, reviewer_feedback TEXT, student_id TEXT)""")
            columns = {row[1] for row in c.execute("PRAGMA table_info(reviews)")}
            if "question" not in columns:
                c.execute("ALTER TABLE reviews ADD COLUMN question TEXT")
            if "reviewer_feedback" not in columns:
                c.execute("ALTER TABLE reviews ADD COLUMN reviewer_feedback TEXT")
            if "student_id" not in columns:
                c.execute("ALTER TABLE reviews ADD COLUMN student_id TEXT")

    def _rows(self, where="", args=()):
        with closing(sqlite3.connect(self.path)) as c:
            c.row_factory = sqlite3.Row
            return [dict(r) for r in c.execute(f"SELECT * FROM reviews {where} ORDER BY created_at, review_id", args)]

    def add(self, student_answer, question_id, predicted_class, confidence, question=None, student_id=None):
        self._check_add(student_answer, question_id, predicted_class, confidence)
        rid = uuid.uuid4().hex
        with closing(sqlite3.connect(self.path)) as c, c:
            c.execute("INSERT INTO reviews (review_id, student_answer, question_id, predicted_class, confidence, status, created_at, question, student_id) "
                      "VALUES (?,?,?,?,?,?,?,?,?)", (rid, student_answer, question_id, predicted_class, float(confidence), PENDING, _now(), question, student_id))
        return rid

    def get(self, review_id):
        r = self._rows("WHERE review_id = ?", (review_id,))
        if not r:
            raise KeyError(review_id)
        return r[0]

    def list_pending(self, limit=100):
        return self._rows("WHERE status = ?", (PENDING,))[:limit]

    def list_all(self):
        return self._rows()

    def resolve(self, review_id, final_label, reviewer_id=None, reviewer_feedback=None):
        self._check_label(final_label)
        with closing(sqlite3.connect(self.path)) as c, c:
            n = c.execute("UPDATE reviews SET status=?, final_label=?, reviewed_at=?, reviewer_id=?, reviewer_feedback=? WHERE review_id=? AND status=?",
                          (REVIEWED, final_label, _now(), reviewer_id, reviewer_feedback, review_id, PENDING)).rowcount
        if n == 0:
            self.get(review_id)  # KeyError if unknown
            raise ValueError(f"review {review_id} is already reviewed")
        return self.get(review_id)


class DynamoDBReviewStore(_Base):
    def __init__(self, table_name, valid_labels, dynamodb=None):
        super().__init__(valid_labels)
        import boto3
        self.table = (dynamodb or boto3.resource("dynamodb")).Table(table_name)

    @staticmethod
    def create_table(dynamodb, table_name):
        t = dynamodb.create_table(TableName=table_name, BillingMode="PAY_PER_REQUEST",
                                  KeySchema=[{"AttributeName": "review_id", "KeyType": "HASH"}],
                                  AttributeDefinitions=[{"AttributeName": "review_id", "AttributeType": "S"}])
        t.wait_until_exists()
        return t

    @staticmethod
    def _clean(item):
        item = dict(item)
        item["confidence"] = float(item["confidence"])
        item.setdefault("reviewed_at", None); item.setdefault("final_label", None); item.setdefault("reviewer_id", None)
        item.setdefault("question", None); item.setdefault("reviewer_feedback", None); item.setdefault("student_id", None)
        return item

    def add(self, student_answer, question_id, predicted_class, confidence, question=None, student_id=None):
        self._check_add(student_answer, question_id, predicted_class, confidence)
        rid = uuid.uuid4().hex
        item = dict(review_id=rid, student_answer=student_answer, question_id=question_id,
                    predicted_class=predicted_class, confidence=Decimal(str(round(float(confidence), 6))),
                    status=PENDING, created_at=_now())
        if question is not None:
            item["question"] = question
        if student_id is not None:
            item["student_id"] = student_id
        self.table.put_item(Item=item,
                            ConditionExpression="attribute_not_exists(review_id)")
        return rid

    def get(self, review_id):
        item = self.table.get_item(Key={"review_id": review_id}).get("Item")
        if item is None:
            raise KeyError(review_id)
        return self._clean(item)

    def list_all(self):
        items, kw = [], {}
        while True:
            r = self.table.scan(**kw)
            items += r["Items"]
            if "LastEvaluatedKey" not in r:
                break
            kw["ExclusiveStartKey"] = r["LastEvaluatedKey"]
        return sorted((self._clean(i) for i in items), key=lambda r: (r["created_at"], r["review_id"]))

    def list_pending(self, limit=100):
        from boto3.dynamodb.conditions import Key
        from botocore.exceptions import ClientError

        try:
            response = self.table.query(
                IndexName="status-created-index",
                KeyConditionExpression=Key("status").eq(PENDING),
                ScanIndexForward=True,
                Limit=int(limit),
            )
            return [self._clean(item) for item in response.get("Items", [])]
        except ClientError as exc:
            # Keep compatibility with older/test tables that have no status GSI.
            if exc.response.get("Error", {}).get("Code") not in {
                "ValidationException",
                "ResourceNotFoundException",
            }:
                raise
            return [r for r in self.list_all() if r["status"] == PENDING][:limit]

    def resolve(self, review_id, final_label, reviewer_id=None, reviewer_feedback=None):
        from botocore.exceptions import ClientError
        self._check_label(final_label)
        try:
            self.table.update_item(
                Key={"review_id": review_id},
                UpdateExpression="SET #s=:r, final_label=:l, reviewed_at=:t, reviewer_id=:who, reviewer_feedback=:f",
                ConditionExpression="attribute_exists(review_id) AND #s = :p",
                ExpressionAttributeNames={"#s": "status"},
                ExpressionAttributeValues={":r": REVIEWED, ":l": final_label, ":t": _now(), ":who": reviewer_id,
                                           ":f": reviewer_feedback, ":p": PENDING})
        except ClientError as e:
            if e.response["Error"]["Code"] != "ConditionalCheckFailedException":
                raise
            self.get(review_id)  # KeyError if unknown
            raise ValueError(f"review {review_id} is already reviewed")
        return self.get(review_id)
