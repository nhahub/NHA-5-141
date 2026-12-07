"""Local, file-backed student attempt history for the interactive demo."""
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class SQLiteLearnerStore:
    """Persist demo activity and mastery evidence from confident outcomes or teacher labels."""

    def __init__(self, path):
        self.path = str(path)
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS attempts (
                attempt_id TEXT PRIMARY KEY, student_id TEXT NOT NULL, question_id TEXT NOT NULL,
                question TEXT NOT NULL, concept TEXT, student_answer TEXT NOT NULL, predicted_class TEXT NOT NULL,
                decision TEXT NOT NULL, confidence REAL NOT NULL, tau REAL NOT NULL,
                mastery_eligible INTEGER NOT NULL DEFAULT 0,
                student_feedback TEXT, review_id TEXT UNIQUE, final_label TEXT, reviewer_feedback TEXT,
                created_at TEXT NOT NULL, reviewed_at TEXT)""")
            columns = {row[1] for row in conn.execute("PRAGMA table_info(attempts)")}
            if "concept" not in columns:
                conn.execute("ALTER TABLE attempts ADD COLUMN concept TEXT")
            if "mastery_eligible" not in columns:
                conn.execute("ALTER TABLE attempts ADD COLUMN mastery_eligible INTEGER NOT NULL DEFAULT 0")

    def record_attempt(self, student_id, question_id, question, student_answer, result, concept=None):
        student_id = str(student_id).strip()
        if not student_id:
            raise ValueError("student_id is required")
        if not str(question).strip() or not str(student_answer).strip():
            raise ValueError("question and student_answer are required")
        attempt_id = uuid.uuid4().hex
        student_feedback = result.get("hint") or result.get("student_message")
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute(
                """INSERT INTO attempts (
                    attempt_id, student_id, question_id, question, concept, student_answer, predicted_class,
                    decision, confidence, tau, mastery_eligible, student_feedback, review_id, created_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (attempt_id, student_id, question_id, question, concept, student_answer,
                 result["predicted"], result["decision"], float(result["confidence"]),
                 float(result["tau"]), int(bool(result.get("update_mastery")) and result["decision"] in ("accept_correct", "misconception_hint")),
                 student_feedback, result.get("review_id"), _now()),
            )
        return attempt_id

    def list_for_student(self, student_id, limit=50):
        with closing(sqlite3.connect(self.path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM attempts WHERE student_id=? ORDER BY created_at DESC, attempt_id DESC LIMIT ?",
                (str(student_id).strip(), int(limit)),
            )
            return [dict(row) for row in rows]

    def concept_attempts(self, student_id, concept, limit=50):
        with closing(sqlite3.connect(self.path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """SELECT * FROM attempts WHERE student_id=? AND concept=?
                   ORDER BY created_at DESC, attempt_id DESC LIMIT ?""",
                (str(student_id).strip(), str(concept), int(limit)),
            )
            return [dict(row) for row in rows]

    def get_mastery(self, student_id, concept):
        rows = self.concept_attempts(student_id, concept, limit=10000)
        # Confident accepts count positively; confident misconception hints count negatively.
        # Teacher labels on needs_review rows count only after the teacher resolves them.
        evidence = [
            row for row in rows
            if row["mastery_eligible"] or row["decision"] == "misconception_hint" or row["final_label"] is not None
        ]
        correct = sum(
            row["final_label"] == "correct"
            if row["final_label"] is not None
            else row["decision"] == "accept_correct" and bool(row["mastery_eligible"])
            for row in evidence
        )
        return {
            "student_id": str(student_id).strip(),
            "concept": concept,
            "correct_evidence": int(correct),
            "total_evidence": len(evidence),
            "score": correct / len(evidence) if evidence else None,
        }

    def list_mastery(self, student_id):
        attempts = self.list_for_student(student_id, limit=10000)
        concepts = sorted({row["concept"] for row in attempts if row["concept"]})
        return [self.get_mastery(student_id, concept) for concept in concepts]

    def apply_teacher_review(self, review):
        """Copy the saved human outcome to the matching student attempt, if it came from this demo."""
        review_id = review.get("review_id")
        if not review_id:
            return False
        with closing(sqlite3.connect(self.path)) as conn, conn:
            current = conn.execute(
                "SELECT final_label FROM attempts WHERE review_id=?", (review_id,)
            ).fetchone()
            if current is None or current[0] is not None:
                return False
            updated = conn.execute(
                """UPDATE attempts SET final_label=?, reviewer_feedback=?, reviewed_at=?
                   WHERE review_id=? AND final_label IS NULL""",
                (review.get("final_label"), review.get("reviewer_feedback"),
                 review.get("reviewed_at"), review_id),
            ).rowcount
        return updated > 0


class DynamoDBLearnerStore:
    """DynamoDB-backed attempt history implementing SQLiteLearnerStore's interface."""

    REVIEW_INDEX = "review_id-index"

    def __init__(self, table_name, dynamodb=None):
        import boto3

        self.table = (dynamodb or boto3.resource("dynamodb")).Table(table_name)

    @staticmethod
    def _to_python(item):
        from decimal import Decimal

        result = dict(item)
        for key in ("confidence", "tau"):
            if isinstance(result.get(key), Decimal):
                result[key] = float(result[key])
        for key in ("concept", "student_feedback", "review_id", "final_label", "reviewer_feedback", "reviewed_at"):
            result.setdefault(key, None)
        result.setdefault("mastery_eligible", 0)
        return result

    def record_attempt(self, student_id, question_id, question, student_answer, result, concept=None):
        from decimal import Decimal

        student_id = str(student_id).strip()
        if not student_id:
            raise ValueError("student_id is required")
        if not str(question).strip() or not str(student_answer).strip():
            raise ValueError("question and student_answer are required")
        attempt_id = uuid.uuid4().hex
        created_at = _now()
        item = {
            "student_id": student_id,
            "attempt_key": f"{created_at}#{attempt_id}",
            "attempt_id": attempt_id,
            "question_id": str(question_id),
            "question": str(question),
            "student_answer": str(student_answer),
            "predicted_class": str(result["predicted"]),
            "decision": str(result["decision"]),
            "confidence": Decimal(str(float(result["confidence"]))),
            "tau": Decimal(str(float(result["tau"]))),
            "mastery_eligible": int(
                bool(result.get("update_mastery"))
                and result["decision"] in ("accept_correct", "misconception_hint")
            ),
            "created_at": created_at,
        }
        if concept is not None:
            item["concept"] = str(concept)
        feedback = result.get("hint") or result.get("student_message")
        if feedback:
            item["student_feedback"] = str(feedback)
        if result.get("review_id"):
            item["review_id"] = str(result["review_id"])
        self.table.put_item(Item=item, ConditionExpression="attribute_not_exists(attempt_key)")
        return attempt_id

    def list_for_student(self, student_id, limit=50):
        from boto3.dynamodb.conditions import Key

        limit = max(0, int(limit))
        if limit == 0:
            return []
        args = {
            "KeyConditionExpression": Key("student_id").eq(str(student_id).strip()),
            "ScanIndexForward": False,
        }
        items = []
        while len(items) < limit:
            args["Limit"] = min(1000, limit - len(items))
            response = self.table.query(**args)
            items.extend(response.get("Items", []))
            last_key = response.get("LastEvaluatedKey")
            if not last_key:
                break
            args["ExclusiveStartKey"] = last_key
        return [self._to_python(item) for item in items[:limit]]

    def concept_attempts(self, student_id, concept, limit=50):
        rows = self.list_for_student(student_id, limit=10000)
        return [row for row in rows if row.get("concept") == str(concept)][:int(limit)]

    def get_mastery(self, student_id, concept):
        rows = self.concept_attempts(student_id, concept, limit=10000)
        evidence = [
            row for row in rows
            if row["mastery_eligible"] or row["decision"] == "misconception_hint" or row["final_label"] is not None
        ]
        correct = sum(
            row["final_label"] == "correct"
            if row["final_label"] is not None
            else row["decision"] == "accept_correct" and bool(row["mastery_eligible"])
            for row in evidence
        )
        return {
            "student_id": str(student_id).strip(),
            "concept": concept,
            "correct_evidence": int(correct),
            "total_evidence": len(evidence),
            "score": correct / len(evidence) if evidence else None,
        }

    def list_mastery(self, student_id):
        attempts = self.list_for_student(student_id, limit=10000)
        concepts = sorted({row["concept"] for row in attempts if row.get("concept")})
        return [self.get_mastery(student_id, concept) for concept in concepts]

    def apply_teacher_review(self, review):
        from boto3.dynamodb.conditions import Key
        from botocore.exceptions import ClientError

        review_id = review.get("review_id")
        if not review_id:
            return False
        response = self.table.query(
            IndexName=self.REVIEW_INDEX,
            KeyConditionExpression=Key("review_id").eq(str(review_id)),
            Limit=1,
        )
        items = response.get("Items", [])
        if not items or items[0].get("final_label") is not None:
            return False
        item = items[0]
        names = {"#label": "final_label", "#reviewed": "reviewed_at"}
        values = {":label": str(review["final_label"]), ":reviewed": review.get("reviewed_at") or _now()}
        expression = "SET #label=:label, #reviewed=:reviewed"
        if review.get("reviewer_feedback") is not None:
            names["#feedback"] = "reviewer_feedback"
            values[":feedback"] = str(review["reviewer_feedback"])
            expression += ", #feedback=:feedback"
        try:
            self.table.update_item(
                Key={"student_id": item["student_id"], "attempt_key": item["attempt_key"]},
                UpdateExpression=expression,
                ConditionExpression="attribute_not_exists(#label)",
                ExpressionAttributeNames=names,
                ExpressionAttributeValues=values,
            )
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException":
                return False
            raise
        return True
