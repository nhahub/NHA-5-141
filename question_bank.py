"""Question-bank adapter built from the project's existing reviewed question data."""
from pathlib import Path

import pandas as pd

from question_validation import validate_question

BASE = Path(__file__).resolve().parent


class QuestionBank:
    def __init__(self, questions):
        normalized = []
        for item in questions:
            value = dict(item)
            value.setdefault("question_type", "written")
            value.setdefault("answer_options", [])
            value.setdefault("correct_option", None)
            normalized.append(value)
        self._questions = {item["question_id"]: item for item in normalized}
        if len(self._questions) != len(questions):
            raise ValueError("question_id values must be unique")

    @classmethod
    def from_dataset(cls, path=None, reviewed_path=None):
        """Build the bank from existing prompts, then apply teacher-reviewed metadata and new questions."""
        dataset_path = Path(path) if path else BASE / "data" / "misconceptions.csv"
        data = pd.read_csv(dataset_path)
        required = {"question_id", "question", "correct_answer", "concept", "label"}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"question dataset is missing fields: {sorted(missing)}")

        questions = []
        for question_id, rows in data.groupby("question_id", sort=True):
            row = rows.iloc[0]
            prompt = str(row["question"])
            normalized = prompt.casefold()
            activity_type = (
                "contrastive" if any(term in normalized for term in ("difference between", "compare", "versus", " vs "))
                else "practice"
            )
            questions.append({
                "question_id": str(question_id),
                "concept": str(row["concept"]),
                "question": prompt,
                "correct_answer": str(row["correct_answer"]),
                "rubric": str(row["correct_answer"]),
                "question_type": "written",
                "answer_options": [],
                "correct_option": None,
                # Dataset question numbering is not a reviewed difficulty rating.
                "difficulty": None,
                "difficulty_reviewed": False,
                "activity_type": activity_type,
                "source": str(row.get("source", "project_dataset")),
            })

        metadata_path = Path(reviewed_path) if reviewed_path else dataset_path.parent / "question_bank_reviewed.csv"
        if metadata_path.exists():
            questions = cls._apply_reviewed_metadata(questions, data, metadata_path)
        return cls(questions)

    @classmethod
    def from_question_template(cls, path):
        """Load prompt-only question-bank rows for serverless packaging without student-response data."""
        import json

        data = pd.read_csv(path, keep_default_na=False)
        required = {"question_id", "concept", "question", "correct_answer", "rubric", "question_type",
                    "answer_options", "correct_option", "difficulty", "difficulty_reviewed", "activity_type", "source"}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"question-bank template is missing fields: {sorted(missing)}")

        items = []
        for row_number, row in data.iterrows():
            question_id = str(row["question_id"]).strip()
            if not question_id:
                continue
            concept = str(row["concept"]).strip()
            prompt = " ".join(str(row["question"]).split())
            answer = " ".join(str(row["correct_answer"]).split())
            source = str(row["source"]).strip()
            reviewed = str(row["difficulty_reviewed"]).strip().casefold() in {"true", "yes", "1", "approved"}
            if not reviewed and source != "existing_project_dataset":
                continue  # new/draft prompts are not shipped to a deployment image
            if not concept or not prompt or not answer:
                raise ValueError(f"question-bank row {row_number + 2} needs concept, question and correct_answer")
            question_type = str(row["question_type"]).strip().casefold() or "written"
            activity_type = str(row["activity_type"]).strip().casefold()
            if not activity_type:
                normalized = prompt.casefold()
                activity_type = (
                    "contrastive" if any(term in normalized for term in ("difference between", "compare", "versus", " vs "))
                    else "practice"
                )
            answer_options = []
            correct_option = str(row["correct_option"]).strip().upper() or None
            if question_type == "mcq":
                if not reviewed:
                    continue
                try:
                    answer_options = json.loads(str(row["answer_options"]))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"reviewed MCQ {question_id} has invalid answer_options JSON") from exc
                if not isinstance(answer_options, list) or not 2 <= len(answer_options) <= 6:
                    raise ValueError(f"reviewed MCQ {question_id} has invalid options or correct_option")
                keys = [chr(ord("A") + i) for i in range(len(answer_options))]
                if correct_option not in keys:
                    raise ValueError(f"reviewed MCQ {question_id} has invalid options or correct_option")
                if " ".join(answer_options[keys.index(correct_option)].split()).casefold() != answer.casefold():
                    raise ValueError(f"reviewed MCQ {question_id} correct_answer does not match correct_option")
            elif question_type != "written":
                raise ValueError(f"question-bank row {row_number + 2} question_type must be written or mcq")
            difficulty = None
            if reviewed:
                try:
                    value = float(row["difficulty"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"reviewed question {question_id} needs difficulty from 1 to 5") from exc
                if not value.is_integer() or int(value) not in range(1, 6):
                    raise ValueError(f"reviewed question {question_id} needs difficulty from 1 to 5")
                difficulty = int(value)
            candidate = {
                "question_id": question_id, "concept": concept, "question": prompt,
                "correct_answer": answer, "rubric": str(row["rubric"]).strip() or answer,
                "question_type": question_type, "answer_options": answer_options,
                "correct_option": correct_option, "difficulty": difficulty,
                "difficulty_reviewed": reviewed, "activity_type": activity_type, "source": source,
            }
            validation_errors = validate_question(candidate, items)
            if validation_errors:
                raise ValueError(
                    f"question-bank row {row_number + 2} failed validation: "
                    + "; ".join(validation_errors)
                )
            items.append(candidate)
        return cls(items)

    @staticmethod
    def _apply_reviewed_metadata(questions, dataset, metadata_path):
        required = {
            "question_id", "concept", "question", "correct_answer", "rubric", "question_type",
            "answer_options", "correct_option", "difficulty",
            "difficulty_reviewed", "activity_type", "source", "reviewer", "reviewed_at",
        }
        metadata = pd.read_csv(metadata_path, keep_default_na=False)
        missing = required - set(metadata.columns)
        if missing:
            raise ValueError(f"reviewed question bank is missing fields: {sorted(missing)}")

        by_id = {item["question_id"]: dict(item) for item in questions}
        known_concepts = set(dataset["concept"].astype(str))
        allowed_activities = {"practice", "concept_check", "application", "contrastive"}
        seen_metadata_ids = set()

        for row_number, row in metadata.iterrows():
            question_id = str(row["question_id"]).strip()
            if not question_id and not str(row["difficulty_reviewed"]).strip():
                continue  # empty template slot
            reviewed = str(row["difficulty_reviewed"]).strip().casefold() in {"true", "yes", "1", "approved"}
            if not reviewed:
                continue  # draft rows never enter the live bank
            if not question_id:
                raise ValueError(f"reviewed question row {row_number + 2} needs a question_id")
            if question_id in seen_metadata_ids:
                raise ValueError(f"duplicate question_id in reviewed bank: {question_id}")
            seen_metadata_ids.add(question_id)

            concept = str(row["concept"]).strip()
            prompt = " ".join(str(row["question"]).split())
            answer = " ".join(str(row["correct_answer"]).split())
            rubric = " ".join(str(row["rubric"]).split())
            activity = str(row["activity_type"]).strip().casefold()
            question_type = str(row["question_type"]).strip().casefold()
            options_raw = str(row["answer_options"]).strip()
            correct_option = str(row["correct_option"]).strip().upper()
            source = str(row["source"]).strip()
            reviewer = str(row["reviewer"]).strip()
            reviewed_at = str(row["reviewed_at"]).strip()
            try:
                difficulty_number = float(row["difficulty"])
            except (TypeError, ValueError):
                raise ValueError(f"reviewed question {question_id} needs an integer difficulty from 1 to 5")
            if not difficulty_number.is_integer():
                raise ValueError(f"reviewed question {question_id} needs an integer difficulty from 1 to 5")
            difficulty = int(difficulty_number)
            if difficulty not in range(1, 6):
                raise ValueError(f"reviewed question {question_id} difficulty must be from 1 to 5")
            if concept not in known_concepts:
                raise ValueError(f"reviewed question {question_id} has unknown concept: {concept}")
            if not prompt or not answer or not rubric or not source or not reviewer or not reviewed_at:
                raise ValueError(f"reviewed question {question_id} is missing prompt, answer, rubric, source, reviewer, or reviewed_at")
            if activity not in allowed_activities:
                raise ValueError(f"reviewed question {question_id} activity_type must be one of {sorted(allowed_activities)}")
            if question_type not in {"written", "mcq"}:
                raise ValueError(f"reviewed question {question_id} question_type must be written or mcq")
            if question_type == "mcq":
                import json

                try:
                    options = json.loads(options_raw)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"reviewed MCQ {question_id} answer_options must be a JSON array of option texts") from exc
                if not isinstance(options, list) or not 2 <= len(options) <= 6 or not all(isinstance(x, str) and x.strip() for x in options):
                    raise ValueError(f"reviewed MCQ {question_id} needs 2 to 6 non-empty answer options")
                option_keys = [chr(ord("A") + i) for i in range(len(options))]
                if correct_option not in option_keys:
                    raise ValueError(f"reviewed MCQ {question_id} correct_option must be one of {option_keys}")
                if " ".join(options[option_keys.index(correct_option)].split()).casefold() != answer.casefold():
                    raise ValueError(f"reviewed MCQ {question_id} correct_answer must match its correct_option text")
            else:
                options = []
                if options_raw or correct_option:
                    raise ValueError(f"reviewed written question {question_id} must not include MCQ options")

            candidate = {
                "question_id": question_id, "concept": concept, "question": prompt,
                "correct_answer": answer, "rubric": rubric, "question_type": question_type,
                "answer_options": options, "correct_option": correct_option or None,
            }
            validation_errors = validate_question(candidate, by_id.values())
            if validation_errors:
                raise ValueError(
                    f"reviewed question {question_id} failed validation: "
                    + "; ".join(validation_errors)
                )

            existing = by_id.get(question_id)
            if existing is not None:
                same_prompt = " ".join(existing["question"].split()).casefold() == prompt.casefold()
                if existing["concept"] != concept or not same_prompt:
                    raise ValueError(f"reviewed metadata for {question_id} cannot change its existing concept or prompt")
                existing.update({
                    "correct_answer": answer,
                    "rubric": rubric,
                    "question_type": question_type,
                    "answer_options": options,
                    "correct_option": correct_option or None,
                    "difficulty": difficulty,
                    "difficulty_reviewed": True,
                    "activity_type": activity,
                    "source": source,
                    "reviewer": reviewer,
                    "reviewed_at": reviewed_at,
                })
            else:
                by_id[question_id] = {
                    "question_id": question_id,
                    "concept": concept,
                    "question": prompt,
                    "correct_answer": answer,
                    "rubric": rubric,
                    "question_type": question_type,
                    "answer_options": options,
                    "correct_option": correct_option or None,
                    "difficulty": difficulty,
                    "difficulty_reviewed": True,
                    "activity_type": activity,
                    "source": source,
                    "reviewer": reviewer,
                    "reviewed_at": reviewed_at,
                }

        return list(by_id.values())

    def get(self, question_id):
        return self._questions.get(str(question_id))

    def questions(self):
        return sorted(
            (dict(item) for item in self._questions.values()),
            key=lambda item: (item["concept"], item["question_id"]),
        )

    def for_concept(self, concept):
        return [item for item in self.questions() if item["concept"] == concept]
