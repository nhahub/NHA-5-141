"""Create a prompt-only Lambda question-bank artifact (no student response rows)."""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from question_bank import BASE, QuestionBank


def build(output_path=None):
    output_path = Path(output_path or BASE / "aws" / "packaged_question_bank.csv")
    bank = QuestionBank.from_dataset()
    rows = []
    for item in bank.questions():
        reviewed = bool(item.get("difficulty_reviewed"))
        rows.append({
            "question_id": item["question_id"],
            "concept": item["concept"],
            "question": item["question"],
            "correct_answer": item["correct_answer"],
            "rubric": item.get("rubric") or item["correct_answer"],
            "question_type": item.get("question_type", "written"),
            "answer_options": json.dumps(item.get("answer_options") or [], ensure_ascii=False),
            "correct_option": item.get("correct_option") or "",
            "difficulty": item.get("difficulty") if reviewed else "",
            "difficulty_reviewed": str(reviewed).lower(),
            "activity_type": item["activity_type"],
            "source": item.get("source") if reviewed else "existing_project_dataset",
            "reviewer": item.get("reviewer", "") if reviewed else "",
            "reviewed_at": item.get("reviewed_at", "") if reviewed else "",
        })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    return output_path, len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(BASE / "aws" / "packaged_question_bank.csv"))
    args = parser.parse_args()
    path, count = build(args.output)
    print(f"Wrote {count} prompt-only questions to {path}")
