"""Validate teacher-labeled answer intake and create a question-grouped holdout.

This prepares candidate CSVs only. It never merges data into the old dataset or retrains the model.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

import pandas as pd

from question_bank import BASE, QuestionBank

UNCERTAIN_LABEL = "uncertain"
HUMAN_ONLY_LABELS = {"incorrect", UNCERTAIN_LABEL}
INTAKE_COLUMNS = (
    "response_id", "question_id", "question", "response_type", "selected_option",
    "student_answer", "label", "source", "reviewer", "reviewed_at",
)
OUTPUT_COLUMNS = (
    "base_id", "concept", "question_id", "question", "correct_answer",
    "response_type", "selected_option", "student_answer", "label", "label_scope",
    "source", "reviewer", "reviewed_at",
)


def _normalized(value):
    return " ".join(str(value).split()).casefold()


def _answer_fingerprint(value):
    """Normalize punctuation and spacing so copied old responses cannot enter a new holdout."""
    return " ".join(re.findall(r"\w+", str(value).casefold(), flags=re.UNICODE))


def _has_personal_info(value):
    text = str(value)
    if re.search(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", text, flags=re.IGNORECASE):
        return True
    if re.search(r"\b(?:my name is|my name's|name\s*[:=])\s+[\w'-]+", text, flags=re.IGNORECASE):
        return True
    # A number-like span with at least nine digits is treated as a possible phone number.
    for match in re.finditer(r"(?<![A-Za-z0-9])\+?\d[\d\s().-]{7,}\d(?![A-Za-z0-9])", text):
        if len(re.sub(r"\D", "", match.group())) >= 9:
            return True
    return False


def _is_synthetic_source(value):
    markers = r"\b(?:synthetic|synthetically|generated|gpt|chatgpt|llm|genai|ai[\s_-]*generated)\b"
    return bool(re.search(markers, str(value), flags=re.IGNORECASE))


def _has_answer_content(value):
    tokens = re.findall(r"\w+", str(value), flags=re.UNICODE)
    if not tokens:
        return False
    # A lone letter is usually a typo or placeholder. Numeric answers remain allowed.
    return not (len(tokens) == 1 and len(tokens[0]) == 1 and tokens[0].isalpha())


def _project_training_checks():
    """Return the project's existing label-to-concept map and answer fingerprints."""
    path = BASE / "data" / "misconceptions.csv"
    if not path.exists():
        return {}, set()
    data = pd.read_csv(path, usecols=["label", "concept", "student_answer"], keep_default_na=False)
    label_concepts = {}
    for label, concept in data[["label", "concept"]].drop_duplicates().itertuples(index=False, name=None):
        label_concepts.setdefault(str(label), set()).add(_normalized(concept))
    answer_fingerprints = {
        _answer_fingerprint(answer) for answer in data["student_answer"]
        if _answer_fingerprint(answer)
    }
    return label_concepts, answer_fingerprints


def _parse_review_time(value):
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"reviewed_at must be an ISO date or timestamp, got {value!r}") from exc


def validate_and_split(frame, question_bank, allowed_labels, holdout_fraction=0.2, seed=42, include_human_only=False):
    """Return train-candidate rows, unseen-question holdout rows and an audit manifest."""
    allowed_labels = set(allowed_labels) | HUMAN_ONLY_LABELS
    missing = set(INTAKE_COLUMNS) - set(frame.columns)
    extra = set(frame.columns) - set(INTAKE_COLUMNS)
    if missing:
        raise ValueError(f"intake file is missing columns: {sorted(missing)}")
    if extra:
        raise ValueError(f"intake file has unsupported columns: {sorted(extra)}; do not include student identifiers")
    if not 0 < float(holdout_fraction) < 1:
        raise ValueError("holdout_fraction must be between 0 and 1")

    frame = frame.loc[:, INTAKE_COLUMNS].copy().fillna("")
    frame = frame.loc[frame.astype(str).apply(lambda row: any(v.strip() for v in row), axis=1)]
    if frame.empty:
        raise ValueError("intake file has no completed answer rows")

    label_concepts, existing_answer_fingerprints = _project_training_checks()
    response_ids = set()
    answer_keys = set()
    output_rows = []
    for row_number, row in enumerate(frame.to_dict(orient="records"), start=2):
        values = {key: str(row[key]).strip() for key in INTAKE_COLUMNS}
        missing_values = [key for key in INTAKE_COLUMNS if key not in {"selected_option", "student_answer"} and not values[key]]
        if missing_values:
            raise ValueError(f"row {row_number} is missing values: {missing_values}")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", values["response_id"]):
            raise ValueError(f"row {row_number} response_id must be an anonymous token (letters, numbers, _ or - only)")
        if _has_personal_info(values["response_id"]):
            raise ValueError(f"row {row_number} response_id contains personally identifying information")
        if values["response_id"] in response_ids:
            raise ValueError(f"duplicate response_id at row {row_number}: {values['response_id']}")
        response_ids.add(values["response_id"])
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", values["reviewer"]):
            raise ValueError(f"row {row_number} reviewer must be a pseudonymous token (letters, numbers, _ or - only)")
        if values["label"] not in allowed_labels:
            raise ValueError(f"row {row_number} has unsupported label {values['label']!r}")
        if values["label"] == "needs_review":
            raise ValueError(f"row {row_number}: needs_review is a model decision, not a human answer label")
        if _is_synthetic_source(values["source"]):
            raise ValueError(f"row {row_number} uses a synthetic or AI-generated source; keep it out of real response intake")
        _parse_review_time(values["reviewed_at"])

        item = question_bank.get(values["question_id"])
        if item is None:
            raise ValueError(f"row {row_number} references unknown or unapproved question_id {values['question_id']!r}")
        concepts_for_label = label_concepts.get(values["label"], set())
        if (values["label"] != "correct" and concepts_for_label
                and _normalized(item["concept"]) not in concepts_for_label):
            raise ValueError(
                f"row {row_number} label {values['label']!r} does not match question concept {item['concept']!r}"
            )
        if _normalized(values["question"]) != _normalized(item["question"]):
            raise ValueError(f"row {row_number} question text does not match question_id {values['question_id']!r}")
        response_type = values["response_type"].casefold()
        if response_type not in {"written", "mcq"}:
            raise ValueError(f"row {row_number} response_type must be written or mcq")
        if response_type != item.get("question_type", "written"):
            raise ValueError(f"row {row_number} response_type does not match the reviewed question type")
        selected_option = values["selected_option"].upper()
        student_answer = values["student_answer"]
        if response_type == "written":
            if not student_answer:
                raise ValueError(f"row {row_number} written answers need student_answer text")
            if selected_option:
                raise ValueError(f"row {row_number} written answers must leave selected_option blank")
        else:
            options = item.get("answer_options") or []
            option_keys = [chr(ord("A") + i) for i in range(len(options))]
            if selected_option not in option_keys:
                raise ValueError(f"row {row_number} selected_option must be one of {option_keys}")
            option_text = options[option_keys.index(selected_option)]
            student_answer = f"Selected option {selected_option}: {option_text}"
            if values["student_answer"]:
                student_answer += f". Explanation: {values['student_answer']}"
        if not _has_answer_content(student_answer):
            raise ValueError(f"row {row_number} student_answer must contain meaningful text")
        if _has_personal_info(student_answer):
            raise ValueError(f"row {row_number} student_answer contains personally identifying information")
        answer_fingerprint = _answer_fingerprint(student_answer)
        if answer_fingerprint in existing_answer_fingerprints:
            raise ValueError(f"row {row_number} duplicates an answer from the existing training dataset")
        answer_key = (values["question_id"], response_type, _normalized(selected_option), _normalized(student_answer))
        if answer_key in answer_keys:
            raise ValueError(f"duplicate answer for question_id {values['question_id']!r} at row {row_number}")
        answer_keys.add(answer_key)

        output_rows.append({
            "base_id": values["response_id"],
            "concept": item["concept"],
            "question_id": values["question_id"],
            "question": item["question"],
            "correct_answer": item["correct_answer"],
            "response_type": response_type,
            "selected_option": selected_option,
            "student_answer": student_answer,
            "label": values["label"],
            "label_scope": "human_only_outcome" if values["label"] in HUMAN_ONLY_LABELS else "model_class",
            "source": values["source"],
            "reviewer": values["reviewer"],
            "reviewed_at": values["reviewed_at"],
        })

    prepared = pd.DataFrame(output_rows, columns=OUTPUT_COLUMNS)
    holdout_ids = set()
    concepts_without_holdout = []
    question_groups = prepared.groupby("concept", sort=True)
    for concept, concept_rows in question_groups:
        question_ids = sorted(concept_rows["question_id"].unique())
        if len(question_ids) < 2:
            concepts_without_holdout.append(concept)
            continue
        n_holdout = min(len(question_ids) - 1, max(1, int(len(question_ids) * holdout_fraction + 0.999999)))
        ranked = sorted(
            question_ids,
            key=lambda question_id: hashlib.sha256(f"{seed}\0{concept}\0{question_id}".encode("utf-8")).hexdigest(),
        )
        holdout_ids.update(ranked[:n_holdout])

    is_holdout = prepared["question_id"].isin(holdout_ids)
    model_rows = prepared.loc[prepared["label_scope"].eq("model_class")]
    model_holdout_mask = model_rows["question_id"].isin(holdout_ids)
    train = model_rows.loc[~model_holdout_mask, OUTPUT_COLUMNS].reset_index(drop=True)
    holdout = model_rows.loc[model_holdout_mask, OUTPUT_COLUMNS].reset_index(drop=True)
    human_only = prepared.loc[prepared["label_scope"].eq("human_only_outcome"), OUTPUT_COLUMNS].reset_index(drop=True)

    train_labels = set(train["label"])
    holdout_labels = set(holdout["label"])
    all_label_counts = prepared["label"].value_counts().sort_index()
    source_counts = []
    for source, source_rows in prepared.groupby("source", sort=True):
        source_counts.append({
            "source": str(source),
            "responses": int(len(source_rows)),
            "model_class_responses": int(source_rows["label_scope"].eq("model_class").sum()),
            "human_only_outcomes": int(source_rows["label_scope"].eq("human_only_outcome").sum()),
            "question_ids": int(source_rows["question_id"].nunique()),
        })
    per_concept = []
    for concept, concept_rows in prepared.groupby("concept", sort=True):
        concept_model = concept_rows.loc[concept_rows["label_scope"].eq("model_class")]
        concept_model_train = concept_model.loc[~concept_model["question_id"].isin(holdout_ids)]
        concept_model_holdout = concept_model.loc[concept_model["question_id"].isin(holdout_ids)]
        per_concept.append({
            "concept": str(concept),
            "responses": int(len(concept_rows)),
            "question_ids": sorted(concept_rows["question_id"].unique().tolist()),
            "model_class_responses": int(len(concept_model)),
            "train_model_responses": int(len(concept_model_train)),
            "holdout_model_responses": int(len(concept_model_holdout)),
            "human_only_outcomes": int(len(concept_rows) - len(concept_model)),
        })
    quality_warnings = []
    if concepts_without_holdout:
        quality_warnings.append("Some concepts have fewer than two question IDs and cannot contribute to the unseen-question holdout.")
    if holdout_labels - train_labels:
        quality_warnings.append("Some model labels occur only in the question holdout and are unavailable in its training candidate.")
    if train_labels - holdout_labels:
        quality_warnings.append("Some model labels have no examples in the question holdout.")
    if len(train) == 0:
        quality_warnings.append("No model-class responses remain in the training candidate.")
    if len(holdout) == 0:
        quality_warnings.append("No model-class responses were assigned to the question holdout.")

    manifest = {
        "seed": int(seed),
        "holdout_fraction_target": float(holdout_fraction),
        "split_unit": "question_id within concept",
        "train_rows": len(train),
        "holdout_rows": len(holdout),
        "validated_rows": len(prepared),
        "model_class_rows": int(prepared["label_scope"].eq("model_class").sum()),
        "human_only_outcome_rows": len(human_only),
        "human_only_labels": sorted(HUMAN_ONLY_LABELS),
        "human_only_label_counts": {
            str(k): int(v) for k, v in prepared.loc[
                prepared["label_scope"].eq("human_only_outcome"), "label"
            ].value_counts().sort_index().items()
        },
        "all_validated_label_counts": {str(k): int(v) for k, v in all_label_counts.items()},
        "source_counts": source_counts,
        "pseudonymous_reviewer_count": int(prepared["reviewer"].nunique()),
        "train_question_ids": sorted(train["question_id"].unique()),
        "holdout_question_ids": sorted(holdout["question_id"].unique()),
        "concepts_without_question_holdout": concepts_without_holdout,
        "per_concept_split_coverage": per_concept,
        "train_label_counts": {str(k): int(v) for k, v in train["label"].value_counts().sort_index().items()},
        "holdout_label_counts": {str(k): int(v) for k, v in holdout["label"].value_counts().sort_index().items()},
        "holdout_only_model_labels": sorted(holdout_labels - train_labels),
        "train_only_model_labels": sorted(train_labels - holdout_labels),
        "question_ids_disjoint": set(train["question_id"]).isdisjoint(set(holdout["question_id"])),
        "response_groups_disjoint": set(train["base_id"]).isdisjoint(set(holdout["base_id"])),
        "quality_warnings": quality_warnings,
        "provenance_boundary": (
            "source, reviewer, and reviewed_at are submitter-provided claims retained for traceability; "
            "the validator cannot independently verify classroom origin, consent, or the reviewer's identity."
        ),
        "note": (
            "Validated intake only. Model train/holdout candidates contain only existing model classes. "
            "Generic incorrect and uncertain outcomes are separated and must not be treated as classifier classes. "
            "No model training or production artifact changes were performed."
        ),
    }
    if include_human_only:
        return train, holdout, human_only, manifest
    return train, holdout, manifest


def prepare_files(input_path, output_dir, question_bank=None, allowed_labels=None, holdout_fraction=0.2, seed=42, overwrite=False):
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    bank = question_bank or QuestionBank.from_dataset()
    if allowed_labels is None:
        config = json.loads((BASE / "results" / "threshold.json").read_text(encoding="utf-8"))
        allowed_labels = config["classes"]
    frame = pd.read_csv(input_path, keep_default_na=False)
    train, holdout, human_only, manifest = validate_and_split(
        frame, bank, allowed_labels, holdout_fraction=holdout_fraction, seed=seed,
        include_human_only=True,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "train_candidate.csv": train,
        "question_holdout.csv": holdout,
        "human_only_outcomes.csv": human_only,
    }
    existing = [name for name in [*outputs, "split_manifest.json"] if (output_dir / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"refusing to overwrite existing intake outputs: {sorted(existing)}; "
            "choose a new --output-dir or explicitly pass --overwrite"
        )
    for name, output in outputs.items():
        output.to_csv(output_dir / name, index=False)
    (output_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="CSV copied from data/labeled_answer_intake_template.csv and completed by a teacher")
    parser.add_argument("--output-dir", default=str(BASE / "data" / "intake_prepared"))
    parser.add_argument("--holdout-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="replace existing generated intake outputs")
    args = parser.parse_args()
    manifest = prepare_files(args.input, args.output_dir, holdout_fraction=args.holdout_fraction, seed=args.seed, overwrite=args.overwrite)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
