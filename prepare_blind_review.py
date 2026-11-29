#!/usr/bin/env python3
"""Create two blinded, independently shuffled annotation packets for Adaptive Tutor AI.

Place this file at <project_root>/scripts/prepare_blind_review.py and run:
    python scripts/prepare_blind_review.py --root .

The script reads the existing 200-row synthetic review sample and questions bank.
It validates the expected sample design, hides the generated labels/rationales/evidence,
joins question context, and writes two separate reviewer CSVs. It never edits source data.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

EXPECTED_CORRECTNESS = {
    "correct",
    "partially_correct",
    "incorrect",
    "insufficient_evidence",
    "off_topic",
}
EXPECTED_CONCEPTS = {"GD_01", "OG_01", "RC_01", "TV_01"}
EXPECTED_ROWS = 200
EXPECTED_PER_CONCEPT = 50
EXPECTED_PER_CONCEPT_CLASS = 10
GUIDELINE_VERSION = "1.0"

OUTPUT_COLUMNS = [
    "review_item_order",
    "response_id",
    "question_id",
    "concept_id",
    "question_text",
    "reference_answer",
    "expected_key_points",
    "student_answer",
    "annotator_id",
    "annotation_guideline_version",
    "annotator_correctness_label",
    "annotator_correctness_rationale",
    "annotator_diagnosis_status",
    "annotator_primary_misconception_id",
    "annotator_secondary_misconception_ids",
    "annotator_primary_evidence_span",
    "annotator_secondary_evidence_spans",
    "annotator_correct_reasoning_span",
    "annotator_confidence",
    "annotator_notes",
]

# Source columns deliberately not copied to reviewer packets.
HIDDEN_SOURCE_COLUMNS = [
    "correctness_label",
    "primary_misconception_id",
    "diagnosis_status",
    "evidence_span",
    "correct_reasoning_span",
    "secondary_misconception_ids",
    "diagnosis_rationale",
    "review_status",
    "annotator_1_label",
    "annotator_2_label",
    "adjudicated_label",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=OUTPUT_COLUMNS,
            extrasaction="raise",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def fail(message: str) -> "NoReturn":  # type: ignore[name-defined]
    raise SystemExit(f"ERROR: {message}")


def validate_source(sample: list[dict[str, str]], questions: list[dict[str, str]]) -> None:
    if len(sample) != EXPECTED_ROWS:
        fail(f"Expected {EXPECTED_ROWS} sample rows; found {len(sample)}.")

    if not sample:
        fail("Review sample is empty.")

    sample_required = {
        "response_id", "question_id", "concept_id", "student_answer",
        "correctness_label", "response_origin", "review_status",
        "annotator_1_label", "annotator_2_label", "adjudicated_label",
    }
    question_required = {
        "question_id", "concept_id", "question_text", "reference_answer",
        "expected_key_points",
    }

    missing_sample = sample_required - set(sample[0])
    missing_questions = question_required - set(questions[0] if questions else [])
    if missing_sample:
        fail(f"Review sample missing columns: {sorted(missing_sample)}")
    if missing_questions:
        fail(f"Question bank missing columns: {sorted(missing_questions)}")

    response_ids = [r["response_id"] for r in sample]
    if any(not x.strip() for x in response_ids) or len(set(response_ids)) != len(response_ids):
        fail("response_id values must be non-empty and unique.")

    question_map = {q["question_id"]: q for q in questions}
    if len(question_map) != len(questions):
        fail("Question bank contains duplicate question_id values.")

    if set(r["concept_id"] for r in sample) != EXPECTED_CONCEPTS:
        fail("Sample concept IDs do not match the expected four concepts.")

    concept_counts: dict[str, int] = {}
    stratum_counts: dict[tuple[str, str], int] = {}

    for row in sample:
        if row["correctness_label"] not in EXPECTED_CORRECTNESS:
            fail(f"Unexpected correctness label in source sample: {row['correctness_label']!r}")
        if row["response_origin"] != "synthetic_procedural":
            fail("This version of the script expects all 200 source rows to be synthetic_procedural.")
        if row["review_status"] != "pending_human_review":
            fail("Expected all source rows to have review_status=pending_human_review.")
        for col in ("annotator_1_label", "annotator_2_label", "adjudicated_label"):
            if row[col].strip():
                fail(f"Source review field {col} is not empty for {row['response_id']}.")

        concept_counts[row["concept_id"]] = concept_counts.get(row["concept_id"], 0) + 1
        key = (row["concept_id"], row["correctness_label"])
        stratum_counts[key] = stratum_counts.get(key, 0) + 1

        q = question_map.get(row["question_id"])
        if q is None:
            fail(f"No question-bank record for {row['question_id']}.")
        if q["concept_id"] != row["concept_id"]:
            fail(f"Concept mismatch for {row['response_id']} / {row['question_id']}.")
        if not row["student_answer"].strip():
            fail(f"Empty student_answer in sample row {row['response_id']}.")
        try:
            points = json.loads(q["expected_key_points"])
        except Exception as exc:
            fail(f"Invalid expected_key_points JSON for {row['question_id']}: {exc}")
        if not isinstance(points, list) or not points or not all(isinstance(x, str) for x in points):
            fail(f"expected_key_points must be a non-empty JSON list of strings for {row['question_id']}.")

    if concept_counts != {c: EXPECTED_PER_CONCEPT for c in EXPECTED_CONCEPTS}:
        fail(f"Unexpected concept counts: {concept_counts}")

    expected_strata = {
        (concept, label): EXPECTED_PER_CONCEPT_CLASS
        for concept in EXPECTED_CONCEPTS
        for label in EXPECTED_CORRECTNESS
    }
    if stratum_counts != expected_strata:
        fail("The sample no longer matches its documented stratified design (10 per concept x correctness class).")


def build_packet(
    sample: list[dict[str, str]],
    question_map: dict[str, dict[str, str]],
    annotator_id: str,
    seed: int,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for src in sample:
        q = question_map[src["question_id"]]
        rows.append({
            "review_item_order": "",
            "response_id": src["response_id"],
            "question_id": src["question_id"],
            "concept_id": src["concept_id"],
            "question_text": q["question_text"],
            "reference_answer": q["reference_answer"],
            "expected_key_points": q["expected_key_points"],
            "student_answer": src["student_answer"],
            "annotator_id": annotator_id,
            "annotation_guideline_version": GUIDELINE_VERSION,
            "annotator_correctness_label": "",
            "annotator_correctness_rationale": "",
            "annotator_diagnosis_status": "",
            "annotator_primary_misconception_id": "",
            "annotator_secondary_misconception_ids": "[]",
            "annotator_primary_evidence_span": "",
            "annotator_secondary_evidence_spans": "[]",
            "annotator_correct_reasoning_span": "",
            "annotator_confidence": "",
            "annotator_notes": "",
        })

    random.Random(seed).shuffle(rows)
    for i, row in enumerate(rows, start=1):
        row["review_item_order"] = str(i)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare blinded human review packets for Adaptive Tutor AI.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--sample", type=Path, default=None)
    parser.add_argument("--questions", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=240517)
    parser.add_argument("--force", action="store_true", help="Replace existing output packet files.")
    args = parser.parse_args()

    root = args.root.resolve()
    sample_path = (args.sample or (root / "data/templates/human_review_sample_200.csv")).resolve()
    questions_path = (args.questions or (root / "data/processed/questions.csv")).resolve()
    output_dir = (args.output or (root / "data/review/blind_packets")).resolve()

    if not sample_path.is_file():
        fail(f"Review sample not found: {sample_path}")
    if not questions_path.is_file():
        fail(f"Question bank not found: {questions_path}")

    sample = read_csv(sample_path)
    questions = read_csv(questions_path)
    validate_source(sample, questions)
    question_map = {q["question_id"]: q for q in questions}

    packet_a_path = output_dir / "reviewer_A_blind_packet.csv"
    packet_b_path = output_dir / "reviewer_B_blind_packet.csv"
    manifest_path = output_dir / "blind_packet_manifest.json"
    targets = [packet_a_path, packet_b_path, manifest_path]

    if any(p.exists() for p in targets) and not args.force:
        fail(f"Output already exists in {output_dir}. Use --force only after backing up the existing packet.")

    output_dir.mkdir(parents=True, exist_ok=True)
    packet_a = build_packet(sample, question_map, "reviewer_A", args.seed + 1)
    packet_b = build_packet(sample, question_map, "reviewer_B", args.seed + 2)

    write_csv(packet_a_path, packet_a)
    write_csv(packet_b_path, packet_b)

    # Verify that no source target field is exposed as an output column.
    forbidden = set(HIDDEN_SOURCE_COLUMNS) & set(OUTPUT_COLUMNS)
    if forbidden:
        fail(f"Internal safety error: hidden source columns leaked into output schema: {sorted(forbidden)}")

    manifest = {
        "package": "Adaptive Tutor AI human review packets",
        "guideline_version": GUIDELINE_VERSION,
        "dataset_version": "0.3.0",
        "build_version": "0.3.1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_sample": str(sample_path.relative_to(root)) if sample_path.is_relative_to(root) else sample_path.name,
        "question_bank": str(questions_path.relative_to(root)) if questions_path.is_relative_to(root) else questions_path.name,
        "source_sample_sha256": sha256(sample_path),
        "question_bank_sha256": sha256(questions_path),
        "row_count_per_packet": EXPECTED_ROWS,
        "sample_origin_notice": "All 200 records are synthetic_procedural; they are not real student submissions.",
        "sample_design_validation": {
            "four_concepts_50_each": True,
            "five_source_correctness_strata_10_each_per_concept": True,
            "all_source_rows_pending_human_review": True,
            "source_annotator_fields_empty": True,
        },
        "blinding": {
            "hidden_source_columns": HIDDEN_SOURCE_COLUMNS,
            "included_review_context": ["question_text", "reference_answer", "expected_key_points", "student_answer"],
            "source_correctness_and_diagnosis_labels_not_exported": True,
        },
        "packets": {
            packet_a_path.name: {"sha256": sha256(packet_a_path), "annotator_id": "reviewer_A", "shuffle_seed": args.seed + 1},
            packet_b_path.name: {"sha256": sha256(packet_b_path), "annotator_id": "reviewer_B", "shuffle_seed": args.seed + 2},
        },
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("BLIND REVIEW PACKETS CREATED")
    print("Source rows:", len(sample))
    print("Rows per reviewer:", len(packet_a), len(packet_b))
    print("Concept counts: 50 each (validated)")
    print("Hidden generated labels/rationales/evidence: YES")
    print("Synthetic origin disclosed in manifest and guideline: YES")
    print("Output folder:", output_dir)
    print("Reviewer A:", packet_a_path)
    print("Reviewer B:", packet_b_path)
    print("Manifest:", manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
