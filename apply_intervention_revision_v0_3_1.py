#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Safely install the revised 36-row Adaptive Tutor intervention table.

The script verifies schema, counts, IDs and required text before replacing
 data/processed/interventions.csv. It creates a timestamped backup first and
 rolls back if post-copy validation fails. No models or other data files are changed.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

REQUIRED_COLUMNS = {
    "intervention_id", "diagnosis_label", "concept_id", "misconception_id",
    "intervention_type", "difficulty", "short_hint", "explanation",
    "remediation_question", "expected_answer_points", "expected_learning_outcome",
    "validation_status", "revision_status", "revision_notes",
}
EXPECTED_VARIANTS = {
    "micro_explanation": 12,
    "worked_example": 12,
    "contrastive_question": 12,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader), list(reader.fieldnames)


def validate_source(path: Path) -> tuple[list[dict[str, str]], dict]:
    rows, columns = read_rows(path)
    missing = sorted(REQUIRED_COLUMNS - set(columns))
    if missing:
        raise ValueError(f"Revised CSV is missing required columns: {missing}")
    ids = [r["intervention_id"].strip() for r in rows]
    if len(rows) != 36:
        raise ValueError(f"Expected 36 revised rows, found {len(rows)}")
    if any(not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError("intervention_id values must be non-empty and unique")
    labels = {r["diagnosis_label"].strip() for r in rows}
    if len(labels) != 12:
        raise ValueError(f"Expected 12 distinct diagnosis labels, found {len(labels)}")
    variants = Counter(r["intervention_type"].strip() for r in rows)
    if dict(variants) != EXPECTED_VARIANTS:
        raise ValueError(f"Unexpected intervention variant counts: {dict(variants)}")
    required_text = ["short_hint", "explanation", "remediation_question", "expected_answer_points", "expected_learning_outcome"]
    for row_no, row in enumerate(rows, start=2):
        for field in required_text:
            if not row.get(field, "").strip():
                raise ValueError(f"Blank {field} in CSV row {row_no}")
        if "?" not in row["remediation_question"]:
            raise ValueError(f"remediation_question is not phrased as a question in CSV row {row_no}")
        if row["validation_status"] != "ai_revised_pending_instructor_review":
            raise ValueError("Unexpected validation_status; refusing to install a status that implies approval")
    return rows, {
        "rows": len(rows),
        "unique_intervention_ids": len(set(ids)),
        "unique_diagnosis_labels": len(labels),
        "variant_counts": dict(variants),
        "validation_status": "ai_revised_pending_instructor_review",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Safely install revised Adaptive Tutor interventions v0.3.1")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--source-csv", type=Path, required=True, help="Path to downloaded interventions_v0_3_1_revised.csv")
    args = parser.parse_args()

    root = args.root.resolve()
    source = args.source_csv if args.source_csv.is_absolute() else (root / args.source_csv)
    target = root / "data" / "processed" / "interventions.csv"
    if not source.is_file():
        raise FileNotFoundError(f"Revised source CSV not found: {source}")
    if not target.is_file():
        raise FileNotFoundError(f"Current project interventions file not found: {target}")
    if source.resolve() == target.resolve():
        raise ValueError("Source CSV cannot be the target file itself")

    revised_rows, revised_summary = validate_source(source)
    current_rows, _ = read_rows(target)
    current_ids = {r.get("intervention_id", "").strip() for r in current_rows}
    revised_ids = {r["intervention_id"].strip() for r in revised_rows}
    if current_ids != revised_ids:
        missing_new = sorted(current_ids - revised_ids)
        extra_new = sorted(revised_ids - current_ids)
        raise ValueError(
            "Intervention IDs do not exactly match the current project file; refusing automatic replacement. "
            f"IDs missing from revised file={missing_new[:10]}, new IDs={extra_new[:10]}"
        )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = root / "archive" / "intervention_revision_backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = backup_dir / f"interventions_before_v0_3_1_{stamp}.csv"
    before_hash = sha256(target)
    shutil.copy2(target, backup)
    if sha256(backup) != before_hash:
        raise RuntimeError("Backup hash verification failed; target was not changed")

    shutil.copy2(source, target)
    after_hash = sha256(target)
    try:
        installed_rows, installed_summary = validate_source(target)
        if len(installed_rows) != 36:
            raise RuntimeError("Post-install row count verification failed")
    except Exception:
        shutil.copy2(backup, target)
        raise

    out_dir = root / "artifacts" / f"intervention_revision_install_v0_3_1_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "PASS",
        "task": "safe_install_intervention_revision_v0_3_1",
        "source_csv": str(source),
        "target_csv": str(target),
        "backup_csv": str(backup),
        "backup_sha256": before_hash,
        "installed_sha256": after_hash,
        "source_summary": revised_summary,
        "installed_summary": installed_summary,
        "backup_verified": True,
        "post_install_validation": True,
        "models_changed": False,
        "other_dataset_files_changed": False,
        "validation_approval": "pending_instructor_review",
    }
    report_path = out_dir / "install_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}")
        raise
