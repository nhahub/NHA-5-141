#!/usr/bin/env python3
"""Prepare a read-only human review packet for Adaptive Tutor interventions.

The script does not edit source datasets or model artifacts. It discovers the
project taxonomy/intervention CSV files, performs structural checks, and writes
review CSVs plus a guide/report into a timestamped artifacts directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

TAXONOMY_NAMES = ["misconceptions.csv", "misconception_taxonomy.csv", "taxonomy.csv"]
INTERVENTION_NAMES = [
    "interventions.csv",
    "misconception_interventions.csv",
    "remediation_interventions.csv",
]
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", "node_modules", "artifacts"}
KEY_ALIASES = [
    "misconception_id",
    "primary_misconception_id",
    "misconception_code",
    "misconception_label",
    "taxonomy_id",
    "label_id",
    "class_id",
]
ID_ALIASES = ["intervention_id", "remediation_id", "strategy_id", "id"]


def norm(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_file(root: Path, explicit: str | None, names: list[str], label: str) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = root / p
        if not p.is_file():
            raise FileNotFoundError(f"{label} file not found: {p}")
        return p.resolve()

    matches: list[Path] = []
    target = {n.lower() for n in names}
    for p in root.rglob("*.csv"):
        try:
            rel_parts = p.relative_to(root).parts
        except ValueError:
            continue
        if any(part.lower() in SKIP_DIRS for part in rel_parts):
            continue
        if p.name.lower() in target:
            matches.append(p.resolve())
    if not matches:
        raise FileNotFoundError(
            f"Could not find {label} CSV. Expected one of: {', '.join(names)}. "
            f"Pass --{label}-csv with an explicit path."
        )
    # Exact preferred filename ordering; if more than one file has the same
    # best-ranked name, fail rather than silently choosing the wrong version.
    rank = {name.lower(): i for i, name in enumerate(names)}
    best_rank = min(rank[p.name.lower()] for p in matches)
    best = [p for p in matches if rank[p.name.lower()] == best_rank]
    if len(best) != 1:
        choices = "\n".join(str(p) for p in best)
        raise RuntimeError(
            f"Multiple equally ranked {label} files found. Pass --{label}-csv explicitly:\n{choices}"
        )
    return best[0]


def choose_column(df: pd.DataFrame, aliases: list[str], description: str) -> str:
    by_norm = {norm(c): c for c in df.columns}
    for alias in aliases:
        if alias in by_norm:
            return by_norm[alias]
    available = ", ".join(map(str, df.columns))
    raise KeyError(f"Could not identify {description}. Columns: {available}")


def detect_text_columns(df: pd.DataFrame, excluded: set[str]) -> list[str]:
    out = []
    for c in df.columns:
        if c in excluded:
            continue
        if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]):
            # Include text/content-like fields and other non-empty strings so
            # the reviewer receives all source context, not guessed content.
            if df[c].notna().any():
                out.append(c)
    return out


def json_safe(v: Any) -> Any:
    if pd.isna(v):
        return None
    if hasattr(v, "item"):
        try:
            return v.item()
        except Exception:
            pass
    return v


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", help="Project root (default: current directory)")
    parser.add_argument("--taxonomy-csv", default=None, help="Explicit taxonomy CSV path")
    parser.add_argument("--interventions-csv", default=None, help="Explicit interventions CSV path")
    parser.add_argument("--expected-taxonomy-rows", type=int, default=12)
    parser.add_argument("--expected-intervention-rows", type=int, default=36)
    parser.add_argument("--record-user-approval-assumption", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Project root does not exist: {root}")

    taxonomy_path = discover_file(root, args.taxonomy_csv, TAXONOMY_NAMES, "taxonomy")
    intervention_path = discover_file(root, args.interventions_csv, INTERVENTION_NAMES, "interventions")

    taxonomy = pd.read_csv(taxonomy_path, dtype=str, keep_default_na=False)
    interventions = pd.read_csv(intervention_path, dtype=str, keep_default_na=False)
    if taxonomy.empty or interventions.empty:
        raise ValueError("Taxonomy and intervention CSVs must both contain rows.")

    tax_key = choose_column(taxonomy, KEY_ALIASES, "taxonomy misconception key")
    int_key = choose_column(interventions, KEY_ALIASES, "intervention misconception key")
    int_id = None
    for alias in ID_ALIASES:
        try:
            int_id = choose_column(interventions, [alias], "intervention ID")
            break
        except KeyError:
            continue

    taxonomy[tax_key] = taxonomy[tax_key].astype(str).str.strip()
    interventions[int_key] = interventions[int_key].astype(str).str.strip()

    duplicate_taxonomy_keys = sorted(
        taxonomy.loc[taxonomy[tax_key].duplicated(keep=False), tax_key].unique().tolist()
    )
    duplicate_intervention_ids: list[str] = []
    if int_id:
        interventions[int_id] = interventions[int_id].astype(str).str.strip()
        duplicate_intervention_ids = sorted(
            interventions.loc[interventions[int_id].duplicated(keep=False), int_id].unique().tolist()
        )

    taxonomy_keys = set(taxonomy[tax_key]) - {""}
    intervention_keys = set(interventions[int_key]) - {""}
    missing_taxonomy_refs = sorted(intervention_keys - taxonomy_keys)
    taxonomy_without_interventions = sorted(taxonomy_keys - intervention_keys)
    key_counts = interventions.groupby(int_key, dropna=False).size().to_dict()

    # Detect whether the source actually records review state; do not infer it.
    tax_status_cols = [c for c in taxonomy.columns if norm(c) in {"validation_status", "review_status", "approval_status"}]
    int_status_cols = [c for c in interventions.columns if norm(c) in {"validation_status", "review_status", "approval_status"}]

    # Prepare joined context without overwriting same-named intervention fields.
    tax_lookup = taxonomy.drop_duplicates(subset=[tax_key], keep="first").set_index(tax_key)
    packet = interventions.copy()
    for col in taxonomy.columns:
        if col == tax_key:
            continue
        joined_name = f"taxonomy__{col}"
        packet[joined_name] = packet[int_key].map(tax_lookup[col]).fillna("")

    # Mechanical content checks: missing cells, duplicate text records, length
    # signals. These are triage indicators only, not judgments of pedagogy.
    excluded = {int_key}
    if int_id:
        excluded.add(int_id)
    text_cols = detect_text_columns(interventions, excluded)
    content_cols = [
        c for c in text_cols
        if any(token in norm(c) for token in ["feedback", "message", "hint", "explanation", "question", "prompt", "title", "text", "instruction", "strategy", "activity", "example", "step", "goal", "action", "description"])
    ]
    if not content_cols:
        content_cols = text_cols

    missing_by_col = {c: int((interventions[c].astype(str).str.strip() == "").sum()) for c in content_cols}
    missing_content_rows = int(
        interventions[content_cols].apply(lambda row: all(str(x).strip() == "" for x in row), axis=1).sum()
    ) if content_cols else len(interventions)

    duplicate_content_groups = 0
    if content_cols:
        duplicate_content_groups = int(interventions.duplicated(subset=content_cols, keep=False).sum())

    # Human-review fields are intentionally blank. Reviewers must complete them.
    review_columns = {
        "review_semantic_alignment_1_4": "",
        "review_conceptual_correctness_1_4": "",
        "review_specificity_to_misconception_1_4": "",
        "review_explanation_quality_1_4": "",
        "review_actionability_1_4": "",
        "review_remediation_question_alignment_1_4": "",
        "review_language_clarity_1_4": "",
        "review_difficulty_appropriateness_1_4": "",
        "review_no_conflicting_guidance_pass_fail": "",
        "review_decision_approve_revise_reject": "",
        "reviewer_id": "",
        "reviewer_notes": "",
        "reviewed_at": "",
    }
    for col, default in review_columns.items():
        packet[col] = default

    # Stable ordering for a usable blind/review packet.
    sort_cols = [c for c in [int_key, int_id] if c and c in packet.columns]
    if sort_cols:
        packet = packet.sort_values(sort_cols, kind="stable")

    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%d_%H%M%S")
    output_dir = root / "artifacts" / f"intervention_quality_review_v0_3_0_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    packet_path = output_dir / "intervention_quality_review_packet.csv"
    packet.to_csv(packet_path, index=False, encoding="utf-8-sig")

    coverage = pd.DataFrame(
        [{"misconception_id": key, "intervention_count": int(count)} for key, count in sorted(key_counts.items())]
    )
    coverage_path = output_dir / "intervention_coverage_by_misconception.csv"
    coverage.to_csv(coverage_path, index=False, encoding="utf-8-sig")

    guide = """# Adaptive Tutor — Intervention Quality Review Guide

## Purpose
Review the instructional content of each intervention. This packet is a review aid; the automated checks do not approve pedagogical correctness.

## Rating scale (use 1–4)
- **1 — Unacceptable:** incorrect, misleading, unrelated, or unusable.
- **2 — Needs major revision:** partially relevant but missing an important explanation, action, or alignment.
- **3 — Good with minor edits:** conceptually sound and useful, with limited clarity or wording improvements needed.
- **4 — Strong:** correct, specific, understandable, actionable, and well matched to the misconception and learner level.

## Review dimensions
1. **Semantic alignment:** Does the intervention address the misconception it is linked to?
2. **Conceptual correctness:** Is the teaching explanation factually and conceptually correct?
3. **Specificity:** Does it target the actual mistaken reasoning rather than give generic advice?
4. **Explanation quality:** Does it explain why the idea is wrong and what the correct reasoning is?
5. **Actionability:** Can the learner do something concrete with the hint/activity?
6. **Remediation-question alignment:** Does the follow-up question test the target concept and corrected reasoning?
7. **Language clarity:** Is the wording clear, age/level appropriate, and unambiguous?
8. **Difficulty appropriateness:** Is the challenge suitable for the intended learner level?
9. **No conflicting guidance:** Mark Pass only when no instruction contradicts the intended concept or another part of the intervention.

## Final decision
- **approve:** all essential dimensions are at least 3, no conflicting guidance, and no conceptual error.
- **revise:** the core idea is correct but one or more dimensions require edits.
- **reject:** fundamentally incorrect, misleading, unsafe, or mismatched to the misconception.

## Reviewer procedure
- Review the taxonomy context and the intervention content together.
- Do not infer approval from model metrics or file presence.
- Enter reviewer ID, notes, and review date.
- Keep disagreements visible; do not silently average conflicting judgments.
- A blank validation-status field in the source means approval is not recorded there.

## Scope limitation
This review evaluates content quality. It does not establish student learning gains; those require a separate learner study.
"""
    guide_path = output_dir / "INTERVENTION_QUALITY_REVIEW_GUIDE.md"
    guide_path.write_text(guide, encoding="utf-8")

    taxonomy_hash = sha256(taxonomy_path)
    intervention_hash = sha256(intervention_path)
    warnings = []
    if len(taxonomy) != args.expected_taxonomy_rows:
        warnings.append(f"Taxonomy row count is {len(taxonomy)}, expected {args.expected_taxonomy_rows}.")
    if len(interventions) != args.expected_intervention_rows:
        warnings.append(f"Intervention row count is {len(interventions)}, expected {args.expected_intervention_rows}.")
    if duplicate_taxonomy_keys:
        warnings.append("Duplicate taxonomy keys detected.")
    if duplicate_intervention_ids:
        warnings.append("Duplicate intervention IDs detected.")
    if missing_taxonomy_refs:
        warnings.append("Some interventions reference missing taxonomy keys.")
    if taxonomy_without_interventions:
        warnings.append("Some taxonomy labels have no intervention rows.")
    if missing_content_rows:
        warnings.append("Some intervention rows have no content in detected content columns.")
    if not tax_status_cols:
        warnings.append("Taxonomy has no explicit validation_status/review_status/approval_status field.")
    if not int_status_cols:
        warnings.append("Interventions have no explicit validation_status/review_status/approval_status field.")

    report = {
        "status": "PASS" if not (duplicate_taxonomy_keys or duplicate_intervention_ids or missing_taxonomy_refs) else "WARNING",
        "task": "read_only_intervention_content_quality_review_packet",
        "created_at_utc": now.isoformat(),
        "project_root": str(root),
        "source_files": {
            "taxonomy": {"path": str(taxonomy_path), "rows": int(len(taxonomy)), "sha256": taxonomy_hash},
            "interventions": {"path": str(intervention_path), "rows": int(len(interventions)), "sha256": intervention_hash},
        },
        "detected_schema": {
            "taxonomy_key_column": tax_key,
            "intervention_key_column": int_key,
            "intervention_id_column": int_id,
            "detected_content_columns": content_cols,
            "taxonomy_status_columns": tax_status_cols,
            "intervention_status_columns": int_status_cols,
        },
        "structural_checks": {
            "taxonomy_rows": int(len(taxonomy)),
            "unique_taxonomy_keys": int(len(taxonomy_keys)),
            "intervention_rows": int(len(interventions)),
            "unique_intervention_keys": int(len(intervention_keys)),
            "duplicate_taxonomy_keys": duplicate_taxonomy_keys,
            "duplicate_intervention_ids": duplicate_intervention_ids,
            "intervention_keys_missing_from_taxonomy": missing_taxonomy_refs,
            "taxonomy_keys_without_interventions": taxonomy_without_interventions,
            "missing_content_cells_by_column": missing_by_col,
            "rows_with_all_detected_content_empty": missing_content_rows,
            "duplicate_content_rows_included_in_groups": duplicate_content_groups,
            "intervention_counts_by_taxonomy_key": {str(k): int(v) for k, v in key_counts.items()},
        },
        "human_review": {
            "review_packet_rows": int(len(packet)),
            "rubric_fields_added": list(review_columns),
            "review_decisions_completed": 0,
            "approval_assumption_recorded": bool(args.record_user_approval_assumption),
            "source_validation_status_preserved": True,
            "instructional_quality_claimed": False,
        },
        "warnings": warnings,
        "source_data_changed": False,
        "model_artifacts_changed": False,
        "output_files": {
            "review_packet": str(packet_path),
            "coverage_by_misconception": str(coverage_path),
            "review_guide": str(guide_path),
        },
        "interpretation_note": "Structural checks and packet preparation do not judge semantic correctness or establish pedagogical approval. Human/SME review and a separate learning study are still needed for those claims.",
    }
    report_path = output_dir / "intervention_quality_review_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Verify source files were not modified while generating outputs.
    report["source_hashes_unchanged_after_run"] = (
        sha256(taxonomy_path) == taxonomy_hash and sha256(intervention_path) == intervention_hash
    )
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({
        "status": report["status"],
        "task": report["task"],
        "output_dir": str(output_dir),
        "taxonomy_rows": int(len(taxonomy)),
        "intervention_rows": int(len(interventions)),
        "review_packet_rows": int(len(packet)),
        "taxonomy_key_column": tax_key,
        "intervention_key_column": int_key,
        "intervention_id_column": int_id,
        "warnings": warnings,
        "source_data_changed": False,
        "model_artifacts_changed": False,
        "source_hashes_unchanged_after_run": report["source_hashes_unchanged_after_run"],
        "review_packet": str(packet_path),
        "report": str(report_path),
    }, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
