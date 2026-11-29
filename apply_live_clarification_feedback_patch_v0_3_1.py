#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Safely patch backend gate-abstention feedback for the GD learning-rate/epoch case.

This patch changes student-facing clarification wording only. It does NOT change
model bundles, predictions, thresholds, datasets, or database contents.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

OLD_BLOCK = '''    elif status == "abstained_by_diagnosis_gate":
        title = "Let's understand your reasoning"
        message = "The system could not identify enough evidence for a specific misconception. Explain how you reached your answer."
        diagnosis = None
        hint = "Show the rule, step, or assumption you used to reach your answer."
        explanation = "No specific misconception has been assigned. We need a little more evidence before choosing a targeted explanation."
        follow_up = "Can you explain your reasoning step by step or give a small example?"
'''

NEW_BLOCK = '''    elif status == "abstained_by_diagnosis_gate":
        diagnosis = None
        answer_lower = str(source.get("student_answer", "")).casefold()
        question_lower = str(source.get("question_text", "")).casefold()
        has_learning_rate = "learning rate" in answer_lower and "learning rate" in question_lower
        has_epoch = ("epoch" in answer_lower or "epochs" in answer_lower) and ("epoch" in question_lower or "epochs" in question_lower)
        is_gradient_descent = str(source.get("concept_id", "")) == "GD_01"

        if is_gradient_descent and has_learning_rate and has_epoch:
            # Concept-level clarification only. No specific misconception is asserted.
            title = "Let's separate learning rate from epochs"
            message = (
                "Your answer refers to both learning rate and epochs, but the system "
                "did not reach a safe threshold for a specific diagnosis. Let's check "
                "what each control changes before assigning a misconception."
            )
            hint = (
                "Think about two different scales: an individual parameter update "
                "and one complete pass through the training data."
            )
            explanation = (
                "Learning rate and epoch count describe different parts of training. "
                "One acts at each gradient update; the other counts complete passes "
                "through the training set. Use that distinction to review your statement."
            )
            follow_up = (
                "Which setting controls the size of each gradient update (learning rate), "
                "and which setting controls the number of epochs (complete passes over "
                "the training data)? Explain how reducing each one changes training."
            )
            feedback_mode_override = "targeted_conceptual_clarification"
        else:
            title = "Let's understand your reasoning"
            message = "The system could not identify enough evidence for a specific misconception. Explain how you reached your answer."
            hint = "Show the rule, step, or assumption you used to reach your answer."
            explanation = "No specific misconception has been assigned. We need a little more evidence before choosing a targeted explanation."
            follow_up = "Can you explain your reasoning step by step or give a small example?"
            feedback_mode_override = "diagnostic_clarification"
'''

OLD_RETURN = '        "mode": raw_feedback.get("feedback_mode", status),\n'
NEW_RETURN = '        "mode": feedback_mode_override or raw_feedback.get("feedback_mode", status),\n'
OLD_MODE_CONTEXT = '    short_name = str(tax.get("short_name", "the target concept"))\n\n    if status == "diagnosed":'
NEW_MODE_CONTEXT = '    short_name = str(tax.get("short_name", "the target concept"))\n    feedback_mode_override = ""\n\n    if status == "diagnosed":'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    target = root / "backend" / "main.py"
    if not target.is_file():
        raise SystemExit(f"Backend entry point not found: {target}")

    text = target.read_text(encoding="utf-8")
    if NEW_BLOCK in text and NEW_RETURN in text and NEW_MODE_CONTEXT in text:
        print(json.dumps({"status": "ALREADY_PATCHED", "target": str(target)}, indent=2))
        return 0
    if text.count(OLD_BLOCK) != 1:
        raise SystemExit(
            "Expected the original gate-abstention feedback block exactly once. "
            "No files were changed. Your backend/main.py may be a different version."
        )
    if text.count(OLD_RETURN) != 1 or text.count(OLD_MODE_CONTEXT) != 1:
        raise SystemExit("Expected feedback return/context anchors were not found exactly once. No files were changed.")

    backup_dir = root / "archive" / "backend_patch_backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = backup_dir / f"main_before_live_clarification_{stamp}.py"
    shutil.copy2(target, backup)
    original_hash = sha256(target)

    updated = text.replace(OLD_BLOCK, NEW_BLOCK, 1)
    updated = updated.replace(OLD_MODE_CONTEXT, NEW_MODE_CONTEXT, 1)
    updated = updated.replace(OLD_RETURN, NEW_RETURN, 1)
    updated = updated.replace('version="0.1.0",', 'version="0.1.1",', 1)

    temp = target.with_suffix(".py.tmp")
    temp.write_text(updated, encoding="utf-8")
    # Verify key invariants before replacing the live entry point.
    check = temp.read_text(encoding="utf-8")
    if OLD_BLOCK in check or NEW_BLOCK not in check or NEW_RETURN not in check:
        temp.unlink(missing_ok=True)
        raise SystemExit("Patched source verification failed. Original backend/main.py was preserved.")
    temp.replace(target)

    print(json.dumps({
        "status": "PASS",
        "task": "patch_gate_abstention_student_feedback",
        "target": str(target),
        "backup": str(backup),
        "backup_verified": backup.is_file() and sha256(backup) == original_hash,
        "target_sha256": sha256(target),
        "models_changed": False,
        "thresholds_changed": False,
        "datasets_changed": False,
        "database_changed": False,
        "behavior": "GD_01 gate-abstentions mentioning both learning rate and epochs receive a targeted conceptual clarification question; diagnosis remains null.",
        "api_version": "0.1.1",
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
