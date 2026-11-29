#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""No-model-load regression check for the targeted GD_01 gate-abstention feedback."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    backend = root / "backend"
    core = backend / "core"
    if not (backend / "main.py").is_file() or not core.is_dir():
        raise SystemExit("Expected backend/main.py and backend/core under --root")
    sys.path.insert(0, str(backend))
    sys.path.insert(0, str(core))
    import main as api  # noqa: E402

    class StubServices:
        taxonomy = {}
        interventions = {}

    prediction = {
        "pipeline_status": "abstained_by_diagnosis_gate",
        "correctness_label": "partially_correct",
        "misconception_id": "",
        "misconception_candidate": "",
    }
    source = {
        "concept_id": "GD_01",
        "question_text": (
            "In this gradient descent minimization problem, compare the effect of reducing "
            "the learning rate with stopping training after fewer epochs."
        ),
        "student_answer": (
            "Reducing the learning rate decreases the number of training epochs, while "
            "reducing epochs makes each gradient descent step smaller and prevents overshooting the minimum."
        ),
    }
    feedback = api.make_student_feedback(prediction, source, StubServices())
    assert feedback["mode"] == "targeted_conceptual_clarification"
    assert feedback["diagnosis"] is None
    assert "learning rate" in feedback["title"].lower()
    assert "epochs" in feedback["follow_up_question"].lower()
    assert feedback["follow_up_question"]

    print(json.dumps({
        "status": "PASS",
        "task": "live_answer_clarification_feedback_regression",
        "mode": feedback["mode"],
        "diagnosis_assigned": feedback["diagnosis"] is not None,
        "title": feedback["title"],
        "follow_up_question": feedback["follow_up_question"],
        "models_loaded_or_changed": False,
        "thresholds_changed": False,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
