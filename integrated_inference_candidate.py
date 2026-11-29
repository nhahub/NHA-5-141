#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Adaptive Tutor AI — integrated inference candidate.

Routes:
  1) Correctness model (answer-only; 5 classes)
  2) For incorrect / partially_correct only: calibrated Diagnosis Gate
  3) If eligible: 12-class Misconception model (answer-only)

This script loads existing model artifacts read-only. It does not train models,
change source data, or approve production deployment.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.utils.validation import check_is_fitted


EXPECTED_SKLEARN_VERSION = "1.9.1"
EXPECTED_CORRECTNESS_CLASSES = {
    "correct", "partially_correct", "incorrect",
    "insufficient_evidence", "off_topic",
}
EXPECTED_MISCONCEPTION_CLASSES = {
    "GD_M01_HIGH_LR_ALWAYS_BETTER",
    "GD_M02_GRADIENT_DIRECTION_CONFUSION",
    "GD_M03_LR_EPOCHS_CONFUSION",
    "OG_M01_TRAIN_SCORE_GUARANTEES_GENERALIZATION",
    "OG_M02_COMPLEXITY_ALWAYS_BETTER",
    "OG_M03_OVERFIT_UNDERFIT_REVERSED",
    "RC_M01_TARGET_TYPE_REVERSAL",
    "RC_M02_LOGISTIC_NAME_CONFUSION",
    "RC_M03_FIXED_THRESHOLD_ALWAYS_OPTIMAL",
    "TV_M01_VALIDATION_FITS_WEIGHTS",
    "TV_M02_TEST_SET_TUNING",
    "TV_M03_SPLITS_INTERCHANGEABLE",
}
ELIGIBLE_CORRECTNESS = {"incorrect", "partially_correct"}
CONCEPT_PREFIX = {
    "GD_01": "GD_",
    "OG_01": "OG_",
    "RC_01": "RC_",
    "TV_01": "TV_",
}
FORBIDDEN_INPUT_COLUMNS = {
    "correctness_label", "diagnosis_status", "primary_misconception_id",
    "secondary_misconception_ids", "diagnosis_rationale", "evidence_span",
    "correct_reasoning_span", "secondary_evidence_spans", "split",
    "review_status", "template_id", "template_family", "response_origin",
    "student_id", "response_origin",
}
REQUIRED_INPUT_COLUMNS = {
    "question_id", "concept_id", "question_text", "student_answer",
}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")


def validate_probability_matrix(probs: Any, expected_rows: int, expected_cols: int, label: str) -> np.ndarray:
    arr = np.asarray(probs, dtype=float)
    if arr.shape != (expected_rows, expected_cols):
        raise ValueError(f"{label}: unexpected predict_proba shape {arr.shape}")
    if not np.isfinite(arr).all() or (arr < -1e-8).any() or (arr > 1 + 1e-8).any():
        raise ValueError(f"{label}: probabilities contain invalid values")
    row_sums = arr.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-5):
        raise ValueError(f"{label}: probability rows do not sum to 1")
    return arr


def load_bundle(path: Path, label: str) -> dict[str, Any]:
    require_file(path, label)
    # These files are project-generated scikit-learn/joblib model artifacts.
    # Load them only from the user's own project artifact directories.
    bundle = joblib.load(path)
    if not isinstance(bundle, dict):
        raise TypeError(f"{label} must be a dict bundle, got {type(bundle).__name__}")
    if "pipeline" not in bundle or not hasattr(bundle["pipeline"], "predict"):
        raise ValueError(f"{label} is missing a fitted pipeline")
    check_is_fitted(bundle["pipeline"])
    return bundle


class AdaptiveTutorInference:
    def __init__(
        self,
        correctness_bundle: dict[str, Any],
        misconception_bundle: dict[str, Any],
        gate_bundle: dict[str, Any],
    ) -> None:
        self.correctness_bundle = correctness_bundle
        self.misconception_bundle = misconception_bundle
        self.gate_bundle = gate_bundle

        self.correctness_model = correctness_bundle["pipeline"]
        self.misconception_model = misconception_bundle["pipeline"]
        self.gate_model = gate_bundle["pipeline"]

        self.correctness_classes = [str(x) for x in self.correctness_model.classes_]
        self.misconception_classes = [str(x) for x in self.misconception_model.classes_]
        self.gate_classes = [str(x) for x in self.gate_model.classes_]

        self.threshold = float(gate_bundle["threshold"])
        self.positive_label = str(gate_bundle["positive_label"])
        self.abstain_label = str(gate_bundle["abstain_label"])

        self.validate_bundles()

    def validate_bundles(self) -> None:
        cb = self.correctness_bundle
        mb = self.misconception_bundle
        gb = self.gate_bundle

        if cb.get("task") != "five_class_correctness_classification":
            raise ValueError(f"Unexpected correctness task: {cb.get('task')}")
        if cb.get("input_variant") != "answer_only" or cb.get("input_column") != "input_answer_only":
            raise ValueError("Correctness model is not the expected answer_only model")
        if set(self.correctness_classes) != EXPECTED_CORRECTNESS_CLASSES:
            raise ValueError(f"Unexpected correctness classes: {self.correctness_classes}")
        if set(str(x) for x in cb.get("classes", [])) != EXPECTED_CORRECTNESS_CLASSES:
            raise ValueError("Correctness bundle metadata classes do not match expected classes")
        if not callable(getattr(self.correctness_model, "predict_proba", None)):
            raise ValueError("Correctness model must expose predict_proba")

        if mb.get("task") != "twelve_class_primary_misconception_diagnosis":
            raise ValueError(f"Unexpected misconception task: {mb.get('task')}")
        if mb.get("input_variant") != "answer_only" or mb.get("input_column") != "input_answer_only":
            raise ValueError("Misconception model is not the expected answer_only model")
        if set(self.misconception_classes) != EXPECTED_MISCONCEPTION_CLASSES:
            raise ValueError("Misconception model does not contain exactly the expected 12 classes")
        if set(str(x) for x in mb.get("classes", [])) != EXPECTED_MISCONCEPTION_CLASSES:
            raise ValueError("Misconception bundle metadata classes do not match expected classes")
        if not callable(getattr(self.misconception_model, "predict_proba", None)):
            raise ValueError("Misconception model must expose predict_proba")

        meta = gb.get("metadata", {})
        if meta.get("artifact_type") != "candidate_only_not_production_approved":
            raise ValueError("Diagnosis Gate artifact type is not the expected candidate bundle")
        if meta.get("candidate_id") != "linear_svc__question_answer__balanced":
            raise ValueError(f"Unexpected Gate candidate: {meta.get('candidate_id')}")
        if meta.get("input_variant") != "question_answer":
            raise ValueError("Diagnosis Gate must use question_answer input")
        feature_contract = meta.get("feature_contract", {})
        if feature_contract.get("required_fields") != ["question_text", "student_answer"]:
            raise ValueError("Diagnosis Gate feature contract is not question_text + student_answer")
        if self.positive_label != "diagnosed_single" or self.abstain_label != "unclassified_error":
            raise ValueError("Unexpected Diagnosis Gate output labels")
        if set(self.gate_classes) != {"diagnosed_single", "unclassified_error"}:
            raise ValueError(f"Unexpected Gate classes: {self.gate_classes}")
        if not callable(getattr(self.gate_model, "predict_proba", None)):
            raise ValueError("Diagnosis Gate must expose calibrated predict_proba")
        if not (0.0 < self.threshold < 1.0):
            raise ValueError(f"Invalid Diagnosis Gate threshold: {self.threshold}")
        metadata_threshold = float(meta.get("decision_policy", {}).get("threshold", float("nan")))
        if abs(metadata_threshold - self.threshold) > 1e-12:
            raise ValueError("Gate threshold differs from bundle metadata")
        if "diagnosis_status" not in feature_contract.get("excluded_fields", []):
            raise ValueError("Gate feature contract does not explicitly exclude diagnosis_status")
        if "correctness_label" not in feature_contract.get("excluded_fields", []):
            raise ValueError("Gate feature contract does not explicitly exclude correctness_label")

    def predict_one(
        self,
        question_id: str,
        concept_id: str,
        question_text: str,
        student_answer: str,
        response_id: str = "",
    ) -> dict[str, Any]:
        qid = str(question_id).strip()
        cid = str(concept_id).strip()
        qtext = str(question_text).strip()
        answer = str(student_answer).strip()
        if not qid or not cid or not qtext or not answer:
            raise ValueError("question_id, concept_id, question_text and student_answer must be non-empty")
        if cid not in CONCEPT_PREFIX:
            raise ValueError(f"Unsupported concept_id: {cid}")

        # Stage 1: correctness is answer-only.
        c_probs = validate_probability_matrix(
            self.correctness_model.predict_proba([answer]),
            1, len(self.correctness_classes), "correctness",
        )[0]
        c_idx = int(np.argmax(c_probs))
        correctness_label = self.correctness_classes[c_idx]
        correctness_confidence = float(c_probs[c_idx])

        out: dict[str, Any] = {
            "response_id": str(response_id),
            "question_id": qid,
            "concept_id": cid,
            "correctness_label": correctness_label,
            "correctness_model_probability": correctness_confidence,
            "diagnosis_gate_probability": None,
            "diagnosis_gate_threshold": self.threshold,
            "diagnosis_gate_decision": "not_run",
            "misconception_candidate": "",
            "misconception_model_probability": None,
            "misconception_top2": "",
            "misconception_id": "",
            "pipeline_status": "",
            "decision_trace": "",
        }

        # Stage 2: only incorrect / partially_correct can enter this Gate.
        if correctness_label == "correct":
            out["pipeline_status"] = "no_misconception_for_correct_answer"
            out["decision_trace"] = "correctness -> stop"
            return out
        if correctness_label == "insufficient_evidence":
            out["pipeline_status"] = "abstained_insufficient_evidence"
            out["decision_trace"] = "correctness -> stop"
            return out
        if correctness_label == "off_topic":
            out["pipeline_status"] = "off_topic"
            out["decision_trace"] = "correctness -> stop"
            return out
        if correctness_label not in ELIGIBLE_CORRECTNESS:
            raise ValueError(f"Unexpected correctness prediction: {correctness_label}")

        # Exact text contract used to build the calibrated Gate candidate.
        gate_text = f"Question: {qtext}\nStudent answer: {answer}"
        g_probs = validate_probability_matrix(
            self.gate_model.predict_proba([gate_text]),
            1, len(self.gate_classes), "diagnosis_gate",
        )[0]
        g_idx = self.gate_classes.index(self.positive_label)
        diagnosed_probability = float(g_probs[g_idx])
        out["diagnosis_gate_probability"] = diagnosed_probability

        if diagnosed_probability < self.threshold:
            out["diagnosis_gate_decision"] = self.abstain_label
            out["pipeline_status"] = "abstained_by_diagnosis_gate"
            out["decision_trace"] = "correctness -> diagnosis_gate -> abstain"
            return out

        out["diagnosis_gate_decision"] = self.positive_label

        # Stage 3: only Gate-approved answers enter the 12-class classifier.
        m_probs = validate_probability_matrix(
            self.misconception_model.predict_proba([answer]),
            1, len(self.misconception_classes), "misconception",
        )[0]
        order = np.argsort(m_probs)[::-1]
        best_idx = int(order[0])
        candidate = self.misconception_classes[best_idx]
        model_probability = float(m_probs[best_idx])
        top2 = [
            {"label": self.misconception_classes[int(i)], "score": float(m_probs[int(i)])}
            for i in order[:2]
        ]
        out["misconception_candidate"] = candidate
        out["misconception_model_probability"] = model_probability
        out["misconception_top2"] = json.dumps(top2, ensure_ascii=False)

        # Conservative consistency check: never return a taxonomy label for
        # a different concept than the supplied question concept.
        expected_prefix = CONCEPT_PREFIX[cid]
        if not candidate.startswith(expected_prefix):
            out["pipeline_status"] = "abstained_concept_mismatch"
            out["decision_trace"] = "correctness -> diagnosis_gate -> misconception -> concept_mismatch_abstain"
            return out

        out["misconception_id"] = candidate
        out["pipeline_status"] = "diagnosed"
        out["decision_trace"] = "correctness -> diagnosis_gate -> misconception"
        return out


def prepare_smoke_input(root: Path, sample_size: int, seed: int) -> pd.DataFrame:
    data_dir = root / "data" / "processed"
    master_path = data_dir / "responses_master.csv"
    questions_path = data_dir / "questions.csv"
    require_file(master_path, "responses_master.csv")
    require_file(questions_path, "questions.csv")
    master = pd.read_csv(master_path, dtype=str, keep_default_na=False)
    questions = pd.read_csv(questions_path, dtype=str, keep_default_na=False)
    need_master = {"response_id", "question_id", "concept_id", "student_answer"}
    need_questions = {"question_id", "concept_id", "question_text"}
    if not need_master.issubset(master.columns):
        raise ValueError(f"responses_master.csv missing columns: {sorted(need_master - set(master.columns))}")
    if not need_questions.issubset(questions.columns):
        raise ValueError(f"questions.csv missing columns: {sorted(need_questions - set(questions.columns))}")
    q = questions[["question_id", "concept_id", "question_text"]].copy()
    merged = master[["response_id", "question_id", "concept_id", "student_answer"]].merge(
        q, on="question_id", how="left", suffixes=("_response", "_question"), validate="many_to_one"
    )
    if merged["question_text"].eq("").any() or merged["question_text"].isna().any():
        raise ValueError("Smoke input contains question IDs without question_text")
    if not (merged["concept_id_response"] == merged["concept_id_question"]).all():
        raise ValueError("Concept mismatch between responses_master.csv and questions.csv")
    result = merged.rename(columns={"concept_id_response": "concept_id"})
    result = result[["response_id", "question_id", "concept_id", "question_text", "student_answer"]]
    result = result[result["student_answer"].str.strip().ne("")]
    if result.empty:
        raise ValueError("No non-empty smoke-test answers found")
    return result.sample(n=min(sample_size, len(result)), random_state=seed).reset_index(drop=True)


def load_input_csv(path: Path) -> pd.DataFrame:
    require_file(path, "input CSV")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = REQUIRED_INPUT_COLUMNS - set(df.columns)
    forbidden = FORBIDDEN_INPUT_COLUMNS & set(df.columns)
    if missing:
        raise ValueError(f"Input CSV missing required columns: {sorted(missing)}")
    if forbidden:
        raise ValueError(
            "Input CSV contains target/label/provenance columns that must not enter inference: "
            + ", ".join(sorted(forbidden))
        )
    allowed = REQUIRED_INPUT_COLUMNS | {"response_id"}
    extra = set(df.columns) - allowed
    if extra:
        raise ValueError(f"Unexpected input columns (use only {sorted(allowed)}): {sorted(extra)}")
    if "response_id" not in df:
        df["response_id"] = ""
    for col in REQUIRED_INPUT_COLUMNS:
        if df[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"Input CSV has empty values in required column: {col}")
    return df[["response_id", "question_id", "concept_id", "question_text", "student_answer"]].copy()


def run_inference(engine: AdaptiveTutorInference, frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in frame.itertuples(index=False):
        rows.append(engine.predict_one(
            question_id=row.question_id,
            concept_id=row.concept_id,
            question_text=row.question_text,
            student_answer=row.student_answer,
            response_id=getattr(row, "response_id", ""),
        ))
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the read-only integrated Adaptive Tutor inference candidate.")
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--correctness-bundle", type=Path,
                   default=Path("artifacts/baseline_v0_3_0_20261117_171517/correctness_baseline.joblib"))
    p.add_argument("--misconception-bundle", type=Path,
                   default=Path("artifacts/baseline_v0_3_0_20261117_171517/misconception_baseline.joblib"))
    p.add_argument("--gate-bundle", type=Path,
                   default=Path("artifacts/diagnosis_gate_candidate_v0_3_0_20261117_190356/diagnosis_gate_candidate.joblib"))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke-test", action="store_true",
                      help="Run read-only inference on a deterministic sample from project data; computes no accuracy metrics.")
    mode.add_argument("--input-csv", type=Path,
                      help="CSV with response_id(optional), question_id, concept_id, question_text, student_answer only.")
    p.add_argument("--sample-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=240517)
    p.add_argument("--output-csv", type=Path, default=None)
    p.add_argument("--expected-sklearn-version", default=EXPECTED_SKLEARN_VERSION)
    p.add_argument("--acknowledge-synthetic-data", action="store_true", required=True)
    p.add_argument("--record-user-approval-assumption", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    if args.sample_size < 1:
        raise ValueError("--sample-size must be >= 1")

    actual_sklearn = sklearn.__version__
    if args.expected_sklearn_version and actual_sklearn != args.expected_sklearn_version:
        raise RuntimeError(
            f"scikit-learn version mismatch: runtime={actual_sklearn}, "
            f"expected={args.expected_sklearn_version}. "
            "Run with the project's .venv matching the version used to create the artifacts, "
            "or verify/rebuild all artifacts under one pinned version."
        )

    def resolve(p: Path) -> Path:
        return p if p.is_absolute() else root / p

    correctness_path = resolve(args.correctness_bundle)
    misconception_path = resolve(args.misconception_bundle)
    gate_path = resolve(args.gate_bundle)

    cb = load_bundle(correctness_path, "correctness bundle")
    mb = load_bundle(misconception_path, "misconception bundle")
    gb = load_bundle(gate_path, "Diagnosis Gate candidate bundle")
    engine = AdaptiveTutorInference(cb, mb, gb)

    if args.smoke_test:
        input_frame = prepare_smoke_input(root, args.sample_size, args.seed)
        mode_name = "read_only_project_data_smoke_test_no_metrics"
    else:
        input_frame = load_input_csv(resolve(args.input_csv))
        mode_name = "user_supplied_unlabeled_inference"

    output = run_inference(engine, input_frame)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = root / "artifacts" / f"integrated_inference_candidate_v0_3_0_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    output_path = resolve(args.output_csv) if args.output_csv else out_dir / "integrated_predictions.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False, encoding="utf-8-sig")

    report = {
        "status": "PASS",
        "task": "read_only_integrated_adaptive_tutor_inference",
        "mode": mode_name,
        "created_at_local": datetime.now().astimezone().isoformat(),
        "runtime": {
            "python": sys.version.split()[0],
            "scikit_learn": actual_sklearn,
            "joblib": getattr(joblib, "__version__", "unknown"),
        },
        "bundle_paths": {
            "correctness": str(correctness_path),
            "misconception": str(misconception_path),
            "diagnosis_gate": str(gate_path),
        },
        "bundle_summary": {
            "correctness": {
                "task": cb["task"], "model": cb["model_name"],
                "input_variant": cb["input_variant"], "training_rows": cb["training_rows"],
                "classes": [str(x) for x in cb["classes"]],
            },
            "misconception": {
                "task": mb["task"], "model": mb["model_name"],
                "input_variant": mb["input_variant"], "training_rows": mb["training_rows"],
                "classes": [str(x) for x in mb["classes"]],
            },
            "diagnosis_gate": {
                "candidate_id": gb["metadata"]["candidate_id"],
                "threshold": engine.threshold,
                "positive_label": engine.positive_label,
                "abstain_label": engine.abstain_label,
                "input_variant": gb["metadata"]["input_variant"],
            },
        },
        "input_rows": int(len(input_frame)),
        "output_rows": int(len(output)),
        "pipeline_status_counts": {str(k): int(v) for k, v in output["pipeline_status"].value_counts().items()},
        "output_csv": str(output_path),
        "model_artifacts_changed": False,
        "source_data_changed": False,
        "production_approved": False,
        "metrics_computed": False,
        "user_approval_assumption_recorded": bool(args.record_user_approval_assumption),
        "source_review_status_preserved": {
            "baseline_bundles": "synthetic_procedural_pending_human_review",
            "diagnosis_gate": "source metadata preserved as stored",
        },
        "limitations": [
            "This is an inference integration smoke test, not an accuracy evaluation.",
            "The smoke-test mode samples project records but does not pass target labels to any model.",
            "The correctness and misconception baselines are answer-only models; the Gate uses question text plus student answer.",
            "A concept-prefix mismatch is conservatively abstained instead of forcing a diagnosis from another concept.",
            "Misconception confidence is reported but no second threshold is applied in this integration candidate.",
            "The integrated system remains a candidate and is not production approved.",
        ],
    }
    report_path = out_dir / "integrated_inference_report.json"
    write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
