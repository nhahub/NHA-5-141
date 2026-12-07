#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Adaptive Tutor AI — integrated inference + deterministic adaptive feedback.

This candidate layers the validation-selected open-set threshold after the
existing Diagnosis Gate, then maps accepted diagnoses to the project's
misconception/intervention reference tables. It never changes model bundles
or source data and does not call an external LLM.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

import integrated_inference_candidate as base

EXPECTED_OPEN_SET_TASK = "misconception_open_set_confidence_abstention"
DEFAULT_OPEN_SET_REPORT = Path(
    "artifacts/misconception_open_set_abstention_v0_3_0_20261117_213856/"
    "misconception_open_set_abstention_report.json"
)
DEFAULT_TAXONOMY = Path("data/processed/misconceptions.csv")
DEFAULT_INTERVENTIONS = Path("data/processed/interventions.csv")


def resolve(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else root / path


def read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return payload


def read_open_set_threshold(path: Path, misconception_model_path: Path) -> tuple[float, dict[str, Any]]:
    report = read_json(path, "misconception open-set threshold report")
    if report.get("status") != "PASS" or report.get("task") != EXPECTED_OPEN_SET_TASK:
        raise ValueError("Open-set report is not a successful misconception open-set evaluation")
    threshold = report.get("selected_threshold")
    if threshold is None:
        raise ValueError("Open-set report is missing selected_threshold")
    threshold = float(threshold)
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"Invalid open-set threshold: {threshold}")
    score_contract = str(report.get("evaluation_design", {}).get("threshold_score", ""))
    if "maximum row-normalized raw predict_proba" not in score_contract:
        raise ValueError("Open-set threshold score contract does not match row-normalized max predict_proba")
    recorded_model = report.get("model_path")
    if recorded_model and Path(str(recorded_model)).name != misconception_model_path.name:
        raise ValueError("Open-set threshold report points to a different misconception model artifact")
    return threshold, report


def load_reference_tables(taxonomy_path: Path, interventions_path: Path) -> tuple[dict[str, dict[str, str]], dict[str, list[dict[str, str]]], dict[str, Any]]:
    taxonomy_map: dict[str, dict[str, str]] = {}
    intervention_map: dict[str, list[dict[str, str]]] = {}
    status: dict[str, Any] = {
        "taxonomy_file_found": taxonomy_path.is_file(),
        "interventions_file_found": interventions_path.is_file(),
        "taxonomy_rows": 0,
        "intervention_rows": 0,
        "taxonomy_validation_status_counts": {},
        "intervention_validation_status_counts": {},
        "missing_taxonomy_labels": [],
    }

    if taxonomy_path.is_file():
        tax = pd.read_csv(taxonomy_path, dtype=str, keep_default_na=False)
        if "diagnosis_label" not in tax.columns and "misconception_id" not in tax.columns:
            raise ValueError("Taxonomy CSV needs diagnosis_label or misconception_id")
        status["taxonomy_rows"] = int(len(tax))
        if "validation_status" in tax.columns:
            status["taxonomy_validation_status_counts"] = {
                str(k): int(v) for k, v in tax["validation_status"].value_counts().items()
            }
        for _, row in tax.iterrows():
            entry = {str(k): str(v) for k, v in row.to_dict().items()}
            for key_col in ("diagnosis_label", "misconception_id"):
                key = str(row.get(key_col, "")).strip()
                if key:
                    taxonomy_map[key] = entry

    if interventions_path.is_file():
        inter = pd.read_csv(interventions_path, dtype=str, keep_default_na=False)
        if "diagnosis_label" not in inter.columns and "misconception_id" not in inter.columns:
            raise ValueError("Interventions CSV needs diagnosis_label or misconception_id")
        required = {"intervention_type", "short_hint", "explanation", "remediation_question", "expected_answer_points"}
        missing = sorted(required - set(inter.columns))
        if missing:
            raise ValueError(f"Revised interventions CSV is missing required columns: {missing}")
        status["intervention_rows"] = int(len(inter))
        if "validation_status" in inter.columns:
            status["intervention_validation_status_counts"] = {
                str(k): int(v) for k, v in inter["validation_status"].value_counts().items()
            }
        for _, row in inter.iterrows():
            entry = {str(k): str(v) for k, v in row.to_dict().items()}
            keys = {
                str(row.get(key_col, "")).strip()
                for key_col in ("diagnosis_label", "misconception_id")
                if str(row.get(key_col, "")).strip()
            }
            for key in keys:
                intervention_map.setdefault(key, []).append(entry)

        variant_order = {"micro_explanation": 0, "worked_example": 1, "contrastive_question": 2}
        for key, variants in intervention_map.items():
            variants.sort(key=lambda item: variant_order.get(str(item.get("intervention_type", "")), 99))

    return taxonomy_map, intervention_map, status

def normalise_probability_rows(raw: Any, expected_rows: int, expected_cols: int) -> np.ndarray:
    arr = np.asarray(raw, dtype=float)
    if arr.shape != (expected_rows, expected_cols):
        raise ValueError(f"Misconception predict_proba returned shape {arr.shape}, expected {(expected_rows, expected_cols)}")
    if not np.isfinite(arr).all() or (arr < -1e-8).any():
        raise ValueError("Misconception predict_proba contains invalid scores")
    sums = arr.sum(axis=1, keepdims=True)
    if (sums <= 0).any():
        raise ValueError("Misconception predict_proba contains a non-positive row sum")
    return arr / sums


def apply_open_set_policy(
    predictions: pd.DataFrame,
    engine: Any,
    input_frame: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    out = predictions.copy().reset_index(drop=True)
    features = input_frame.reset_index(drop=True)
    out["misconception_confidence_threshold"] = float(threshold)
    out["misconception_confidence_score"] = np.nan
    out["misconception_confidence_decision"] = "not_run"

    gate_accepted = out["diagnosis_gate_decision"].astype(str).eq(engine.positive_label)
    positions = np.flatnonzero(gate_accepted.to_numpy())
    if positions.size == 0:
        return out

    answers = features.iloc[positions]["student_answer"].astype(str).tolist()
    probs = normalise_probability_rows(
        engine.misconception_model.predict_proba(answers),
        len(positions), len(engine.misconception_classes),
    )
    best_indices = probs.argmax(axis=1)
    prefixes = base.CONCEPT_PREFIX

    for local_i, global_pos in enumerate(positions):
        score = float(probs[local_i, best_indices[local_i]])
        candidate = str(engine.misconception_classes[int(best_indices[local_i])])
        concept_id = str(features.iloc[global_pos]["concept_id"])
        out.at[global_pos, "misconception_candidate"] = candidate
        out.at[global_pos, "misconception_model_probability"] = score
        out.at[global_pos, "misconception_confidence_score"] = score
        top_order = np.argsort(probs[local_i])[::-1][:2]
        top2 = [
            {"label": str(engine.misconception_classes[int(j)]), "score": float(probs[local_i, int(j)])}
            for j in top_order
        ]
        out.at[global_pos, "misconception_top2"] = json.dumps(top2, ensure_ascii=False)

        if score < threshold:
            out.at[global_pos, "misconception_confidence_decision"] = "abstained_below_threshold"
            out.at[global_pos, "misconception_id"] = ""
            out.at[global_pos, "pipeline_status"] = "abstained_by_misconception_confidence"
            out.at[global_pos, "decision_trace"] = "correctness -> diagnosis_gate -> misconception_confidence -> abstain"
            continue

        out.at[global_pos, "misconception_confidence_decision"] = "accepted"
        expected_prefix = prefixes.get(concept_id)
        if not expected_prefix:
            out.at[global_pos, "misconception_id"] = ""
            out.at[global_pos, "pipeline_status"] = "abstained_concept_mismatch"
            out.at[global_pos, "decision_trace"] = "correctness -> diagnosis_gate -> confidence -> unsupported_concept_abstain"
        elif not candidate.startswith(expected_prefix):
            out.at[global_pos, "misconception_id"] = ""
            out.at[global_pos, "pipeline_status"] = "abstained_concept_mismatch"
            out.at[global_pos, "decision_trace"] = "correctness -> diagnosis_gate -> confidence -> concept_mismatch_abstain"
        else:
            out.at[global_pos, "misconception_id"] = candidate
            out.at[global_pos, "pipeline_status"] = "diagnosed"
            out.at[global_pos, "decision_trace"] = "correctness -> diagnosis_gate -> misconception_confidence -> diagnose"

    return out


def text_value(row: dict[str, str] | None, key: str, fallback: str = "") -> str:
    if not row:
        return fallback
    value = str(row.get(key, "")).strip()
    return value if value else fallback


def compose_feedback(
    prediction: dict[str, Any],
    input_row: dict[str, Any],
    taxonomy_map: dict[str, dict[str, str]],
    intervention_map: dict[str, list[dict[str, str]]],
) -> dict[str, Any]:
    status = str(prediction.get("pipeline_status", ""))
    correctness = str(prediction.get("correctness_label", ""))
    misconception_id = str(prediction.get("misconception_id", "")).strip()
    candidate = str(prediction.get("misconception_candidate", "")).strip()
    concept_id = str(input_row.get("concept_id", "")).strip()

    feedback: dict[str, Any] = {
        "feedback_mode": "",
        "feedback_title": "",
        "feedback_message": "",
        "feedback_hint": "",
        "feedback_explanation": "",
        "remediation_question": "",
        "expected_answer_points": "",
        "expected_learning_outcome": "",
        "selected_intervention_id": "",
        "selected_intervention_type": "",
        "selected_intervention_difficulty": "",
        "intervention_selection_reason": "",
        "intervention_validation_status": "not_available",
        "taxonomy_entry_found": False,
    }

    if status == "diagnosed" and misconception_id:
        tax = taxonomy_map.get(misconception_id) or taxonomy_map.get(candidate)
        variants = intervention_map.get(misconception_id) or intervention_map.get(candidate) or []
        feedback["taxonomy_entry_found"] = tax is not None
        short_name = text_value(tax, "short_name", misconception_id)

        score_raw = prediction.get("misconception_confidence_score", np.nan)
        threshold_raw = prediction.get("misconception_confidence_threshold", np.nan)
        try:
            score = float(score_raw)
            threshold = float(threshold_raw)
        except (TypeError, ValueError):
            score, threshold = float("nan"), float("nan")

        # Select a teaching format using the student's correctness and the
        # confidence margin. Raw scores are ranking scores, not calibrated probabilities.
        if np.isfinite(score) and np.isfinite(threshold) and score < threshold + 0.08:
            preferred_type = "micro_explanation"
            selection_reason = "near_confidence_threshold_use_easy_explanation"
        elif correctness == "partially_correct":
            preferred_type = "contrastive_question"
            selection_reason = "partially_correct_use_contrastive_transfer"
        else:
            preferred_type = "worked_example"
            selection_reason = "incorrect_use_step_by_step_worked_example"

        inter = next((v for v in variants if str(v.get("intervention_type", "")) == preferred_type), None)
        if inter is None:
            inter = next((v for v in variants if str(v.get("intervention_type", "")) == "micro_explanation"), None)
            if inter is None and variants:
                inter = variants[0]
            selection_reason += "_fallback_variant"

        if correctness == "partially_correct":
            feedback["feedback_mode"] = "partial_credit_targeted_remediation"
            feedback["feedback_title"] = "بداية جيدة — نراجع نقطة محددة"
            feedback["feedback_message"] = (
                f"إجابتك فيها جزء صحيح، لكن ظهر نمط قد يرتبط بفكرة «{short_name}». "
                "خلّينا نراجع الفكرة ونختبر فهمها بمثال قصير."
            )
        else:
            feedback["feedback_mode"] = "targeted_misconception_remediation"
            feedback["feedback_title"] = "نراجع الفكرة خطوة بخطوة"
            feedback["feedback_message"] = (
                f"ظهر في إجابتك نمط قد يرتبط بفكرة «{short_name}». "
                "سنوضح الفكرة ثم نختبر فهمك بسؤال مناسب."
            )

        if inter:
            feedback["selected_intervention_id"] = text_value(inter, "intervention_id")
            feedback["selected_intervention_type"] = text_value(inter, "intervention_type", preferred_type)
            feedback["selected_intervention_difficulty"] = text_value(inter, "difficulty")
            feedback["intervention_selection_reason"] = selection_reason
            feedback["feedback_hint"] = text_value(inter, "short_hint", text_value(tax, "intervention", "ابدأ بتوضيح الفكرة الأساسية ثم قارنها بمثال."))
            feedback["feedback_explanation"] = text_value(inter, "explanation", text_value(tax, "correct_belief", "راجع الفكرة الصحيحة المرتبطة بالسؤال."))
            feedback["remediation_question"] = text_value(inter, "remediation_question", "ممكن تشرح الفكرة بطريقتك وتذكر مثالًا يوضحها؟")
            feedback["expected_answer_points"] = text_value(inter, "expected_answer_points", "استخدم المفهوم الصحيح وطبّقه على مثال مناسب.")
            feedback["expected_learning_outcome"] = text_value(inter, "expected_learning_outcome")
            feedback["intervention_validation_status"] = text_value(inter, "validation_status", "not_provided")
        else:
            feedback["intervention_selection_reason"] = "no_intervention_variant_found"
            feedback["feedback_hint"] = text_value(tax, "intervention", "ابدأ بتوضيح الفكرة الأساسية ثم قارنها بمثال.")
            feedback["feedback_explanation"] = text_value(tax, "correct_belief", "راجع الفكرة الصحيحة المرتبطة بالسؤال." )
            feedback["remediation_question"] = "ممكن تشرح الفكرة بطريقتك وتذكر مثالًا يوضحها؟"
            feedback["expected_answer_points"] = "استخدم المفهوم الصحيح وطبّقه على مثال مناسب."
        return feedback

    if status == "abstained_by_diagnosis_gate":
        feedback.update({
            "feedback_mode": "diagnostic_clarification",
            "feedback_title": "محتاج أفهم طريقة تفكيرك أكثر",
            "feedback_message": "مش هافترض وجود مفهوم خاطئ محدد من الإجابة الحالية؛ محتاجين دليلًا أوضح قبل اختيار تشخيص.",
            "feedback_hint": "وضّح الخطوة أو القاعدة التي اعتمدت عليها في الوصول للإجابة.",
            "feedback_explanation": "لم يتم اختيار Misconception محدد؛ سنجمع توضيحًا إضافيًا أولًا.",
            "remediation_question": "ممكن تشرح خطوات تفكيرك أو تذكر مثالًا يوضح سبب اختيارك؟",
        })
    elif status == "abstained_by_misconception_confidence":
        feedback.update({
            "feedback_mode": "misconception_confidence_clarification",
            "feedback_title": "الإجابة محتاجة توضيحًا إضافيًا",
            "feedback_message": "الموديل لم يصل إلى درجة كافية لاختيار واحدة من الأفكار الاثنتي عشرة؛ لذلك لن نفرض تشخيصًا.",
            "feedback_hint": "أضف السبب أو القاعدة التي بنيت عليها إجابتك.",
            "feedback_explanation": "لا يوجد تشخيص محدد في هذه المرحلة؛ نحتاج توضيحًا قبل تقديم علاج خاص بفئة معينة.",
            "remediation_question": "ما السبب الذي يجعلك تختار هذه الإجابة؟ اشرحها في خطوة أو خطوتين؟",
        })
    elif status == "abstained_concept_mismatch":
        feedback.update({
            "feedback_mode": "concept_clarification",
            "feedback_title": "نحتاج توضيح ارتباط الإجابة بالمفهوم",
            "feedback_message": "التوقع لا يتطابق مع المفهوم المرتبط بالسؤال، لذلك لن أعرض تشخيصًا من مفهوم آخر.",
            "feedback_hint": "ارجع إلى المطلوب في السؤال وحدد المفهوم الذي تتحدث عنه.",
            "feedback_explanation": "تم إيقاف التشخيص لتجنب إسناد Misconception غير متوافق مع المفهوم.",
            "remediation_question": "أي جزء من السؤال اعتمدت عليه في تحديد إجابتك؟",
        })
    elif status == "abstained_insufficient_evidence":
        feedback.update({
            "feedback_mode": "request_elaboration",
            "feedback_title": "محتاج تفاصيل أكثر",
            "feedback_message": "الإجابة الحالية لا تحتوي على تفاصيل كافية لتقييم الفكرة أو تشخيص خطأ محدد.",
            "feedback_hint": "أضف سببًا واحدًا أو مثالًا صغيرًا يوضح تفكيرك.",
            "feedback_explanation": "سننتظر توضيحًا قبل إصدار حكم على الفهم.",
            "remediation_question": "هل يمكنك توضيح لماذا اخترت هذه الإجابة؟",
        })
    elif status == "no_misconception_for_correct_answer":
        feedback.update({
            "feedback_mode": "positive_reinforcement",
            "feedback_title": "إجابة صحيحة",
            "feedback_message": "أحسنت. إجابتك اجتازت تقييم الصحة الحالي؛ الخطوة التالية هي تطبيق الفكرة في موقف جديد.",
            "feedback_hint": "حاول شرح القاعدة بكلماتك، ثم استخدمها في مثال مختلف.",
            "feedback_explanation": "لم يتم إسناد Misconception لأن الإجابة صُنفت صحيحة.",
            "remediation_question": "هل تستطيع إعطاء مثال جديد يطبق الفكرة نفسها؟",
        })
    elif status == "off_topic":
        question = str(input_row.get("question_text", "")).strip()
        feedback.update({
            "feedback_mode": "rephrase_and_redirect",
            "feedback_title": "خلّينا نرجع للسؤال",
            "feedback_message": "إجابتك تبدو بعيدة عن المطلوب. اقرأ السؤال مرة أخرى وركّز على المفهوم الذي يسأل عنه.",
            "feedback_hint": question,
            "feedback_explanation": "لم يتم تقديم تشخيص مفاهيمي لإجابة خارج موضوع السؤال.",
            "remediation_question": "هل يمكنك إعادة الإجابة مباشرة عن السؤال؟",
        })
    else:
        feedback.update({
            "feedback_mode": "safe_fallback",
            "feedback_title": "نحتاج توضيحًا إضافيًا",
            "feedback_message": "لم يتم إصدار تشخيص تعليمي محدد لهذه الإجابة.",
            "feedback_hint": "أضف خطوة من طريقة تفكيرك.",
            "feedback_explanation": "تم اختيار مسار آمن بدلًا من افتراض Misconception.",
            "remediation_question": "ممكن تشرح كيف وصلت إلى إجابتك؟",
        })
    return feedback

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run integrated Adaptive Tutor inference with two abstention gates and deterministic feedback.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--correctness-bundle", type=Path, default=Path("artifacts/baseline_v0_3_0_20261117_171517/correctness_baseline.joblib"))
    parser.add_argument("--misconception-bundle", type=Path, default=Path("artifacts/baseline_v0_3_0_20261117_171517/misconception_baseline.joblib"))
    parser.add_argument("--gate-bundle", type=Path, default=Path("artifacts/diagnosis_gate_candidate_v0_3_0_20261117_190356/diagnosis_gate_candidate.joblib"))
    parser.add_argument("--open-set-report", type=Path, default=DEFAULT_OPEN_SET_REPORT)
    parser.add_argument("--taxonomy-csv", type=Path, default=DEFAULT_TAXONOMY)
    parser.add_argument("--interventions-csv", type=Path, default=DEFAULT_INTERVENTIONS)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke-test", action="store_true")
    mode.add_argument("--input-csv", type=Path, help="Unlabeled CSV: response_id(optional), question_id, concept_id, question_text, student_answer")
    parser.add_argument("--sample-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=240517)
    parser.add_argument("--expected-sklearn-version", default=base.EXPECTED_SKLEARN_VERSION)
    parser.add_argument("--acknowledge-synthetic-data", action="store_true", required=True)
    parser.add_argument("--record-user-approval-assumption", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    if args.sample_size < 1:
        raise ValueError("--sample-size must be >= 1")
    actual_sklearn = sklearn.__version__
    if args.expected_sklearn_version and actual_sklearn != args.expected_sklearn_version:
        raise RuntimeError(
            f"scikit-learn version mismatch: runtime={actual_sklearn}, expected={args.expected_sklearn_version}. "
            "Use the project .venv with the artifact's pinned version."
        )

    correctness_path = resolve(root, args.correctness_bundle)
    misconception_path = resolve(root, args.misconception_bundle)
    gate_path = resolve(root, args.gate_bundle)
    open_set_path = resolve(root, args.open_set_report)
    taxonomy_path = resolve(root, args.taxonomy_csv)
    interventions_path = resolve(root, args.interventions_csv)

    cb = base.load_bundle(correctness_path, "correctness bundle")
    mb = base.load_bundle(misconception_path, "misconception bundle")
    gb = base.load_bundle(gate_path, "Diagnosis Gate candidate bundle")
    engine = base.AdaptiveTutorInference(cb, mb, gb)
    misconception_threshold, threshold_report = read_open_set_threshold(open_set_path, misconception_path)
    taxonomy_map, intervention_map, reference_status = load_reference_tables(taxonomy_path, interventions_path)

    if args.smoke_test:
        input_frame = base.prepare_smoke_input(root, args.sample_size, args.seed)
        mode_name = "project_sample_smoke_test"
    else:
        input_frame = base.load_input_csv(resolve(root, args.input_csv))
        mode_name = "user_supplied_unlabeled_inference"
    input_frame = input_frame.reset_index(drop=True)

    predictions = base.run_inference(engine, input_frame).reset_index(drop=True)
    predictions = apply_open_set_policy(predictions, engine, input_frame, misconception_threshold)

    feedback_rows: list[dict[str, Any]] = []
    for i, pred in predictions.iterrows():
        feedback = compose_feedback(pred.to_dict(), input_frame.iloc[i].to_dict(), taxonomy_map, intervention_map)
        feedback_rows.append(feedback)
    feedback_frame = pd.DataFrame(feedback_rows)
    final = pd.concat([input_frame, predictions.drop(columns=[c for c in input_frame.columns if c in predictions.columns], errors="ignore"), feedback_frame], axis=1)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = root / "artifacts" / f"adaptive_feedback_candidate_v0_3_1_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    output_path = out_dir / "adaptive_feedback_predictions.csv"
    final.to_csv(output_path, index=False, encoding="utf-8-sig")

    report = {
        "status": "PASS",
        "task": "read_only_adaptive_feedback_engine_candidate_v0_3_1",
        "mode": mode_name,
        "created_at_local": datetime.now().astimezone().isoformat(),
        "runtime": {"python": sys.version.split()[0], "scikit_learn": actual_sklearn},
        "threshold_policy": {
            "diagnosis_gate_threshold": float(engine.threshold),
            "misconception_open_set_threshold": float(misconception_threshold),
            "misconception_score": "maximum row-normalized raw predict_proba across 12 classes",
            "selected_on": "validation split in referenced open-set report",
            "independently_calibrated_probability": False,
        },
        "input_rows": int(len(input_frame)),
        "output_rows": int(len(final)),
        "pipeline_status_counts": {str(k): int(v) for k, v in predictions["pipeline_status"].value_counts().items()},
        "feedback_mode_counts": {str(k): int(v) for k, v in feedback_frame["feedback_mode"].value_counts().items()},
        "specific_diagnosis_rows": int(predictions["misconception_id"].astype(str).str.strip().ne("").sum()),
        "selected_intervention_type_counts": {str(k): int(v) for k, v in feedback_frame.loc[feedback_frame["selected_intervention_type"].astype(str).str.strip().ne(""), "selected_intervention_type"].value_counts().items()},
        "selected_intervention_difficulty_counts": {str(k): int(v) for k, v in feedback_frame.loc[feedback_frame["selected_intervention_difficulty"].astype(str).str.strip().ne(""), "selected_intervention_difficulty"].value_counts().items()},
        "taxonomy_and_intervention_reference": {
            **reference_status,
            "taxonomy_labels_loaded": len(taxonomy_map),
            "intervention_keys_loaded": len(intervention_map),
            "missing_taxonomy_labels_used_in_predictions": sorted(
                set(predictions.loc[predictions["misconception_id"].astype(str).str.strip().ne(""), "misconception_id"].astype(str)) - set(taxonomy_map.keys())
            ),
        },
        "output_csv": str(output_path),
        "models_retrained": False,
        "threshold_reselected": False,
        "source_data_changed": False,
        "model_artifacts_changed": False,
        "production_approved": False,
        "user_approval_assumption_recorded": bool(args.record_user_approval_assumption),
        "limitations": [
            "This is a deterministic feedback candidate, not a validated instructional intervention study.",
            "Misconception max scores are raw row-normalized predict_proba ranking scores, not independently calibrated probabilities of correctness.",
            "Specific remediation text is loaded only from the supplied project taxonomy/intervention tables; missing entries use conservative generic prompts.",
            "Intervention validation_status values are preserved exactly as stored and are not silently upgraded.",
            "The v0.3.1 engine selects micro_explanation, worked_example, or contrastive_question variants by correctness and confidence margin; raw class scores are not calibrated probabilities.",
            "The model/data remain synthetic-procedural prototype artifacts; no real-student learning gain is established.",
        ],
    }
    report_path = out_dir / "adaptive_feedback_report.json"
    base.write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
