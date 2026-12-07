"""Shared helpers for the local Streamlit demo."""
import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from adaptive_engine import DecisionEngine
from adaptive_policy import AdaptivePolicy
from aws_integration import build_hint_provider, build_review_store
from learner_store import SQLiteLearnerStore
from question_bank import QuestionBank
from generated_question_store import GeneratedQuestionStore
from question_generation import build_question_generation_service

BASE = Path(__file__).resolve().parent


@st.cache_resource
def get_engine():
    """Load the existing calibrated model once and use the local persistent review queue."""
    cfg = json.loads((BASE / "results" / "threshold.json").read_text(encoding="utf-8"))
    db_path = Path(os.environ.get("ADAPTIVE_TUTOR_REVIEW_DB", BASE / "data" / "reviews.db"))
    store = build_review_store(cfg["classes"], db_path)
    return DecisionEngine(cfg=cfg, review_store=store, hint_provider=build_hint_provider())


@st.cache_resource
def get_learner_store():
    """The local demo keeps attempt history in SQLite, including when review storage is prepared for DynamoDB."""
    db_path = Path(os.environ.get("ADAPTIVE_TUTOR_REVIEW_DB", BASE / "data" / "reviews.db"))
    return SQLiteLearnerStore(db_path)


@st.cache_resource
def get_question_bank():
    return QuestionBank.from_dataset()


@st.cache_resource
def get_generated_question_store():
    path = Path(os.environ.get("ADAPTIVE_TUTOR_GENERATED_QUESTION_DB", BASE / "data" / "generated_questions.db"))
    return GeneratedQuestionStore(path)


@st.cache_resource
def get_question_generation_service():
    return build_question_generation_service(get_question_bank(), get_generated_question_store())


@st.cache_resource
def get_adaptive_policy():
    return AdaptivePolicy(get_learner_store(), get_question_bank())


@st.cache_data
def load_project_metrics():
    """Read evaluation artifacts produced by decision_layer.py; these are not live predictions."""
    results = BASE / "results"
    test = pd.read_csv(results / "decision_layer_test.csv", index_col=0)
    per_class = pd.read_csv(results / "per_class_report_test.csv")
    baseline = pd.read_csv(results / "baseline_test.csv", index_col=0).iloc[:, 0]
    dataset_rows = len(pd.read_csv(BASE / "data" / "misconceptions.csv"))
    return {
        "test": test.loc["decision_layer_global_tau"],
        "per_class": per_class,
        "baseline": baseline,
        "dataset_rows": dataset_rows,
        "test_rows": int(per_class["n"].sum()),
    }


def humanize_label(label):
    return str(label).replace("_", " ").capitalize()


def teacher_review_status(decision, final_label):
    """Describe whether an attempt is actually waiting in the teacher queue."""
    if final_label:
        return humanize_label(final_label)
    if decision == "needs_review":
        return "Waiting for teacher review"
    return "Automatic result; not sent to teacher"
