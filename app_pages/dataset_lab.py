"""Inspect the separately preserved synthetic v0.3 research dataset."""
from pathlib import Path

import pandas as pd
import streamlit as st
from ui_theme import render_page_header

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research_v0_3" / "data"


@st.cache_data
def load_dataset_summary():
    processed = DATA / "processed"
    split_dir = DATA / "splits"
    responses = pd.read_csv(processed / "responses_master.csv", usecols=[
        "response_id", "concept_id", "correctness_label", "primary_misconception_id",
        "response_origin", "review_status", "split",
    ])
    questions = pd.read_csv(processed / "questions.csv", usecols=["question_id", "concept_id"])
    misconceptions = pd.read_csv(processed / "misconceptions.csv", usecols=["misconception_id", "concept_id"])
    split_counts = {
        name: len(pd.read_csv(split_dir / f"{name}.csv", usecols=["response_id"]))
        for name in ("train", "validation", "test_unseen_questions")
    }
    return responses, questions, misconceptions, split_counts


render_page_header(
    "Dataset lab",
    "Explore the separate synthetic research corpus and its coverage without mixing it into student predictions.",
    "Adaptive Tutor · Research",
)
st.warning(
    "The v0.3 responses are procedurally synthetic and still pending human review. Their size is not evidence of "
    "real-student accuracy. The current Student dashboard continues to use the original trained model and policy."
)

try:
    responses, questions, misconceptions, splits = load_dataset_summary()
except (FileNotFoundError, ValueError) as exc:
    st.error(f"The v0.3 research dataset could not be loaded: {exc}")
    st.stop()

with st.container(horizontal=True):
    st.metric("Synthetic response records", f"{len(responses):,}", border=True)
    st.metric("Question bank", f"{questions.question_id.nunique():,}", border=True)
    st.metric("Concepts", f"{questions.concept_id.nunique():,}", border=True)
    st.metric("Misconception labels", f"{misconceptions.misconception_id.nunique():,}", border=True)

st.subheader("Question-held-out splits")
split_frame = pd.DataFrame([{"split": name, "responses": count} for name, count in splits.items()])
st.bar_chart(split_frame.set_index("split"), y="responses")

st.subheader("Label and provenance counts")
left, right = st.columns(2)
with left:
    st.markdown("**Correctness labels**")
    st.dataframe(responses.correctness_label.value_counts().rename_axis("label").rename("records").reset_index(), hide_index=True)
with right:
    st.markdown("**Response source**")
    st.dataframe(responses.response_origin.value_counts().rename_axis("origin").rename("records").reset_index(), hide_index=True)

st.subheader("Human review status")
st.dataframe(responses.review_status.value_counts().rename_axis("status").rename("records").reset_index(), hide_index=True)
st.caption(
    "The v0.3 pipeline and audit reports are under research_v0_3/. Candidate models from that source are retained "
    "as research artifacts; they do not replace or feed predictions from the current demo model."
)
