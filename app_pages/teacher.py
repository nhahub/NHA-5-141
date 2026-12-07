import pandas as pd
import streamlit as st
from ui_theme import render_page_header
from pathlib import Path

from demo_support import (
    get_engine, get_generated_question_store, get_learner_store, get_question_bank,
    get_question_generation_service, humanize_label, load_project_metrics,
)
from question_generation import approve_candidate

render_page_header(
    "Teacher dashboard",
    "Review uncertain answers, confirm a final label, and give students specific next-step feedback.",
    "Adaptive Tutor · Teacher",
)

metrics = load_project_metrics()
test = metrics["test"]
st.subheader("Model evaluation")
with st.container(horizontal=True):
    st.metric("Held-out test coverage", f"{test['coverage']:.1%}", border=True)
    st.metric("Sent to review in test", f"{test['review_rate']:.1%}", border=True)
    st.metric("False positives on correct answers", f"{test['false_positive']:.1%}", border=True)
    st.metric("False negatives on misconception answers", f"{test['false_negative']:.1%}", border=True)
st.caption(
    f"Recorded evaluation artifacts: {metrics['dataset_rows']:,} dataset rows and "
    f"{metrics['test_rows']:,} held-out test answers. These are offline test results, not live classroom accuracy."
)

with st.expander("Per-class test results"):
    by_class = metrics["per_class"].copy()
    by_class["class"] = by_class["cls"].map(humanize_label)
    st.bar_chart(by_class.set_index("class")["auto_pct"], y_label="Automatic decision rate")
    st.dataframe(
        by_class[["class", "n", "auto_n", "review_n", "auto_precision", "recall_strict"]],
        column_config={
            "n": st.column_config.NumberColumn("Test answers"),
            "auto_n": st.column_config.NumberColumn("Automatic decisions"),
            "review_n": st.column_config.NumberColumn("Sent to review"),
            "auto_precision": st.column_config.NumberColumn("Auto precision", format="percent"),
            "recall_strict": st.column_config.NumberColumn("Strict recall", format="percent"),
        },
        hide_index=True,
    )

engine = get_engine()
records = engine.reviews.list_all()
pending = [record for record in records if record["status"] == "pending"]
reviewed = [record for record in records if record["status"] == "reviewed"]
st.subheader("Live demo review queue")
with st.container(horizontal=True):
    st.metric("Waiting for review", len(pending), border=True)
    st.metric("Reviewed answers", len(reviewed), border=True)

if not pending:
    st.info("There are no answers waiting for review yet. Low-confidence student answers will appear here.")
else:
    classes = list(engine.teacher_labels)
    pending_by_id = {record["review_id"]: record for record in pending}
    selected_id = st.selectbox(
        "Choose an answer to review",
        options=list(pending_by_id),
        format_func=lambda rid: (
            f"{pending_by_id[rid].get('question_id', rid)} — "
            f"{humanize_label(pending_by_id[rid]['predicted_class'])} — "
            f"{pending_by_id[rid]['confidence']:.0%} confidence"
        ),
        key="selected_review_id",
    )
    record = pending_by_id[selected_id]
    with st.container(border=True):
        st.markdown("**Question**")
        st.write(record.get("question") or "Question text was not saved for this older record.")
        st.caption(f"Demo student ID: {record.get('student_id') or 'not recorded'}")
        st.markdown("**Student answer**")
        st.write(record["student_answer"])
        st.caption(
            f"Model prediction: {humanize_label(record['predicted_class'])} · "
            f"Confidence: {record['confidence']:.1%} · "
            f"Submitted: {record['created_at']}"
        )

    with st.form("teacher_review_form", border=True):
        final_label = st.selectbox(
            "Final label",
            options=classes,
            index=None,
            placeholder="Choose the final label",
            format_func=humanize_label,
            help="Choose the label that best matches the answer. Use Incorrect when the answer is wrong but does not fit a listed misconception. The model's guess is not pre-selected.",
            key="review_final_label",
        )
        reviewer = st.text_input("Teacher name (optional)", max_chars=80, key="reviewer_name")
        feedback = st.text_area("Feedback for the student (optional)", height=100, key="teacher_feedback")
        save = st.form_submit_button("Save teacher review", type="primary", icon=":material/save:", key="save_teacher_review")

    if save and final_label is None:
        st.error("Please choose a final label before saving. The model's guess is not applied automatically.")
    elif save:
        try:
            resolved = engine.apply_review(
                selected_id,
                final_label,
                reviewer_id=reviewer.strip() or None,
                reviewer_feedback=feedback.strip() or None,
            )
            get_learner_store().apply_teacher_review(resolved)
            st.success(f"Review saved with final label: {humanize_label(resolved['final_label'])}.")
            st.rerun()
        except (KeyError, ValueError) as exc:
            st.error(f"This review could not be saved: {exc}")

if reviewed:
    with st.expander("Recently saved teacher reviews"):
        history = pd.DataFrame(reviewed).sort_values("reviewed_at", ascending=False)
        history["predicted_class"] = history["predicted_class"].map(humanize_label)
        history["final_label"] = history["final_label"].map(humanize_label)
        st.dataframe(
            history[["reviewed_at", "student_id", "question", "student_answer", "predicted_class", "final_label", "reviewer_id", "reviewer_feedback"]],
            column_config={"reviewed_at": st.column_config.DatetimeColumn("Reviewed (UTC)")},
            hide_index=True,
        )

st.divider()
st.subheader("Question authoring and review")
st.caption(
    "Bedrock drafts are opt-in, structurally checked, and saved as pending. "
    "A teacher must verify the concept, wording, difficulty, answer key, and rubric before approval."
)
try:
    generation_service = get_question_generation_service()
except Exception as exc:
    generation_service = None
    st.error(f"Bedrock question generation could not initialize: {type(exc).__name__}: {exc}")

if generation_service is None:
    st.info(
        "Draft generation is disabled by default. To enable it, configure Bedrock access, "
        "set ADAPTIVE_TUTOR_ENABLE_BEDROCK_QUESTION_GENERATION=true and "
        "ADAPTIVE_TUTOR_BEDROCK_MODEL_ID, then restart Streamlit."
    )
else:
    bank_for_generation = get_question_bank()
    with st.form("generate_question_form", border=True):
        concept = st.selectbox("Concept", sorted({item["concept"] for item in bank_for_generation.questions()}))
        question_type = st.selectbox("Question type", ["written", "mcq"])
        difficulty = st.slider("Draft difficulty", 1, 5, 2)
        generate = st.form_submit_button("Generate draft for teacher review", type="primary")
    if generate:
        try:
            result = generation_service.generate(concept, question_type, difficulty)
            if result["saved"]:
                st.success("Draft saved to the pending teacher question queue. It is not in the student bank yet.")
            else:
                st.error("Draft failed deterministic validation; it was not saved.")
                st.write(result["validation"]["errors"])
        except Exception as exc:
            st.error(f"Question generation failed safely: {type(exc).__name__}: {exc}")

candidate_store = get_generated_question_store()
pending_questions = candidate_store.list_by_status("pending_teacher_review")
st.markdown("#### Generated question queue")
if not pending_questions:
    st.info("No generated question drafts are waiting for review.")
else:
    candidate_map = {item["candidate_id"]: item for item in pending_questions}
    candidate_id = st.selectbox("Choose a generated draft", list(candidate_map), key="generated_question_candidate")
    candidate = candidate_map[candidate_id]
    payload = candidate["payload"]
    validation = candidate["validation"]
    with st.container(border=True):
        st.write(f"**Concept:** {payload['concept']} · **Type:** {payload['question_type']} · **Difficulty:** {payload['difficulty']}/5")
        st.markdown("**Question**")
        st.write(payload["question"])
        st.markdown("**Expected answer**")
        st.write(payload["correct_answer"])
        st.markdown("**Rubric**")
        st.write(payload["rubric"])
        if payload.get("answer_options"):
            st.write({chr(ord('A') + i): text for i, text in enumerate(payload["answer_options"])})
            st.write(f"Draft answer key: {payload.get('correct_option')}")
        st.markdown("**Source reference to verify**")
        st.write(payload.get("source_reference", "Missing"))
        semantic = validation.get("semantic_review", {})
        st.caption(f"Automated status: {validation.get('validation_status')}. This is not teacher approval.")
        if semantic:
            st.json(semantic)

    with st.form("generated_question_review_form", border=True):
        reviewer = st.text_input("Teacher / SME name", max_chars=80, key="generated_question_reviewer")
        verified = st.checkbox(
            "I checked concept alignment, clarity, difficulty, answer-key correctness, and rubric coverage.",
            key="generated_question_verified",
        )
        notes = st.text_area("Teacher review notes", key="generated_question_notes")
        left, right = st.columns(2)
        approve = left.form_submit_button("Approve and add to question bank", type="primary")
        reject = right.form_submit_button("Reject draft")
    if approve:
        if not verified:
            st.error("Confirm the content checks before approving this question.")
        else:
            try:
                approve_candidate(
                    candidate_store, candidate_id, reviewer, get_question_bank(),
                    Path(__file__).resolve().parent.parent / "data" / "question_bank_reviewed.csv",
                    notes,
                )
                get_question_bank.clear()
                st.success("Teacher-approved question added to the reviewed question bank.")
                st.rerun()
            except Exception as exc:
                st.error(f"Question was not approved: {type(exc).__name__}: {exc}")
    elif reject:
        try:
            candidate_store.resolve(candidate_id, "rejected", reviewer, notes)
            st.success("Draft rejected and kept out of the student question bank.")
            st.rerun()
        except Exception as exc:
            st.error(f"Could not reject draft: {type(exc).__name__}: {exc}")

st.caption("Human labels are saved separately from model predictions and are not automatically used to retrain the model.")
