from uuid import uuid4

import pandas as pd
import streamlit as st
from ui_theme import render_page_header

from demo_support import (
    get_adaptive_policy,
    get_engine,
    get_learner_store,
    get_question_bank,
    humanize_label,
    teacher_review_status,
)

render_page_header(
    "Student dashboard",
    "Practice machine-learning concepts, get cautious feedback, and continue with a targeted activity.",
    "Adaptive Tutor · Student",
)
provider = st.radio(
    "Choose how to check your answer",
    ["Gemini first (automatic LinearSVC fallback)", "LinearSVC directly"],
    index=0,
    horizontal=True,
    key="student_provider",
)

if provider == "Gemini first (automatic LinearSVC fallback)":
    from app_pages.gemini_student import render_gemini_student

    render_gemini_student()
    st.stop()

st.write("Enter a question and your answer to get feedback from the existing Adaptive Tutor model.")
st.info(
    "The model was trained on English answers about these course concepts. A high confidence score does not prove "
    "an answer is relevant; answers with no recognizable course vocabulary are sent for review. Older saved attempts "
    "remain historical and are not changed automatically."
)
student_id = st.text_input(
    "Demo student ID",
    value="student-01",
    max_chars=64,
    help="This is a demo profile ID, not a password or secure login.",
    key="demo_student_id",
)
question_bank = get_question_bank()
bank_questions = question_bank.questions()
CUSTOM_QUESTION = "__custom__"


def _use_next_question(question_id):
    st.session_state["question_bank_choice"] = question_id

with st.container(border=True):
    with st.form("student_answer_form"):
        question_choice = st.selectbox(
            "Choose a practice question",
            options=[CUSTOM_QUESTION] + [item["question_id"] for item in bank_questions],
            format_func=lambda question_id: (
                "Write my own question" if question_id == CUSTOM_QUESTION else
                f"{humanize_label(question_bank.get(question_id)['concept'])}: {question_bank.get(question_id)['question']}"
            ),
            key="question_bank_choice",
        )
        selected_question = question_bank.get(question_choice)
        if selected_question is None:
            question = st.text_area(
                "Question",
                placeholder="Type or paste the question you are answering",
                height=100,
                key="student_question",
            )
        else:
            question = selected_question["question"]
            st.markdown("**Question**")
            st.write(question)
        answer = st.text_area(
            "Your answer",
            placeholder="Explain your thinking in your own words",
            height=150,
            key="student_answer",
        )
        submitted = st.form_submit_button("Check my answer", type="primary", icon=":material/send:", key="submit_answer")

if submitted:
    if not student_id.strip():
        st.error("Please enter a demo student ID so this attempt can be saved to your history.")
    elif not question.strip() or not answer.strip():
        st.error("Please enter both the question and your answer.")
    else:
        try:
            question_id = selected_question["question_id"] if selected_question else f"demo-{uuid4().hex[:12]}"
            concept = selected_question["concept"] if selected_question else None
            result = get_engine().decide(
                answer=answer.strip(),
                question_id=question_id,
                question=question.strip(),
                student_id=student_id.strip(),
            )
            get_learner_store().record_attempt(
                student_id.strip(),
                question_id,
                question.strip(),
                answer.strip(),
                result,
                concept=concept,
            )
            recommendation = get_adaptive_policy().recommend(
                student_id.strip(), question_id, result["decision"], result["predicted"]
            )
            st.session_state["last_student_result"] = {
                "result": result,
                "question": question.strip(),
                "student_id": student_id.strip(),
                "question_id": question_id,
                "recommendation": recommendation,
                "input_guard_version": 1,
            }
        except (FileNotFoundError, KeyError, ValueError) as exc:
            st.error(f"The demo could not process this answer: {exc}")

saved = st.session_state.get("last_student_result")
if saved and saved.get("input_guard_version") != 1 and saved["student_id"] == student_id.strip():
    st.warning("This result was produced before the answer-quality check. Submit the answer again to get an updated result.")
elif saved and saved["student_id"] == student_id.strip():
    result = saved["result"]
    reviewed_attempt = None
    if result.get("review_id"):
        reviewed_attempt = next(
            (row for row in get_learner_store().list_for_student(student_id.strip())
             if row["review_id"] == result["review_id"] and row["final_label"] is not None),
            None,
        )
    st.subheader("Your feedback")
    st.caption(f"Question: {saved['question']}")
    with st.container(border=True):
        if result.get("review_reason"):
            st.metric("Model confidence", "Not reliable for this answer")
            st.caption("The raw score is hidden because this answer was flagged for teacher review.")
        else:
            st.metric("Model confidence", f"{result['confidence']:.1%}")
            st.caption(f"Decision threshold for this prediction: {result['tau']:.0%}")

        if result["decision"] == "accept_correct":
            st.success("The model predicts that your answer is correct.")
        elif result["decision"] == "misconception_hint":
            st.warning(f"The model noticed a possible misconception: {humanize_label(result['misconception'])}.")
            st.markdown("**Try this hint:** " + result["hint"])
        elif reviewed_attempt is not None:
            st.info("Your teacher reviewed this answer.")
            st.write(f"Teacher-confirmed label: **{humanize_label(reviewed_attempt['final_label'])}**")
            if reviewed_attempt.get("reviewer_feedback"):
                st.markdown("**Teacher feedback:** " + reviewed_attempt["reviewer_feedback"])
        else:
            # The existing policy intentionally withholds the predicted class on needs_review.
            st.info(result["student_message"])
            st.write("No diagnosis is shown while the model is below its confidence threshold.")
            st.caption("Your teacher can review the answer in the Teacher dashboard.")

    recommendation = saved.get("recommendation")
    if reviewed_attempt is not None and saved.get("question_id"):
        recommendation = get_adaptive_policy().recommend(
            student_id.strip(), saved["question_id"], result["decision"],
            result["predicted"], reviewed_attempt["final_label"],
        )
    if recommendation:
        st.markdown("**Next adaptive activity**")
        st.write(recommendation["message"])
        next_question = recommendation.get("question")
        if next_question:
            st.info(f"{humanize_label(next_question['activity_type'])}: {next_question['question']}")
            st.button(
                "Use this question next",
                key="use_next_activity",
                on_click=_use_next_question,
                args=(next_question["question_id"],),
            )

st.divider()
st.subheader("Your activity history")
attempts = get_learner_store().list_for_student(student_id) if student_id.strip() else []
if attempts:
    waiting = sum(row["decision"] == "needs_review" and row["final_label"] is None for row in attempts)
    teacher_correct = sum(row["final_label"] == "correct" for row in attempts)
    mastery = get_learner_store().list_mastery(student_id)
    evidence_count = sum(item["total_evidence"] for item in mastery)
    with st.container(horizontal=True):
        st.metric("Saved attempts", len(attempts), border=True)
        st.metric("Waiting for teacher", waiting, border=True)
        st.metric("Teacher-confirmed correct", teacher_correct, border=True)
        st.metric("Mastery evidence points", evidence_count, border=True)

    if mastery:
        st.markdown("**Mastery by concept** (confident accept predictions count positive; confident misconception predictions count negative; teacher labels count after review)")
        mastery_df = pd.DataFrame(mastery)
        mastery_df["concept"] = mastery_df["concept"].map(humanize_label)
        st.dataframe(
            mastery_df[["concept", "score", "correct_evidence", "total_evidence"]],
            column_config={
                "score": st.column_config.ProgressColumn("Mastery evidence", min_value=0, max_value=1, format="percent"),
                "correct_evidence": st.column_config.NumberColumn("Correct evidence"),
                "total_evidence": st.column_config.NumberColumn("Total evidence"),
            },
            hide_index=True,
        )
    latest = attempts[0]
    if latest["concept"] and latest["final_label"] is not None and latest["decision"] == "needs_review":
        recommendation = get_adaptive_policy().recommend(
            student_id, latest["question_id"], latest["decision"], latest["predicted_class"], latest["final_label"]
        )
        st.markdown("**Next activity after the teacher's review**")
        st.write(recommendation["message"])
        if recommendation.get("question"):
            next_question = recommendation["question"]
            st.info(f"{humanize_label(next_question['activity_type'])}: {next_question['question']}")
            st.button(
                "Use reviewed next question",
                key="use_reviewed_next_activity",
                on_click=_use_next_question,
                args=(next_question["question_id"],),
            )

    history = pd.DataFrame(attempts)
    history["final_label"] = history.apply(
        lambda row: teacher_review_status(row["decision"], row["final_label"]), axis=1
    )
    history["decision"] = history["decision"].map(humanize_label)
    history.loc[history["decision"] == "Needs review", "confidence"] = None
    st.dataframe(
        history[["created_at", "question", "concept", "student_answer", "decision", "confidence", "final_label", "reviewer_feedback"]],
        column_config={
            "created_at": st.column_config.DatetimeColumn("Submitted (UTC)"),
            "confidence": st.column_config.NumberColumn("Confidence (automatic decisions)", format="percent"),
        },
        hide_index=True,
    )
else:
    st.info("No attempts saved for this demo student ID yet.")

st.caption("This is a classroom demo. Model feedback is a prediction, not a final grade. The demo ID is not secure login. Mastery is a simple evidence score, not a validated learning assessment; pending reviews do not count. Question difficulty has not yet been reviewed by a teacher, so the app will not claim that a question is easier or harder.")
