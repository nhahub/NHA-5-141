"""Student-facing Gemini-first research flow with a LinearSVC fallback."""
import hashlib

import streamlit as st

from gemini_integration import (
    get_gemini_api_key,
    get_gemini_model,
    load_gemini_research_data,
    run_gemini_with_fallback,
    sample_answer_for_question,
)


def render_gemini_student():
    st.write("Gemini is tried first. If it is disabled or unavailable, the same answer is checked by LinearSVC.")
    st.warning(
        "The Gemini question bank and examples are synthetic research material. Use only synthetic or anonymized "
        "text. Gemini sends the question and answer to Google; this research flow does not save attempts, grades, "
        "or teacher reviews. Choose LinearSVC directly for the regular saved student workflow."
    )
    try:
        questions, _, _, _ = load_gemini_research_data()
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Gemini research questions could not be loaded: {exc}")
        st.info("Choose LinearSVC directly above to continue with the regular tutor.")
        return

    question_ids = questions["question_id"].tolist()
    selected_id = st.selectbox(
        "Practice question",
        question_ids,
        format_func=lambda qid: (
            f"{questions.loc[questions.question_id.eq(qid), 'concept_id'].iloc[0]} — "
            f"{questions.loc[questions.question_id.eq(qid), 'question_text'].iloc[0]}"
        ),
        key="gemini_student_question_choice",
    )
    selected = questions.loc[questions["question_id"].eq(selected_id)].iloc[0]
    st.markdown("**Question**")
    st.write(selected["question_text"])
    st.caption(f"Concept: {selected['concept_id']} · synthetic research question")

    answer = st.text_area(
        "Your synthetic test answer",
        value=sample_answer_for_question(selected_id),
        height=140,
        help="This sample comes from the synthetic training split. Do not enter real student data or personal information.",
        key="gemini_student_answer",
    )
    confirmed = st.checkbox(
        "I confirm this is synthetic/anonymized test text with no personal information.",
        key="gemini_student_privacy_confirmed",
    )
    api_key = get_gemini_api_key()
    model_name = get_gemini_model()
    if not api_key:
        st.caption("Gemini API key is not configured; submitting will use the LinearSVC fallback.")

    if st.button("Check answer", type="primary", key="gemini_student_submit"):
        if not answer.strip():
            st.error("Enter an answer first.")
        elif not confirmed:
            st.error("Confirm that the answer is synthetic/anonymized before continuing.")
        else:
            try:
                with st.spinner("Checking with Gemini; trying the alternate model if the first is busy..."):
                    outcome = run_gemini_with_fallback(
                        selected_id, selected["question_text"], answer,
                        api_key=api_key, model=model_name, synthetic_opt_in=True,
                    )
                st.session_state["gemini_student_result"] = {
                    "question_id": selected_id,
                    "answer_digest": hashlib.sha256(answer.encode("utf-8")).hexdigest(),
                    **outcome,
                }
            except Exception as exc:
                st.error(f"Gemini and LinearSVC could not process this answer: {exc}")

    saved = st.session_state.get("gemini_student_result")
    digest = hashlib.sha256(answer.encode("utf-8")).hexdigest()
    if not saved or saved.get("question_id") != selected_id or saved.get("answer_digest") != digest:
        return

    result = saved["result"]
    if saved["provider"] == "linear_svc":
        st.subheader("LinearSVC result")
        reason = saved.get("fallback_reason") or "Gemini did not return a usable result"
        st.info(f"Gemini was unavailable ({reason}), so the existing LinearSVC model checked this answer.")
        if result.get("review_reason"):
            st.metric("Model confidence", "Not reliable for this answer")
        else:
            st.metric("Model confidence", f"{result['confidence']:.1%}")
            st.caption(f"Decision threshold: {result['tau']:.0%}")
        if result["decision"] == "accept_correct":
            st.success("LinearSVC predicts that your answer is correct.")
        elif result["decision"] == "misconception_hint":
            st.warning(f"Possible misconception: {result['misconception'].replace('_', ' ')}.")
            st.markdown("**Try this hint:** " + result["hint"])
        else:
            st.info(result["student_message"])
        st.caption("This fallback research check is not saved to student history or the teacher review queue.")
        return

    if result.get("available") is True and result.get("status") == "completed":
        st.subheader("Gemini feedback (research preview)")
        if saved.get("fallback_reason"):
            st.info(f"The primary model was busy; Gemini answered using {saved.get('model_used')}.")
        st.caption("Gemini confidence is uncalibrated and is not a grade.")
        st.metric("Correctness assessment", str(result.get("correctness", "unknown")).replace("_", " ").title())
        st.metric("Gemini self-estimated confidence", f"{float(result.get('confidence', 0.0)):.0%}")
        if result.get("feedback"):
            st.markdown("**Draft feedback**")
            st.write(result["feedback"])
        if result.get("key_points"):
            st.markdown("**Key-point coverage**")
            st.dataframe(result["key_points"], hide_index=True)
        candidates = result.get("misconception_candidates", [])
        if candidates:
            st.markdown("**Misconception candidates (need teacher review)**")
            st.dataframe(candidates, hide_index=True)
        if result.get("follow_up_question"):
            st.markdown("**Suggested follow-up question**")
            st.write(result["follow_up_question"])
        st.caption("This Gemini research check is not saved to student history, grades, or teacher reviews.")
    else:
        st.warning("Gemini did not return a usable result; the existing LinearSVC fallback was used.")
