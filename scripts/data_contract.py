"""Independent row-level data contracts for Adaptive Tutor AI v0.3.0."""
import re

VALID_LABELS={"correct","partially_correct","incorrect","insufficient_evidence","off_topic"}
VALID_SPLITS={"train","validation","test_unseen_questions"}
STATUS_BY_LABEL={"correct":"no_misconception","insufficient_evidence":"insufficient_evidence","off_topic":"off_topic"}


def validate_question_record(row):
    errors=[]
    if not re.fullmatch(r"(?:GD|OG|RC|TV)_01_Q\d{3}",str(row.get("question_id",""))): errors.append("invalid_question_id")
    if row.get("concept_id") not in {"GD_01","OG_01","RC_01","TV_01"}: errors.append("invalid_question_concept")
    if not str(row.get("question_text","")).strip(): errors.append("missing_question_text")
    if row.get("review_status")!="pending_instructor_review": errors.append("question_review_status_not_pending")
    return errors


def validate_response_record(row, question_map, concept_names, misconception_map, question_split_map=None):
    errors=[]
    if not re.fullmatch(r"RSP_\d{5}",str(row.get("response_id",""))): errors.append("invalid_response_id")
    if not str(row.get("student_id","")).strip(): errors.append("missing_student_id")
    if not str(row.get("student_answer","")).strip(): errors.append("missing_student_answer")
    if row.get("correctness_label") not in VALID_LABELS: errors.append("invalid_correctness_label")
    if row.get("split") not in VALID_SPLITS: errors.append("invalid_split")
    q=question_map.get(row.get("question_id"))
    if q is None: errors.append("question_foreign_key_failure")
    else:
        if q.get("concept_id")!=row.get("concept_id"): errors.append("question_concept_foreign_key_failure")
        expected_answer=row.get("student_answer","")
        if row.get("input_answer_only")!=expected_answer: errors.append("input_answer_only_mismatch")
        expected_qa=f"Question: {q['question_text']}\nStudent answer: {expected_answer}"
        if row.get("input_question_answer")!=expected_qa: errors.append("input_question_answer_mismatch")
        cname=concept_names.get(row.get("concept_id"))
        expected_qca=f"Question: {q['question_text']}\nConcept: {cname}\nStudent answer: {expected_answer}"
        if row.get("input_question_concept_answer")!=expected_qca: errors.append("input_question_concept_answer_mismatch")
    mid=row.get("primary_misconception_id","")
    if mid:
        if mid not in misconception_map: errors.append("misconception_foreign_key_failure")
        elif misconception_map[mid].get("concept_id")!=row.get("concept_id"): errors.append("misconception_concept_foreign_key_failure")
    if question_split_map is not None and row.get("question_id") in question_split_map and question_split_map[row["question_id"]]!=row.get("split"):
        errors.append("question_split_leakage")
    answer=row.get("student_answer","")
    for field in ("evidence_span","correct_reasoning_span"):
        span=row.get(field,"")
        if span and span not in answer: errors.append(f"{field}_not_exact_substring")
    label=row.get("correctness_label"); status=row.get("diagnosis_status")
    if label in STATUS_BY_LABEL and status!=STATUS_BY_LABEL[label]: errors.append("correctness_diagnosis_status_inconsistent")
    if label in {"incorrect","partially_correct"}:
        if mid and status!="diagnosed_single": errors.append("specific_diagnosis_status_inconsistent")
        if not mid and status!="unclassified_error": errors.append("unclassified_diagnosis_status_inconsistent")
    if label=="partially_correct" and (not row.get("evidence_span") or not row.get("correct_reasoning_span")):
        errors.append("partial_response_missing_both_spans")
    if label=="incorrect" and row.get("correct_reasoning_span"):
        errors.append("incorrect_response_has_correct_span")
    if row.get("response_origin")!="synthetic_procedural": errors.append("invalid_provenance")
    if row.get("review_status")!="pending_human_review": errors.append("review_status_not_pending")
    return errors


def validate_class_distribution(counts, expected):
    return dict(counts)==dict(expected)
