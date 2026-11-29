from pathlib import Path
import os
import pandas as pd
ROOT=Path(os.environ.get("ADAPTIVE_TUTOR_DATA_ROOT", Path(__file__).resolve().parents[1]))

def test_all_taxonomy_entries_have_review_and_boundaries():
    m=pd.read_csv(ROOT/'data/processed/misconceptions.csv',keep_default_na=False,encoding='utf-8-sig')
    for c in ['misconception_definition','correct_understanding','common_false_beliefs','boundary_rules','confusable_categories','remediation_reference','review_status']:
        assert c in m.columns and (m[c].astype(str).str.len()>0).all()
    assert set(m.review_status)=={'pending_sme_review'}

def test_rc_threshold_questions_explicitly_cover_thresholds():
    q=pd.read_csv(ROOT/'data/processed/questions.csv',keep_default_na=False,encoding='utf-8-sig')
    rc=q[q.concept_id=='RC_01']
    assert len(rc)==40
    assert rc.question_text.str.lower().str.contains('threshold').all()
    assert rc.question_text.str.lower().str.contains('logistic regression').all()

def test_gradient_descent_question_explicitly_states_minimization():
    q=pd.read_csv(ROOT/'data/processed/questions.csv',keep_default_na=False,encoding='utf-8-sig')
    gd=q[q.concept_id=='GD_01']
    assert gd.question_text.str.lower().str.contains('minimization').all()
    assert gd.question_text.str.lower().str.contains('gradient descent').all()
