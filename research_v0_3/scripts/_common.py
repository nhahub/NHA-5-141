from pathlib import Path
import json, re, unicodedata, sys
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
PROC=ROOT/'data'/'processed'; SPLITS=ROOT/'data'/'splits'; REPORTS=ROOT/'reports'
CONCEPT_IDS={'RC_01','OG_01','TV_01','GD_01'}
CORRECTNESS={'correct','partially_correct','incorrect','insufficient_evidence','off_topic'}
DIAG_STATUSES={'diagnosed_single','diagnosed_multiple','no_misconception','unclassified_error','insufficient_evidence','off_topic','needs_human_review'}
MISCONCEPTION_IDS={
'RC_M01_TARGET_TYPE_REVERSAL':'RC_01','RC_M02_LOGISTIC_NAME_CONFUSION':'RC_01','RC_M03_FIXED_THRESHOLD_ALWAYS_OPTIMAL':'RC_01',
'OG_M01_TRAIN_SCORE_GUARANTEES_GENERALIZATION':'OG_01','OG_M02_COMPLEXITY_ALWAYS_BETTER':'OG_01','OG_M03_OVERFIT_UNDERFIT_REVERSED':'OG_01',
'TV_M01_VALIDATION_FITS_WEIGHTS':'TV_01','TV_M02_TEST_SET_TUNING':'TV_01','TV_M03_SPLITS_INTERCHANGEABLE':'TV_01',
'GD_M01_HIGH_LR_ALWAYS_BETTER':'GD_01','GD_M02_GRADIENT_DIRECTION_CONFUSION':'GD_01','GD_M03_LR_EPOCHS_CONFUSION':'GD_01'}
REQUIRED={
'concepts.csv':['concept_id','concept_name','description','learning_objectives','included_subtopics'],
'questions.csv':['question_id','concept_id','subtopic','question_type','difficulty','cognitive_level','question_text','reference_answer','expected_key_points','possible_misconception_ids','answer_key_source','question_authoring_method','review_status'],
'misconceptions.csv':['misconception_id','concept_id','misconception_name','misconception_definition','correct_understanding','common_false_beliefs','positive_examples','negative_examples','borderline_cases','boundary_rules','confusable_categories','remediation_reference','review_status'],
'responses_master.csv':['response_id','question_id','student_id','student_answer','correctness_label','correctness_rationale','evidence_span','diagnosis_status','primary_misconception_id','secondary_misconception_ids','diagnosis_rationale','response_origin','generator_model','generation_prompt_version','template_family','template_id','annotator_1_label','annotator_2_label','adjudicated_label','review_status','split','dataset_version'],
}
def load_csv(path): return pd.read_csv(path,keep_default_na=False,encoding='utf-8-sig')
def parse_json_list(x):
    try:
        v=json.loads(x) if isinstance(x,str) and x else []
        return v if isinstance(v,list) else []
    except Exception: return []
def norm(x):
    x=unicodedata.normalize('NFKC',str(x)).lower()
    x=re.sub(r'[^a-z0-9]+',' ',x)
    return re.sub(r'\s+',' ',x).strip()
def write_json(obj,path): Path(path).parent.mkdir(parents=True,exist_ok=True); Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
def write_csv(rows,path): pd.DataFrame(rows).to_csv(path,index=False,encoding='utf-8-sig')
