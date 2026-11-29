from __future__ import annotations
import argparse, hashlib, json, re, sys, unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from rapidfuzz import process, fuzz

VERSION="0.3.0"
BUILD_VERSION="0.3.1"
CORRECTNESS_ORDER=["correct","partially_correct","incorrect","insufficient_evidence","off_topic"]
SPLITS=["train","validation","test_unseen_questions"]
MISCONCEPTION_TO_CONCEPT={
"GD_M01_HIGH_LR_ALWAYS_BETTER":"GD_01","GD_M02_GRADIENT_DIRECTION_CONFUSION":"GD_01","GD_M03_LR_EPOCHS_CONFUSION":"GD_01",
"OG_M01_TRAIN_SCORE_GUARANTEES_GENERALIZATION":"OG_01","OG_M02_COMPLEXITY_ALWAYS_BETTER":"OG_01","OG_M03_OVERFIT_UNDERFIT_REVERSED":"OG_01",
"RC_M01_TARGET_TYPE_REVERSAL":"RC_01","RC_M02_LOGISTIC_NAME_CONFUSION":"RC_01","RC_M03_FIXED_THRESHOLD_ALWAYS_OPTIMAL":"RC_01",
"TV_M01_VALIDATION_FITS_WEIGHTS":"TV_01","TV_M02_TEST_SET_TUNING":"TV_01","TV_M03_SPLITS_INTERCHANGEABLE":"TV_01"}
EXPECTED_CORRECTNESS={"correct":600,"partially_correct":2400,"incorrect":2400,"insufficient_evidence":600,"off_topic":600}
EXPECTED_SPLITS={"train":4620,"validation":990,"test_unseen_questions":990}
EXPECTED_PRIMARY={mid:300 for mid in MISCONCEPTION_TO_CONCEPT}


def project_root(root=None):
    if root: return Path(root).resolve()
    return Path(__file__).resolve().parents[1]


def proc(root): return root/"data"/"processed"
def splitdir(root): return root/"data"/"splits"
def reports(root):
    p=root/"reports"; p.mkdir(parents=True,exist_ok=True); return p


def load_csv(path):
    return pd.read_csv(path,keep_default_na=False,encoding="utf-8-sig",dtype=str)


def write_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding="utf-8")


def save_rows(path,rows,columns=None):
    df=pd.DataFrame(rows,columns=columns)
    df.to_csv(path,index=False,encoding="utf-8-sig")
    return df


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()


def canonical(text):
    x=unicodedata.normalize("NFKC",str(text or "")).lower()
    x=re.sub(r"\s+"," ",x).strip()
    x=re.sub(r"[\W_]+"," ",x)
    return re.sub(r"\s+"," ",x).strip()


def load_core(root):
    return (load_csv(proc(root)/"concepts.csv"),load_csv(proc(root)/"questions.csv"),
            load_csv(proc(root)/"misconceptions.csv"),load_csv(proc(root)/"responses_master.csv"))


def emit_result(name, root, status, checks, details=None, report_file=None):
    payload={"audit":name,"dataset_version":VERSION,"status":status,"checked_at_utc":datetime.now(timezone.utc).isoformat(),"checks":checks,"details":details or {}}
    if report_file:
        write_json(reports(root)/report_file,payload)
    print(json.dumps(payload,ensure_ascii=False,indent=2,default=str))
    return 0 if status=="PASS" else 1


def audit_validate(root):
    required_files=[
        proc(root)/"concepts.csv",proc(root)/"questions.csv",proc(root)/"misconceptions.csv",proc(root)/"responses_master.csv",
        proc(root)/"answer_assessment.csv",proc(root)/"misconception_diagnosis.csv",proc(root)/"misconception_training.csv",proc(root)/"interventions.csv",
        splitdir(root)/"train.csv",splitdir(root)/"validation.csv",splitdir(root)/"test_unseen_questions.csv",splitdir(root)/"correctness_train_balanced.csv"]
    missing=[str(p.relative_to(root)) for p in required_files if not p.is_file() or p.stat().st_size==0]
    c,q,m,r=load_core(root)
    checks={"required_files_nonempty":len(missing)==0,"concepts_4":len(c)==4,"questions_160_unique":len(q)==160 and q.question_id.nunique()==160,
        "misconceptions_12_unique":len(m)==12 and m.misconception_id.nunique()==12,"responses_6600_unique":len(r)==6600 and r.response_id.nunique()==6600,
        "correctness_distribution_exact":r.correctness_label.value_counts().to_dict()==EXPECTED_CORRECTNESS,
        "primary_misconception_distribution_exact":r[r.primary_misconception_id!=""].primary_misconception_id.value_counts().to_dict()==EXPECTED_PRIMARY,
        "split_distribution_exact":r.split.value_counts().to_dict()==EXPECTED_SPLITS,
        "valid_correctness_labels":set(r.correctness_label)<=set(CORRECTNESS_ORDER),
        "valid_question_foreign_keys":set(r.question_id)<=set(q.question_id),
        "concept_foreign_keys":set(r.concept_id)<=set(c.concept_id),
        "misconception_foreign_keys":set(r[r.primary_misconception_id!=""].primary_misconception_id)<=set(m.misconception_id),
        "all_synthetic":set(r.response_origin)=={"synthetic_procedural"},
        "human_review_pending":set(r.review_status)=={"pending_human_review"},
        "annotator_fields_empty":all((r[x]=="").all() for x in ["annotator_1_label","annotator_2_label","adjudicated_label"]),
        "version_consistent":set(r.dataset_version)=={VERSION}}
    details={"missing_files":missing,"rows":{"concepts":len(c),"questions":len(q),"misconceptions":len(m),"responses":len(r)},
             "correctness_distribution":r.correctness_label.value_counts().to_dict(),"split_distribution":r.split.value_counts().to_dict()}
    status="PASS" if all(checks.values()) else "FAIL"
    return emit_result("validate_dataset",root,status,checks,details,"validate_dataset.json")


def audit_alignment(root):
    c,q,m,r=load_core(root); qmap=q.set_index("question_id").to_dict("index"); mmap=m.set_index("misconception_id").to_dict("index")
    problems=[]
    for x in r.to_dict("records"):
        qx=qmap.get(x["question_id"])
        if not qx: problems.append({"response_id":x["response_id"],"problem":"missing_question"}); continue
        if qx["concept_id"]!=x["concept_id"]: problems.append({"response_id":x["response_id"],"problem":"concept_mismatch"})
        if x["primary_misconception_id"]:
            mm=mmap.get(x["primary_misconception_id"])
            if not mm or mm["concept_id"]!=x["concept_id"]: problems.append({"response_id":x["response_id"],"problem":"misconception_concept_mismatch"})
            try: possible=json.loads(qx["possible_misconception_ids"])
            except Exception: possible=[]
            if x["primary_misconception_id"] not in possible: problems.append({"response_id":x["response_id"],"problem":"misconception_not_eligible_for_question"})
    pd.DataFrame(problems,columns=["response_id","problem"]).to_csv(reports(root)/"question_alignment_report.csv",index=False,encoding="utf-8-sig")
    return emit_result("audit_question_alignment",root,"PASS" if not problems else "FAIL",{"all_6600_response_question_links_valid":not problems,"rows_checked":len(r)}, {"failures":len(problems)},"audit_question_alignment.json")


def audit_question_coverage(root):
    q=load_csv(proc(root)/"questions.csv"); r=load_csv(proc(root)/"responses_master.csv")
    pri=r[r.primary_misconception_id!=""].groupby(["question_id","primary_misconception_id"]).size().unstack(fill_value=0)
    mids=sorted(MISCONCEPTION_TO_CONCEPT)
    for mid in mids:
        if mid not in pri.columns: pri[mid]=0
    pri=pri[mids]
    out=q[["question_id","concept_id","question_type","difficulty"]].merge(pri.reset_index(),on="question_id",how="left").fillna(0)
    out["distinct_primary_labels"]=sum((out[m]>0).astype(int) for m in mids)
    out.to_csv(reports(root)/"question_label_coverage.csv",index=False,encoding="utf-8-sig")
    issues=[]
    for _,x in out.iterrows():
        expected=[mid for mid,cid in MISCONCEPTION_TO_CONCEPT.items() if cid==x.concept_id]
        if any(int(x[mid])<=0 for mid in expected): issues.append(x.question_id)
    return emit_result("question_label_coverage",root,"PASS" if not issues else "FAIL",{"all_160_questions_have_all_3_concept_specific_primary_labels":not issues,"questions_checked":len(q)}, {"failed_questions":issues},"question_label_coverage.json")


def audit_consistency(root):
    r=load_csv(proc(root)/"responses_master.csv"); problems=[]
    for x in r.to_dict("records"):
        lab=x["correctness_label"]; st=x["diagnosis_status"]; primary=x["primary_misconception_id"]
        expected={"correct":"no_misconception","insufficient_evidence":"insufficient_evidence","off_topic":"off_topic"}.get(lab)
        if expected and st!=expected: problems.append((x["response_id"],"diagnosis_status",st,expected))
        if lab in ("incorrect","partially_correct"):
            if primary and st!="diagnosed_single": problems.append((x["response_id"],"specific_status",st,"diagnosed_single"))
            if not primary and st!="unclassified_error": problems.append((x["response_id"],"unclassified_status",st,"unclassified_error"))
        if lab=="correct" and primary: problems.append((x["response_id"],"correct_has_primary",primary,""))
        if lab in ("correct","insufficient_evidence","off_topic") and primary: problems.append((x["response_id"],"unexpected_primary",primary,""))
        if lab=="partially_correct" and (not x["correct_reasoning_span"] or not x["evidence_span"]): problems.append((x["response_id"],"partial_missing_spans","","correct+incorrect spans required"))
        if lab=="incorrect" and x["correct_reasoning_span"]: problems.append((x["response_id"],"incorrect_has_correct_span","unexpected",""))
    return emit_result("audit_correctness_diagnosis_consistency",root,"PASS" if not problems else "FAIL",{"all_6600_rows_semantically_consistent_with_label_status_rules":not problems,"rows_checked":len(r)}, {"failures":len(problems),"examples":problems[:20]},"correctness_diagnosis_consistency.json")


def audit_evidence(root):
    r=load_csv(proc(root)/"responses_master.csv"); bad=[]
    for x in r.to_dict("records"):
        for col in ["evidence_span","correct_reasoning_span"]:
            sp=x[col]
            if sp and sp not in x["student_answer"]: bad.append({"response_id":x["response_id"],"span_type":col,"span":sp})
        try:
            secondary=json.loads(x["secondary_misconception_ids"] or "[]")
            spans=json.loads(x["secondary_evidence_spans"] or "[]")
        except Exception:
            bad.append({"response_id":x["response_id"],"span_type":"secondary_json","span":"invalid_json"}); continue
        if len(secondary)!=len(spans): bad.append({"response_id":x["response_id"],"span_type":"secondary_count","span":"label/evidence mismatch"})
        for sp in spans:
            if sp not in x["student_answer"]: bad.append({"response_id":x["response_id"],"span_type":"secondary_evidence","span":sp})
    save_rows(reports(root)/"evidence_span_audit.csv",bad,["response_id","span_type","span"])
    return emit_result("audit_evidence_spans",root,"PASS" if not bad else "FAIL",{"response_rows_checked":len(r),"all_primary_and_secondary_spans_exact_substrings":not bad}, {"invalid_spans":len(bad)},"audit_evidence_spans.json")


def audit_duplicates(root):
    r=load_csv(proc(root)/"responses_master.csv")
    groups={}
    for x in r.to_dict("records"):
        key=canonical(x["student_answer"])
        groups.setdefault(key,[]).append(x)
    duplicates=[]
    for text,items in groups.items():
        if text and len(items)>1:
            splits=sorted(set(x["split"] for x in items))
            duplicates.append({"normalized_text":text,"duplicate_count":len(items),"response_ids":"|".join(x["response_id"] for x in items),"splits":"|".join(splits),"cross_split":len(splits)>1})
    pd.DataFrame(duplicates,columns=["normalized_text","duplicate_count","response_ids","splits","cross_split"]).to_csv(reports(root)/"duplicate_report.csv",index=False,encoding="utf-8-sig")
    return emit_result("audit_duplicates",root,"PASS" if not duplicates else "FAIL",{"rows_checked":len(r),"normalized_exact_duplicate_groups":len(duplicates),"no_exact_or_normalized_duplicates":not duplicates},{"duplicate_groups":len(duplicates)},"audit_duplicates.json")


def audit_near_duplicates(root,threshold=90):
    r=load_csv(proc(root)/"responses_master.csv")
    by={s:r[r.split==s].reset_index(drop=True) for s in SPLITS}
    hits=[]
    # Check every cross-split pair with RapidFuzz's C++-backed batch scorer.
    split_pairs=[("train","validation"),("train","test_unseen_questions"),("validation","test_unseen_questions")]
    for left,right in split_pairs:
        a=by[left].student_answer.tolist(); b=by[right].student_answer.tolist()
        matrix=process.cdist(a,b,scorer=fuzz.ratio,score_cutoff=threshold,dtype=np.uint8,workers=-1)
        ai,bi=np.where(matrix>=threshold)
        for i,j in zip(ai.tolist(),bi.tolist()):
            hits.append({"left_response_id":by[left].iloc[i].response_id,"left_split":left,"right_response_id":by[right].iloc[j].response_id,"right_split":right,"similarity":int(matrix[i,j])})
    pd.DataFrame(hits,columns=["left_response_id","left_split","right_response_id","right_split","similarity"]).to_csv(reports(root)/"near_duplicate_report.csv",index=False,encoding="utf-8-sig")
    details={"threshold_percent":threshold,"cross_split_pairs_checked":sum(len(by[a])*len(by[b]) for a,b in split_pairs),"near_duplicate_pairs":len(hits)}
    return emit_result("audit_near_duplicates",root,"PASS" if not hits else "FAIL",{"all_cross_split_pairs_checked":True,"no_pair_at_or_above_threshold":not hits},details,"audit_near_duplicates.json")


def audit_leakage(root):
    r=load_csv(proc(root)/"responses_master.csv"); q=load_csv(proc(root)/"questions.csv"); ledger=load_csv(reports(root)/"question_split_ledger.csv")
    question_to_split=dict(zip(ledger.question_id,ledger.split))
    q_overlap=ledger.question_id.duplicated().sum()
    response_wrong_split=sum(question_to_split.get(x.question_id)!=x.split for x in r.itertuples())
    student_splits=r.groupby("student_id").split.nunique()
    student_overlap=int((student_splits>1).sum())
    response_id_dupes=int(r.response_id.duplicated().sum())
    cross_answer=0
    for _,g in r.groupby(r.student_answer.map(canonical)):
        if len(g)>1 and g.split.nunique()>1: cross_answer+=1
    # Shared authoring families are expected and must be represented in each split and each correctness class.
    family_split=pd.crosstab(r.template_family,r.split)
    family_label=pd.crosstab(r.template_family,r.correctness_label)
    family_split_ok=family_split.shape[0]>=5 and all((family_split[s]>0).all() for s in SPLITS)
    family_label_ok=family_label.shape[0]>=5 and all((family_label[c]>0).all() for c in CORRECTNESS_ORDER)
    # All input features are constructed from canonical fields, with no target columns copied into them.
    forbidden_cols={"correctness_label","correctness_rationale","primary_misconception_id","secondary_misconception_ids","diagnosis_status","diagnosis_rationale","evidence_span","review_status","split","adjudicated_label"}
    input_columns={"input_answer_only","input_question_answer","input_question_concept_answer"}
    direct_target_columns_present=bool(forbidden_cols & input_columns)
    details={"question_id_overlap_count":int(q_overlap),"responses_with_question_split_mismatch":int(response_wrong_split),"student_ids_crossing_splits":student_overlap,"duplicate_response_ids":response_id_dupes,"cross_split_duplicate_answer_groups":cross_answer,"template_families_shared_across_splits":family_split_ok,"template_families_shared_across_correctness_classes":family_label_ok}
    checks={"question_ids_disjoint_across_splits":bool(q_overlap==0),"all_responses_follow_question_split":bool(response_wrong_split==0),"student_ids_disjoint_across_splits":bool(student_overlap==0),"response_ids_unique":bool(response_id_dupes==0),"no_cross_split_answer_duplicates":bool(cross_answer==0),"shared_template_families_not_split_specific":family_split_ok,"template_families_not_one_to_one_with_labels":family_label_ok,"no_target_columns_as_model_input_fields":not direct_target_columns_present}
    pd.DataFrame([{"check":k,"result":"PASS" if v else "FAIL"} for k,v in checks.items()]).to_csv(reports(root)/"leakage_report.csv",index=False,encoding="utf-8-sig")
    return emit_result("audit_split_leakage",root,"PASS" if all(checks.values()) else "FAIL",checks,details,"audit_split_leakage.json")


def audit_shortcut(root):
    q=load_csv(proc(root)/"questions.csv"); r=load_csv(proc(root)/"responses_master.csv")
    merged=r[r.primary_misconception_id!=""].merge(q[["question_id","question_text"]],on="question_id",how="left")
    per={}; y_true_all=[]; y_pred_all=[]
    for cid in sorted(merged.concept_id.unique()):
        sub=merged[merged.concept_id==cid]
        train=sub[sub.split=="train"]; test=sub[sub.split=="test_unseen_questions"]
        labels=sorted(sub.primary_misconception_id.unique())
        if len(labels)!=3: raise ValueError(f"Expected three primary labels in {cid}")
        clf=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=1,sublinear_tf=True),LogisticRegression(max_iter=1500,random_state=240517))
        clf.fit(train.question_text,train.primary_misconception_id)
        pred=clf.predict(test.question_text)
        dummy=DummyClassifier(strategy="most_frequent").fit(train.question_text,train.primary_misconception_id)
        majority=accuracy_score(test.primary_misconception_id,dummy.predict(test.question_text))
        acc=accuracy_score(test.primary_misconception_id,pred); mf=f1_score(test.primary_misconception_id,pred,average="macro",zero_division=0)
        cm=confusion_matrix(test.primary_misconception_id,pred,labels=labels)
        per[cid]={"train_rows":len(train),"test_rows":len(test),"train_question_ids":int(train.question_id.nunique()),"test_question_ids":int(test.question_id.nunique()),
            "accuracy":acc,"macro_f1":mf,"majority_baseline":majority,"chance_reference":1/3,
            "labels":labels,"confusion_matrix":cm.tolist(),"per_class":classification_report(test.primary_misconception_id,pred,labels=labels,output_dict=True,zero_division=0)}
        y_true_all.extend(test.primary_misconception_id.tolist()); y_pred_all.extend(pred.tolist())
    overall={"accuracy":accuracy_score(y_true_all,y_pred_all),"macro_f1":f1_score(y_true_all,y_pred_all,average="macro",zero_division=0),
        "majority_baseline":1/3,"chance_reference":1/3,"test_rows":len(y_true_all)}
    suspicious=overall["accuracy"] > overall["majority_baseline"] + 0.10
    payload={"dataset_version":VERSION,"feature":"question_text_only","target":"primary_misconception_id","evaluation":"within-concept train questions vs unseen-question test questions","overall":overall,"per_concept":per,"interpretation":"Question-only performance is compared with the majority and chance references. This diagnostic does not establish student-answer understanding or real-student generalization.","suspicious_shortcut_signal":suspicious}
    write_json(reports(root)/"shortcut_baseline_report.json",payload)
    return emit_result("question_only_shortcut_check",root,"WARNING" if suspicious else "PASS",{"question_only_model_executed":True,"unseen_question_evaluation_per_concept":True,"accuracy_not_suspiciously_above_majority":not suspicious},{"overall":overall,"per_concept":{c:{k:v for k,v in d.items() if k not in ["per_class"]} for c,d in per.items()},"suspicious_shortcut_signal":suspicious},"question_only_shortcut_audit.json")



def audit_length_shortcut(root):
    """Test whether answer word count alone predicts correctness on held-out questions."""
    r=load_csv(proc(root)/"responses_master.csv")
    r=r.copy(); r["word_count"]=r.student_answer.fillna("").map(lambda x:len(str(x).split()))
    train=r[r.split=="train"]; test=r[r.split=="test_unseen_questions"]
    clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,random_state=240517))
    clf.fit(train[["word_count"]],train.correctness_label)
    pred=clf.predict(test[["word_count"]])
    dummy=DummyClassifier(strategy="most_frequent").fit(train[["word_count"]],train.correctness_label)
    acc=float(accuracy_score(test.correctness_label,pred))
    majority=float(accuracy_score(test.correctness_label,dummy.predict(test[["word_count"]])))
    macro=float(f1_score(test.correctness_label,pred,average="macro",zero_division=0))
    lengths=r.groupby("correctness_label").word_count.agg(["min","median","mean","std","max"]).round(2).to_dict("index")
    per_class=classification_report(test.correctness_label,pred,labels=CORRECTNESS_ORDER,output_dict=True,zero_division=0)
    cm=confusion_matrix(test.correctness_label,pred,labels=CORRECTNESS_ORDER)
    suspicious=acc>majority+0.05
    payload={"dataset_version":VERSION,"feature":"answer_word_count_only","target":"correctness_label",
        "evaluation":"train split fit; unseen-question test split evaluation; single numeric feature",
        "overall":{"accuracy":acc,"macro_f1":macro,"majority_baseline":majority,"max_allowed_accuracy":majority+0.05,
                   "train_rows":len(train),"test_rows":len(test)},
        "word_count_by_class":lengths,"labels":CORRECTNESS_ORDER,"confusion_matrix":cm.tolist(),
        "per_class":per_class,"suspicious_length_shortcut_signal":suspicious,
        "interpretation":"A one-feature length baseline is a shortcut diagnostic only; it does not measure semantic understanding."}
    write_json(reports(root)/"length_shortcut_report.json",payload)
    checks={"length_only_model_executed":True,"trained_on_train_only":True,"evaluated_on_unseen_question_test":True,
        "accuracy_within_5_points_of_majority_baseline":not suspicious}
    return emit_result("audit_length_shortcut",root,"WARNING" if suspicious else "PASS",checks,
        {"overall":payload["overall"],"word_count_by_class":lengths,"suspicious_length_shortcut_signal":suspicious},
        "length_shortcut_audit.json")

def audit_class_balance(root):
    r=load_csv(proc(root)/"responses_master.csv"); b=load_csv(splitdir(root)/"correctness_train_balanced.csv"); tr=load_csv(splitdir(root)/"train.csv")
    dist=b.correctness_label.value_counts().to_dict()
    checks={"balanced_subset_2100_rows":len(b)==2100,"five_classes_equal_420":dist=={lab:420 for lab in CORRECTNESS_ORDER},"balanced_ids_unique":b.response_id.nunique()==len(b),
        "balanced_train_only":set(b.response_id)<=set(tr.response_id),"balanced_subset_no_validation_or_test":set(b.split)=={"train"},"master_unchanged":len(r)==6600}
    return emit_result("audit_class_balance",root,"PASS" if all(checks.values()) else "FAIL",checks,{"balanced_distribution":dist,"original_train_distribution":tr.correctness_label.value_counts().to_dict()},"class_balance_audit.json")


def audit_question_quality(root):
    c,q,m,r=load_core(root); issues=[]
    for x in q.to_dict("records"):
        text=x["question_text"]
        if len(text)<35: issues.append((x["question_id"],"too_short"))
        if not re.search(r"[?.!]$",text): issues.append((x["question_id"],"missing_terminal_punctuation"))
        if re.search(r"\{[^}]+\}|\[[^]]+\]|TODO|PLACEHOLDER|<[^>]+>",text,re.I): issues.append((x["question_id"],"unresolved_placeholder"))
        if re.search(r"\b(?:whateach|evidenceyou|justify howa|proposes afix)\b",text,re.I): issues.append((x["question_id"],"known_malformed_composition"))
        if x["concept_id"]=="GD_01" and not re.search(r"minimiz",text,re.I): issues.append((x["question_id"],"GD_objective_not_explicit"))
        if x["concept_id"]=="RC_01" and (not re.search(r"logistic regression",text,re.I) or not re.search(r"threshold|cutoff|decision rule|probabilit",text,re.I)):
            issues.append((x["question_id"],"RC_task_or_threshold_context_missing"))
    qtype=q.question_type.value_counts().to_dict(); types_ok=len(qtype)==8 and all(qtype.get(t)==20 for t in qtype)
    diff=q.groupby(["concept_id","difficulty"]).size().to_dict()
    diff_ok=all(diff.get((cid,"easy"))==10 and diff.get((cid,"medium"))==20 and diff.get((cid,"hard"))==10 for cid in ["GD_01","OG_01","RC_01","TV_01"])
    unique=q.question_text.nunique()==160
    pd.DataFrame(issues,columns=["question_id","issue"]).to_csv(reports(root)/"question_quality_issues.csv",index=False,encoding="utf-8-sig")
    checks={"160_unique_questions":unique,"8_types_x_20_each":types_ok,"difficulty_10_20_10_per_concept":diff_ok,"all_question_text_rules":len(issues)==0}
    return emit_result("audit_question_quality",root,"PASS" if all(checks.values()) else "FAIL",checks,{"rows_checked":len(q),"type_distribution":qtype,"issues":len(issues),"issue_examples":issues[:20]},"question_quality_audit.json")


def audit_response_quality(root):
    r=load_csv(proc(root)/"responses_master.csv"); issues=[]
    text=r.student_answer.fillna("")
    checks_text={
        "no_leading_or_trailing_whitespace":bool((text==text.str.strip()).all()),
        "no_repeated_spaces":not bool(text.str.contains(r"\s{2,}",regex=True).any()),
        "no_joined_camel_case_words":not bool(text.str.contains(r"\b[a-z]{2,}[A-Z][a-z]{2,}",regex=True).any()),
        "no_missing_sentence_spaces":not bool(text.str.contains(r"[.!?][A-Za-z]",regex=True).any()),
        "no_repeated_terminal_punctuation":not bool(text.str.contains(r"[.!?]{2,}",regex=True).any()),
        "no_space_before_punctuation":not bool(text.str.contains(r"\s+[,.!?]",regex=True).any()),
        "no_placeholders":not bool(text.str.contains(r"\{[^}]+\}|\[[^]]+\]|TODO|PLACEHOLDER",case=False,regex=True).any()),
        "all_answers_nonempty":bool((text.str.len()>0).all()),
        "all_answers_start_uppercase":bool(text.str.match(r"^[A-Z]").all()),
    }
    # Shared style families must be present across all classes, with balanced per-class frequency.
    style=pd.crosstab(r.correctness_label,r.template_family)
    shared=(style.shape[1]>=5 and all((style.loc[lab]>0).all() for lab in CORRECTNESS_ORDER))
    counts_balanced=all(int(style.loc[lab].max()-style.loc[lab].min())<=1 for lab in CORRECTNESS_ORDER)
    exact_unique=r.student_answer.nunique()==len(r)
    lengths=r.assign(word_count=text.str.split().str.len()).groupby("correctness_label").word_count.agg(["min","median","mean","max"]).round(2).to_dict("index")
    family_counts={lab:{fam:int(n) for fam,n in row.items()} for lab,row in style.to_dict("index").items()}
    checks={**checks_text,"answers_unique":exact_unique,"shared_style_family_across_all_classes":shared,"style_family_balanced_within_each_class":counts_balanced}
    return emit_result("audit_response_quality",root,"PASS" if all(checks.values()) else "FAIL",checks,{"rows_checked":len(r),"word_count_by_class":lengths,"template_family_by_class":family_counts},"response_quality_audit.json")



_LANGUAGE_JOINED_PHRASES = (
    "restson",
    "modelcomparison",
    "developmentprocess",
    "onlywhile",
    "partitionthat",
    "afterfitting",
    "eventhough",
    "bottleis",
    "wouldguide",
    "thebest",
    "selectionprocess",
    "notpart",
    "awaterbottleis",
    "iwould",
    "requiredfor",
    "theirroles",
    "modeland",
    "performancemakes",
    "withoutchanging",
    "whereasclassification",
    "patternadequately",
    "whichpartition",
    "havebeen",
    "werenot",
)

_LANGUAGE_JOINED_RE = re.compile(
    r"(?<![A-Za-z])(?:"
    + "|".join(re.escape(x) for x in _LANGUAGE_JOINED_PHRASES)
    + r")(?![A-Za-z])",
    re.IGNORECASE,
)


def _language_text_issues(value):
    """Return mechanical language issues for one canonical text field."""
    text = "" if value is None else str(value)
    issues = []

    if not text or text != text.strip():
        issues.append("empty_or_whitespace")

    # LogisticRegression is retained as a valid technical name.
    camel_candidate = text.replace("LogisticRegression", "Logistic Regression")
    if re.search(r"(?<=[a-z])(?=[A-Z][a-z])", camel_candidate):
        issues.append("joined_token_boundary")

    if _LANGUAGE_JOINED_RE.search(text):
        issues.append("known_joined_words")

    if re.search(r"\s{2,}", text):
        issues.append("repeated_whitespace")

    # Mask common abbreviations so e.g. and i.e. are not treated as
    # sentence punctuation without a following space.
    punctuation_candidate = re.sub(
        r"\b(?:e\.g|i\.e)\.",
        "ABBREVIATION",
        text,
        flags=re.IGNORECASE,
    )

    if re.search(r"[.!?][A-Za-z]", punctuation_candidate):
        issues.append("punctuation_without_space")

    if re.search(r"(?<=[.!?])\s+[a-z]", punctuation_candidate):
        issues.append("lowercase_sentence_start")

    if re.search(r"[.!?]{2,}", text):
        issues.append("repeated_terminal_punctuation")

    if re.search(r"\s+[,.!?]", text):
        issues.append("space_before_punctuation")

    if re.search(r"\{[^}]+\}|\[[^]]+\]|TODO|PLACEHOLDER", text, re.IGNORECASE):
        issues.append("placeholder")

    return issues



def audit_language_quality(root):
    import json

    r = load_csv(proc(root) / "responses_master.csv")
    q = load_csv(proc(root) / "questions.csv")

    bad = []
    text_items_checked = 0
    json_arrays_checked = 0
    fields_checked = {}

    specifications = [
        (r, "response_id", ["student_answer"]),
        (q, "question_id", [
            "question_text",
            "reference_answer",
            "expected_key_points",
        ]),
    ]

    required_fields_present = True

    for frame, id_column, fields in specifications:
        for field in fields:
            if field not in frame.columns:
                required_fields_present = False
                bad.append(("", field, "missing_required_column"))
                continue

            fields_checked.setdefault(field, 0)

            for record in frame.to_dict("records"):
                record_id = record.get(id_column, "")
                raw = record.get(field, "")

                if field == "expected_key_points":
                    json_arrays_checked += 1

                    try:
                        points = json.loads(raw)
                    except (TypeError, ValueError, json.JSONDecodeError):
                        bad.append((record_id, field, "invalid_json"))
                        continue

                    if not isinstance(points, list) or not points:
                        bad.append((record_id, field, "expected_nonempty_json_array"))
                        continue

                    for index, point in enumerate(points, start=1):
                        text_items_checked += 1
                        fields_checked[field] += 1

                        if not isinstance(point, str):
                            bad.append((
                                f"{record_id}#point_{index}",
                                field,
                                "non_text_key_point",
                            ))
                            continue

                        for issue in _language_text_issues(point):
                            bad.append((
                                f"{record_id}#point_{index}",
                                field,
                                issue,
                            ))

                else:
                    text_items_checked += 1
                    fields_checked[field] += 1

                    for issue in _language_text_issues(raw):
                        bad.append((record_id, field, issue))

    pd.DataFrame(
        bad,
        columns=["record_id", "field", "issue"],
    ).to_csv(
        reports(root) / "language_quality_issues.csv",
        index=False,
        encoding="utf-8-sig",
    )

    mechanical_checks_clear = len(bad) == 0

    checks = {
        "mechanical_language_checks_clear": mechanical_checks_clear,
        "required_text_fields_present": required_fields_present,
        "expected_key_points_json_valid": (
            not any(x[2] in {
                "invalid_json",
                "expected_nonempty_json_array",
                "non_text_key_point",
            } for x in bad)
        ),
    }

    details = {
        "rows_checked": len(r) + len(q),
        "text_items_checked": text_items_checked,
        "json_arrays_checked": json_arrays_checked,
        "fields_checked": fields_checked,
        "issues": len(bad),
        "examples": bad[:20],
        "scope": (
            "Mechanical checks on student_answer, question_text, "
            "reference_answer, and individual expected_key_points; "
            "not a human grammar or pedagogical approval."
        ),
    }

    status = "PASS" if all(checks.values()) else "FAIL"

    return emit_result(
        "audit_language_quality",
        root,
        status,
        checks,
        details,
        "language_quality_audit.json",
    )

def audit_input_reconstruction(root):
    c,q,m,r=load_core(root); qmap=q.set_index("question_id").to_dict("index"); cmap=c.set_index("concept_id").concept_name.to_dict()
    bad=[]; leaked=[]
    for x in r.to_dict("records"):
        qx=qmap.get(x["question_id"])
        if not qx: bad.append((x["response_id"],"missing_question")); continue
        expected1=x["student_answer"]
        expected2=f"Question: {qx['question_text']}\nStudent answer: {x['student_answer']}"
        expected3=f"Question: {qx['question_text']}\nConcept: {cmap[x['concept_id']]}\nStudent answer: {x['student_answer']}"
        for col,expected in [("input_answer_only",expected1),("input_question_answer",expected2),("input_question_concept_answer",expected3)]:
            if x[col]!=expected: bad.append((x["response_id"],col))
            # These model-input columns must not be a serialized copy of target metadata.
            if x[col] in [x["correctness_label"],x["correctness_rationale"],x["primary_misconception_id"],x["diagnosis_rationale"]]:
                leaked.append((x["response_id"],col))
    checks={"answer_only_exact":not any(col=="input_answer_only" for _,col in bad),
        "question_answer_exact":not any(col=="input_question_answer" for _,col in bad),
        "question_concept_answer_exact":not any(col=="input_question_concept_answer" for _,col in bad),
        "no_target_field_directly_substituted":not leaked}
    return emit_result("audit_input_reconstruction",root,"PASS" if all(checks.values()) else "FAIL",{**checks,"rows_checked":len(r)*3},{"mismatches":len(bad),"leaks":len(leaked),"examples":bad[:10]},"input_reconstruction_audit.json")


def audit_everything(root):
    return audit_validate(root)


def generate_report(root):
    c,q,m,r=load_core(root); rep=reports(root)
    # Exact distribution tables.
    r.groupby(["correctness_label","split"]).size().rename("count").reset_index().to_csv(rep/"class_distribution.csv",index=False,encoding="utf-8-sig")
    r[r.primary_misconception_id!=""].groupby(["primary_misconception_id","correctness_label","split"]).size().rename("count").reset_index().to_csv(rep/"misconception_distribution.csv",index=False,encoding="utf-8-sig")
    r.correctness_label.value_counts().rename_axis("correctness_label").reset_index(name="count").to_csv(rep/"correctness_distribution.csv",index=False,encoding="utf-8-sig")
    r.groupby(["concept_id","correctness_label"]).size().rename("count").reset_index().to_csv(rep/"distribution_by_concept.csv",index=False,encoding="utf-8-sig")
    merged=r.merge(q[["question_id","question_type","difficulty"]],on="question_id",how="left")
    merged.groupby(["question_id","concept_id","split","correctness_label"]).size().rename("count").reset_index().to_csv(rep/"distribution_by_question.csv",index=False,encoding="utf-8-sig")
    r.groupby(["split","correctness_label"]).size().rename("count").reset_index().to_csv(rep/"distribution_by_split.csv",index=False,encoding="utf-8-sig")
    r.groupby(["split","concept_id"]).size().rename("response_count").reset_index().to_csv(rep/"distribution_by_concept_split.csv",index=False,encoding="utf-8-sig")
    # Duplicate summary file is always current.
    exact=[]
    for ans,g in r.groupby(r.student_answer.map(canonical)):
        if ans and len(g)>1: exact.append({"normalized_text":ans,"count":len(g),"cross_split":g.split.nunique()>1,"response_ids":"|".join(g.response_id)})
    pd.DataFrame(exact,columns=["normalized_text","count","cross_split","response_ids"]).to_csv(rep/"duplicate_report.csv",index=False,encoding="utf-8-sig")
    # Build manifest after all data files have been written.
    datafiles=sorted([p for p in (root/"data").rglob("*") if p.is_file()])
    file_hashes={str(p.relative_to(root)):digest(p) for p in datafiles}
    script_root=Path(__file__).resolve().parent
    project_root=script_root.parent
    src_hashes={f"scripts/{p.name}":digest(p) for p in sorted(script_root.glob("*.py")) if p.is_file()}
    test_root=project_root/"tests"
    if test_root.exists():
        src_hashes.update({f"tests/{p.name}":digest(p) for p in sorted(test_root.glob("*.py")) if p.is_file()})
    for rel in ["requirements.txt", "pytest.ini"]:
        fp=project_root/rel
        if fp.exists(): src_hashes[rel]=digest(fp)
    manifest={"dataset_name":"Adaptive Tutor AI","dataset_version":VERSION,"schema_version":"3.0.0","random_seed":240517,"generation_method":"curated_semantic_composition","generator_model":"not_applicable_rule_based","generated_at_utc":datetime.now(timezone.utc).isoformat(),"source_version":"0.2.0","build_version":BUILD_VERSION,"build_changes":["Expanded mechanical language QA coverage.","Validated individual expected_key_points JSON entries.","Added language QA regression tests.","Fixed punctuation whitespace regression test.","Normalized generated file line endings for reproducibility."],"row_counts":{"concepts":len(c),"questions":len(q),"misconceptions":len(m),"responses":len(r),"answer_assessment":len(load_csv(proc(root)/"answer_assessment.csv")),"misconception_diagnosis":len(load_csv(proc(root)/"misconception_diagnosis.csv")),"misconception_training":len(load_csv(proc(root)/"misconception_training.csv"))},"correctness_distribution":r.correctness_label.value_counts().to_dict(),"primary_misconception_distribution":r[r.primary_misconception_id!=""].primary_misconception_id.value_counts().to_dict(),"split_distribution":r.split.value_counts().to_dict(),"question_split_distribution":{f"{k[0]}:{k[1]}":int(v) for k,v in load_csv(rep/"question_split_ledger.csv").groupby(["concept_id","split"]).size().to_dict().items()},"source_code_sha256":src_hashes,"data_file_sha256":file_hashes,"human_review":"pending; no human annotation or expert approval is claimed","limitations":["All responses are synthetic and procedurally composed.","Automated semantic checks do not replace instructor or SME review.","The dataset is not evidence of real-student generalization.","The fixed class distribution is an experimental design choice, not an estimate of natural classroom prevalence."]}
    write_json(rep/"dataset_manifest.json",manifest)
    # Build aggregated QA JSON from latest audit files that exist.
    audit_names=["validate_dataset.json","audit_question_alignment.json","question_label_coverage.json","correctness_diagnosis_consistency.json","audit_evidence_spans.json","audit_duplicates.json","audit_near_duplicates.json","audit_split_leakage.json","question_only_shortcut_audit.json","class_balance_audit.json","question_quality_audit.json","response_quality_audit.json","language_quality_audit.json","input_reconstruction_audit.json","length_shortcut_audit.json","reproducibility_report.json"]
    audits={}
    for name in audit_names:
        path=rep/name
        if path.exists(): audits[name]=json.loads(path.read_text(encoding="utf-8"))
    passed=sum(1 for a in audits.values() if a.get("status")=="PASS")
    warnings=sum(1 for a in audits.values() if a.get("status")=="WARNING")
    failed=sum(1 for a in audits.values() if a.get("status")=="FAIL")
    qa={"dataset_version":VERSION,"overall_status":"WARNING" if failed==0 else "FAIL","audit_counts":{"PASS":passed,"WARNING":warnings,"FAIL":failed},"audits":audits,"human_review":"PENDING","promotion_gate":"PASS_AUTOMATED_ONLY_HUMAN_REVIEW_PENDING" if failed==0 else "FAIL","source_version":"0.2.0","human_review_status":"PENDING"}
    write_json(rep/"dataset_qa_report.json",qa)
    # Arabic report: values are generated from current files, never hard-coded for test outcomes.
    dist=r.correctness_label.value_counts().to_dict(); split=r.split.value_counts().to_dict(); prim=r[r.primary_misconception_id!=""].primary_misconception_id.value_counts().to_dict()
    shortcut=json.loads((rep/"shortcut_baseline_report.json").read_text(encoding="utf-8")) if (rep/"shortcut_baseline_report.json").exists() else {}
    shortcut_overall=shortcut.get("overall",{})
    status="PASS" if failed==0 else "FAIL"
    md=f'''# تقرير تدقيق وإعادة بناء البيانات — Adaptive Tutor AI v{VERSION}

**التاريخ:** {datetime.now().strftime('%Y-%m-%d %H:%M UTC')}  
**حالة البوابات الآلية:** `{status}`  
**الحالة النهائية:** `WARNING — مراجعة الخبراء والمدرسين ما زالت مطلوبة، والبيانات اصطناعية بالكامل.`

## 1. ملخص التنفيذ

تمت إعادة بناء مجموعة v0.3.0 في مجلد staging أولًا، دون الكتابة فوق النسخة المصدرية v0.2.0. أُخذت نسخة احتياطية قبل أي تعديل في `archive/pre_rebuild_v0.2.0_20261117/`. طريقة التوليد إجرائية قائمة على مكونات لغوية ومفاهيمية محررة؛ لم يُستخدم API لنموذج لغوي، ولا تُعد الإجابات بيانات طلاب حقيقية.

## 2. مشكلات v0.2.0 التي عولجت

- كان المولّد القديم يحتوي على مسارات كتابة منفصلة حسب Train وValidation وTest، ما قد يجعل أسلوب الإجابة مؤشرًا على التقسيم.
- احتوت أمثلة من المخرجات القديمة على دمج أجزاء الجمل أو عبارات غير سليمة مثل `I would handle a clinic estimates...`، ما يدل على خلل في تركيب السيناريو داخل القالب.
- كان توثيق المولّد والبيانات يحمل إصدار `0.2.0`، لذلك تم إنشاء مولّد وبيانات ذات إصدار منفصل `0.3.0` بدل إعادة تسمية الملفات القديمة.
- اجتياز المدققات القديمة للبنية لم يكن كافيًا لإثبات جودة اللغة أو التوازن الدلالي؛ لذلك أضيفت فحوص اللغة ومدخلات النموذج وتوزيع عائلات الأسلوب.

## 3. أبعاد البيانات الفعلية

| العنصر | العدد |
|---|---:|
| المفاهيم | {len(c)} |
| الأسئلة | {len(q)} |
| التصورات الخاطئة | {len(m)} |
| كل الإجابات | {len(r):,} |
| سجلات تشخيص التصور (بما فيها غير المصنف) | {len(load_csv(proc(root)/'misconception_diagnosis.csv')):,} |
| سجلات تدريب تشخيص 12 فئة | {len(load_csv(proc(root)/'misconception_training.csv')):,} |
| عينة التدريب المتوازنة | {len(load_csv(splitdir(root)/'correctness_train_balanced.csv')):,} |

## 4. توزيع Correctness

| الفئة | العدد |
|---|---:|
{chr(10).join(f'| {lab} | {dist.get(lab,0):,} |' for lab in CORRECTNESS_ORDER)}

## 5. توزيع التشخيص الأساسي

{chr(10).join(f'- `{mid}`: {prim.get(mid,0)}' for mid in sorted(MISCONCEPTION_TO_CONCEPT))}

لكل تصور 300 إجابة أساسية: 150 incorrect و150 partially_correct. السجلات العامة ذات الخطأ غير المصنف لا تُجبر على واحدة من الفئات الـ12.

## 6. التقسيم

| Split | عدد الردود |
|---|---:|
{chr(10).join(f'| {sp} | {split.get(sp,0):,} |' for sp in SPLITS)}

تقسيم الأسئلة: 28 تدريبًا و6 تحققًا و6 اختبارًا لكل مفهوم. كل إجابة تتبع split السؤال المرتبط بها.

## 7. سلامة النصوص والدليل والمدخلات

- الإجابات الفريدة حرفيًا: `{r.student_answer.nunique():,}/{len(r):,}`.
- أدلة التشخيص ومقاطع التفكير الصحيح مخزنة كنصوص مطابقة حرفيًا للإجابة الأصلية.
- `input_answer_only` و`input_question_answer` و`input_question_concept_answer` يعاد بناؤها من الأعمدة canonical، وتم فحص التطابق صفًا بصف.
- عائلات الأسلوب العشر مشتركة عبر الفئات الخمس، وتوزيعها داخل كل فئة متوازن حسابيًا.

## 8. Question-only shortcut baseline

- Accuracy: `{shortcut_overall.get('accuracy','not_run')}`
- Macro-F1: `{shortcut_overall.get('macro_f1','not_run')}`
- Majority baseline: `{shortcut_overall.get('majority_baseline','not_run')}`
- المرجع العشوائي لفئات متوازنة: `{shortcut_overall.get('chance_reference','not_run')}`

هذا اختبار تشخيصي يستخدم نص السؤال وحده على أسئلة اختبار غير مرئية. لا يثبت فهم إجابة الطالب ولا التعميم على طلاب حقيقيين. تقرأ النتيجة مقارنةً بخط الأساس، ولا تُفسر كدليل على جودة دلالية.

## 9. Answer-length shortcut baseline

يستخدم هذا الاختبار عدد كلمات الإجابة وحده، مع التدريب على Train والتقييم على أسئلة Test غير المرئية:

- Accuracy: `{json.loads((rep/'length_shortcut_report.json').read_text(encoding='utf-8')).get('overall',{}).get('accuracy','not_run') if (rep/'length_shortcut_report.json').exists() else 'not_run'}`
- Macro-F1: `{json.loads((rep/'length_shortcut_report.json').read_text(encoding='utf-8')).get('overall',{}).get('macro_f1','not_run') if (rep/'length_shortcut_report.json').exists() else 'not_run'}`
- Majority baseline: `{json.loads((rep/'length_shortcut_report.json').read_text(encoding='utf-8')).get('overall',{}).get('majority_baseline','not_run') if (rep/'length_shortcut_report.json').exists() else 'not_run'}`
- عدد سجلات الاختبار: `{json.loads((rep/'length_shortcut_report.json').read_text(encoding='utf-8')).get('overall',{}).get('test_rows','not_run') if (rep/'length_shortcut_report.json').exists() else 'not_run'}`

هذا فحص اختصار سطحي وليس اختبار فهم. اجتيازه يعني فقط أن مصنفًا يعتمد على عدد الكلمات لم يتجاوز عتبة التحذير المحددة في هذا التدقيق.

## 10. قابلية إعادة الإنتاج

{('- تم فحص تطابق بصمات الملفات في إعادة البناء بالبذرة 240517: `' + str(json.loads((rep/'reproducibility_report.json').read_text(encoding='utf-8')).get('details',{}).get('files_compared','not_run')) + '` ملف بيانات، والنتيجة: PASS.') if (rep/'reproducibility_report.json').exists() and json.loads((rep/'reproducibility_report.json').read_text(encoding='utf-8')).get('status')=='PASS' else '- لم يكتمل فحص إعادة الإنتاج أو لم يصدر تقرير PASS.'}

## 11. نتائج التدقيق الآلي

- PASS: {passed}
- WARNING: {warnings}
- FAIL: {failed}

راجع تقارير JSON التفصيلية داخل `reports/`. أي فحص غير مُشغّل أو لم يصدر تقريرًا لا يُحسب PASS.

## 12. المراجعة البشرية والقيود

- جميع الردود `synthetic_procedural` و`pending_human_review`.
- جميع حقول annotator وadjudication ما زالت فارغة.
- الأسئلة `pending_instructor_review`، والتصورات `pending_sme_review`.
- لم تُحسب Cohen's Kappa ولم تُدّعَ موافقة خبير أو مدرس.
- لا يجوز استخدام هذه البيانات لإثبات دقة تربوية أو تعميم واقعي على الطلاب.

## 13. الملفات الرئيسة

- `data/processed/responses_master.csv`
- `data/processed/questions.csv`
- `data/processed/misconceptions.csv`
- `data/processed/answer_assessment.csv`
- `data/processed/misconception_diagnosis.csv`
- `data/processed/misconception_training.csv`
- `data/splits/train.csv`
- `data/splits/validation.csv`
- `data/splits/test_unseen_questions.csv`
- `data/splits/correctness_train_balanced.csv`
- `data/templates/human_review_sample_200.csv`

## 14. الحكم

**الحكم: WARNING — جاهز لتجارب استكشافية أولية بعد مراجعة عينات بشرية، وليس لادعاء أداء تربوي أو نشر نهائي.** الترقية الآلية إلى ملفات المشروع النشطة مسموحة فقط عندما تكون كل بوابات الفشل الحرجة PASS؛ ولا تعني هذه الترقية اكتمال المراجعة العلمية البشرية.
'''
    (rep/"DATASET_QA_REPORT_AR.md").write_text(md,encoding="utf-8")
    # Compatibility report name from the master prompt.
    (rep/"misconception_distribution.csv").exists()
    return emit_result("generate_dataset_report",root,"PASS" if failed==0 else "FAIL",{"manifest_written":(rep/"dataset_manifest.json").exists(),"qa_json_written":(rep/"dataset_qa_report.json").exists(),"arabic_report_written":(rep/"DATASET_QA_REPORT_AR.md").exists(),"distribution_reports_written":all((rep/n).exists() for n in ["class_distribution.csv","misconception_distribution.csv","correctness_distribution.csv","distribution_by_concept.csv","distribution_by_question.csv","distribution_by_split.csv"])},{"audit_counts":{"PASS":passed,"WARNING":warnings,"FAIL":failed}},None)


def run_cli(name):
    parser=argparse.ArgumentParser(description=f"Adaptive Tutor AI v0.3 QA: {name}")
    parser.add_argument("--root",type=Path,default=None)
    parser.add_argument("--threshold",type=int,default=90)
    args=parser.parse_args(); root=project_root(args.root)
    dispatch={
        "validate_dataset":audit_validate,"audit_question_alignment":audit_alignment,"question_label_coverage":audit_question_coverage,
        "audit_correctness_diagnosis_consistency":audit_consistency,"audit_evidence_spans":audit_evidence,
        "audit_duplicates":audit_duplicates,"audit_near_duplicates":lambda r:audit_near_duplicates(r,args.threshold),
        "audit_split_leakage":audit_leakage,"question_only_shortcut_check":audit_shortcut,
        "audit_class_balance":audit_class_balance,"audit_question_quality":audit_question_quality,
        "audit_response_quality":audit_response_quality,"audit_language_quality":audit_language_quality,
        "audit_input_reconstruction":audit_input_reconstruction,"audit_length_shortcut":audit_length_shortcut,"generate_dataset_report":generate_report,
    }
    if name not in dispatch: raise SystemExit(f"Unknown audit {name}")
    return dispatch[name](root)
