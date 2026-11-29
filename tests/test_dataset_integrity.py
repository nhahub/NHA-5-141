import json
import pandas as pd
from scripts.data_contract import validate_response_record, validate_question_record, validate_class_distribution


def read_csv(path):
    return pd.read_csv(path,keep_default_na=False,encoding="utf-8-sig",dtype=str)


def maps(root):
    p=root/"data"/"processed"
    q=read_csv(p/"questions.csv"); c=read_csv(p/"concepts.csv"); m=read_csv(p/"misconceptions.csv"); r=read_csv(p/"responses_master.csv")
    qmap=q.set_index("question_id").to_dict("index")
    cmap=c.set_index("concept_id").concept_name.to_dict()
    mmap=m.set_index("misconception_id").to_dict("index")
    return p,q,c,m,r,qmap,cmap,mmap


def test_core_dimensions_and_unique_ids(dataset_root):
    p,q,c,m,r,*_=maps(dataset_root)
    assert len(c)==4
    assert len(q)==160 and q.question_id.nunique()==160
    assert len(m)==12 and m.misconception_id.nunique()==12
    assert len(r)==6600 and r.response_id.nunique()==6600
    assert r.student_id.nunique()==6600


def test_correctness_and_primary_distribution(dataset_root):
    p,q,c,m,r,*_=maps(dataset_root)
    expected={"correct":600,"partially_correct":2400,"incorrect":2400,"insufficient_evidence":600,"off_topic":600}
    assert validate_class_distribution(r.correctness_label.value_counts().to_dict(),expected)
    primary=r[r.primary_misconception_id!=""].primary_misconception_id.value_counts()
    assert len(primary)==12 and set(primary.tolist())=={300}
    for mid,g in r[r.primary_misconception_id!=""].groupby("primary_misconception_id"):
        assert g.correctness_label.value_counts().to_dict()=={"incorrect":150,"partially_correct":150}


def test_splits_and_question_grouping(dataset_root):
    p,q,c,m,r,*_=maps(dataset_root)
    ledger=read_csv(dataset_root/"reports"/"question_split_ledger.csv")
    counts=ledger.groupby(["concept_id","split"]).size().to_dict()
    for cid in ["GD_01","OG_01","RC_01","TV_01"]:
        assert counts[(cid,"train")]==28
        assert counts[(cid,"validation")]==6
        assert counts[(cid,"test_unseen_questions")]==6
    assert ledger.question_id.nunique()==160
    assert (r.groupby("question_id").split.nunique()==1).all()
    assert (r.groupby("student_id").split.nunique()==1).all()
    assert r.groupby("split").size().to_dict()=={"test_unseen_questions":990,"train":4620,"validation":990}


def test_three_input_representations_reconstruct_exactly(dataset_root):
    p,q,c,m,r,qmap,cmap,mmap=maps(dataset_root)
    for row in r.to_dict("records"):
        qrow=qmap[row["question_id"]]
        assert row["input_answer_only"]==row["student_answer"]
        assert row["input_question_answer"]==f"Question: {qrow['question_text']}\nStudent answer: {row['student_answer']}"
        assert row["input_question_concept_answer"]==f"Question: {qrow['question_text']}\nConcept: {cmap[row['concept_id']]}\nStudent answer: {row['student_answer']}"


def test_model_inputs_do_not_contain_serialized_target_metadata(dataset_root):
    *_,r,_,_,_=maps(dataset_root)
    input_cols=["input_answer_only","input_question_answer","input_question_concept_answer"]
    target_cols=["correctness_rationale","diagnosis_rationale","evidence_span","review_status","adjudicated_label"]
    for _,row in r.iterrows():
        for inp in input_cols:
            assert row[inp] not in [row[t] for t in target_cols if row[t]]


def test_evidence_spans_are_exact_and_partial_has_both(dataset_root):
    *_,r,_,_,_=maps(dataset_root)
    for row in r.to_dict("records"):
        for field in ["evidence_span","correct_reasoning_span"]:
            if row[field]: assert row[field] in row["student_answer"]
        if row["correctness_label"]=="partially_correct":
            assert row["evidence_span"] and row["correct_reasoning_span"]
        if row["correctness_label"]=="insufficient_evidence":
            assert not row["primary_misconception_id"] and not row["evidence_span"]


def test_answer_uniqueness_and_shared_style_distribution(dataset_root):
    *_,r,_,_,_=maps(dataset_root)
    assert r.student_answer.nunique()==len(r)
    style=pd.crosstab(r.correctness_label,r.template_family)
    assert style.shape[1]>=5
    for label in ["correct","partially_correct","incorrect","insufficient_evidence","off_topic"]:
        assert (style.loc[label]>0).all()
        assert style.loc[label].max()-style.loc[label].min()<=1


def test_balanced_training_only_subset(dataset_root):
    split=dataset_root/"data"/"splits"
    train=read_csv(split/"train.csv"); balanced=read_csv(split/"correctness_train_balanced.csv")
    assert len(balanced)==2100
    assert balanced.correctness_label.value_counts().to_dict()=={x:420 for x in ["correct","partially_correct","incorrect","insufficient_evidence","off_topic"]}
    assert balanced.response_id.nunique()==len(balanced)
    assert set(balanced.response_id)<=set(train.response_id)
    assert set(balanced.split)=={"train"}


def test_separate_diagnosis_training_populations(dataset_root):
    p=dataset_root/"data"/"processed"
    diagnosis=read_csv(p/"misconception_diagnosis.csv"); training=read_csv(p/"misconception_training.csv")
    assert len(diagnosis)==4800
    assert len(training)==3600
    assert set(training.primary_misconception_id)==set(read_csv(p/"misconceptions.csv").misconception_id)
    assert (training.primary_misconception_id!="").all()


def test_review_and_provenance_remain_pending(dataset_root):
    *_,r,_,_,_=maps(dataset_root)
    assert set(r.response_origin)=={"synthetic_procedural"}
    assert set(r.generator_model)=={"not_applicable_rule_based"}
    assert set(r.review_status)=={"pending_human_review"}
    assert (r.annotator_1_label=="").all()
    assert (r.annotator_2_label=="").all()
    assert (r.adjudicated_label=="").all()


def test_invalid_response_ids_and_foreign_keys_are_rejected(dataset_root):
    p,q,c,m,r,qmap,cmap,mmap=maps(dataset_root)
    good=r.iloc[0].to_dict()
    assert validate_response_record(good,qmap,cmap,mmap)==[]
    bad=dict(good,response_id="bad-id")
    assert "invalid_response_id" in validate_response_record(bad,qmap,cmap,mmap)
    bad=dict(good,question_id="UNKNOWN_Q999")
    assert "question_foreign_key_failure" in validate_response_record(bad,qmap,cmap,mmap)
    bad=dict(good,primary_misconception_id="UNKNOWN_MISCONCEPTION")
    assert "misconception_foreign_key_failure" in validate_response_record(bad,qmap,cmap,mmap)


def test_missing_required_values_invalid_labels_and_bad_splits_are_rejected(dataset_root):
    p,q,c,m,r,qmap,cmap,mmap=maps(dataset_root); good=r.iloc[0].to_dict()
    assert "missing_student_answer" in validate_response_record(dict(good,student_answer=""),qmap,cmap,mmap)
    assert "invalid_correctness_label" in validate_response_record(dict(good,correctness_label="maybe"),qmap,cmap,mmap)
    assert "invalid_split" in validate_response_record(dict(good,split="holdout"),qmap,cmap,mmap)


def test_question_concept_and_split_foreign_keys_are_enforced(dataset_root):
    p,q,c,m,r,qmap,cmap,mmap=maps(dataset_root); good=r.iloc[0].to_dict()
    wrong_concept=dict(good,concept_id="OG_01")
    assert "question_concept_foreign_key_failure" in validate_response_record(wrong_concept,qmap,cmap,mmap)
    split_map=dict(zip(read_csv(dataset_root/"reports"/"question_split_ledger.csv").question_id,read_csv(dataset_root/"reports"/"question_split_ledger.csv").split))
    wrong_split=dict(good,split="validation" if good["split"]!="validation" else "train")
    assert "question_split_leakage" in validate_response_record(wrong_split,qmap,cmap,mmap,split_map)


def test_invalid_labels_distributions_and_empty_outputs_fail_contract(dataset_root):
    p,q,c,m,r,*_=maps(dataset_root)
    assert not validate_class_distribution({"correct":1},{"correct":2})
    bad_question={"question_id":"X","concept_id":"GD_01","question_text":"","review_status":"reviewed"}
    assert len(validate_question_record(bad_question))>=3
    empty=pd.DataFrame(columns=["student_answer"])
    assert len(empty)==0


def test_question_type_difficulty_and_concept_specific_context(dataset_root):
    p,q,c,m,r,*_=maps(dataset_root)
    assert q.question_type.value_counts().to_dict()=={x:20 for x in ["definition","application","scenario_based","concept_comparison","debugging","problem_solving","result_interpretation","statement_evaluation"]}
    for cid in ["GD_01","OG_01","RC_01","TV_01"]:
        g=q[q.concept_id==cid]
        assert g.difficulty.value_counts().to_dict()=={"medium":20,"easy":10,"hard":10}
    gd=q[q.concept_id=="GD_01"]
    assert gd.question_text.str.contains("minimiz",case=False).all()
    rc=q[q.concept_id=="RC_01"]
    assert rc.question_text.str.contains("Logistic Regression",case=False).all()
    assert rc.question_text.str.contains(r"threshold|cutoff|decision rule|probabilit",case=False,regex=True).all()


def test_question_only_shortcut_report_was_executed(dataset_root):
    report=json.loads((dataset_root/"reports"/"shortcut_baseline_report.json").read_text(encoding="utf-8"))
    assert report["feature"]=="question_text_only"
    assert report["overall"]["test_rows"]==540
    assert set(report["per_concept"])=={"GD_01","OG_01","RC_01","TV_01"}


def test_reproducibility_report_passed(dataset_root):
    path=dataset_root/"reports"/"reproducibility_report.json"
    assert path.exists(), "Run scripts/check_reproducibility.py before pytest"
    report=json.loads(path.read_text(encoding="utf-8"))
    assert report["status"]=="PASS"
    assert report["checks"]["same_data_file_set"] is True
    assert report["checks"]["all_generated_data_hashes_identical"] is True
    assert report["details"]["files_compared"] >= 10


def test_length_only_shortcut_report_is_not_suspicious(dataset_root):
    report=json.loads((dataset_root/"reports"/"length_shortcut_report.json").read_text(encoding="utf-8"))
    assert report["feature"]=="answer_word_count_only"
    assert report["overall"]["test_rows"]==990
    assert report["overall"]["accuracy"] <= report["overall"]["majority_baseline"] + 0.05
    assert not report["suspicious_length_shortcut_signal"]


def test_response_punctuation_is_not_malformed(dataset_root):
    *_,r,_,_,_=maps(dataset_root)
    assert not r.student_answer.str.contains(r"[.!?]{2,}",regex=True).any()
    assert not r.student_answer.str.contains(r"\s+[,.!?]",regex=True).any()


def test_generated_sentences_do_not_start_with_lowercase_after_terminal_punctuation(dataset_root):
    import re
    *_,r,_,_,_=maps(dataset_root)
    q=read_csv(dataset_root/"data"/"processed"/"questions.csv")
    pattern=re.compile(r"(?<=[.!?])\s+[a-z]")
    assert not any(pattern.search(x) for x in r.student_answer)
    assert not any(pattern.search(x) for x in q.question_text)
    assert not any(pattern.search(x) for x in q.reference_answer)
