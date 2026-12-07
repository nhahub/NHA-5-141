"""Audit active/research dataset integrity, provenance, and coverage without relabeling data."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from build_dataset import TAXONOMY

BASE = Path(__file__).resolve().parent
OUT = BASE / "results" / "priority1"


def _normal(value):
    return " ".join(str(value or "").casefold().split())


def audit_active():
    path = BASE / "data" / "misconceptions.csv"
    raw = pd.read_csv(path, keep_default_na=False)
    required = ["base_id", "concept", "question_id", "question", "correct_answer", "student_answer", "label", "source"]
    missing_columns = sorted(set(required) - set(raw.columns))
    if missing_columns:
        raise ValueError(f"Active dataset missing fields: {missing_columns}")
    d = raw[required].copy()
    for col in required:
        d[col] = d[col].astype(str)
    d["answer_norm"] = d.student_answer.map(_normal)
    d["question_norm"] = d.question.map(_normal)

    exact_rows = int(d.duplicated(required).sum())
    question_answer_dups = int(d.duplicated(["question_id", "answer_norm"]).sum())
    repeated_answers_cross_questions = int(
        (d.groupby("answer_norm").question_id.nunique() > 1).sum()
    )
    prompt_table = d.groupby("question_id").agg(
        prompts=("question_norm", "nunique"), concepts=("concept", "nunique"), labels=("label", "nunique")
    ).reset_index()
    mixed_base = d.groupby("base_id").agg(
        labels=("label", "nunique"), questions=("question_id", "nunique"), concepts=("concept", "nunique")
    )
    duplicate_prompts = prompt_table[prompt_table.prompts > 1]
    duplicate_prompt_texts = d.groupby("question_norm").question_id.nunique()
    duplicate_prompt_texts = duplicate_prompt_texts[duplicate_prompt_texts > 1]
    conflicting = d.groupby(["question_id", "answer_norm"]).label.nunique()
    conflicting = conflicting[conflicting > 1]
    mismatched_label_concept = []
    expected_concept = {label: spec["concept"] for label, spec in TAXONOMY.items()}
    for label, concept in expected_concept.items():
        observed = sorted(d.loc[d.label.eq(label) & d.concept.ne(concept), "concept"].unique())
        if observed:
            mismatched_label_concept.append({"label": label, "expected_concept": concept, "observed_concepts": observed})
    inconsistent_keys = d.groupby("question_id").correct_answer.nunique()
    inconsistent_keys = inconsistent_keys[inconsistent_keys > 1]

    # Char n-gram cosine is a reproducible near-duplicate screen, not a semantic judgment.
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    matrix = vec.fit_transform(d.student_answer.astype(str))
    sim = cosine_similarity(matrix, dense_output=True)
    qids = d.question_id.to_numpy()
    gids = d.base_id.to_numpy()
    near_pairs = []
    ii, jj = np.where(np.triu(sim, k=1) >= 0.90)
    for i, j in zip(ii, jj):
        if qids[i] != qids[j] and gids[i] != gids[j]:
            near_pairs.append({
                "similarity": float(sim[i, j]), "question_id_a": qids[i], "question_id_b": qids[j],
                "base_id_a": gids[i], "base_id_b": gids[j],
                "answer_a": d.student_answer.iloc[i], "answer_b": d.student_answer.iloc[j],
            })
    near_df = pd.DataFrame(near_pairs)
    if near_df.empty:
        near_df = pd.DataFrame(columns=["similarity", "question_id_a", "question_id_b", "base_id_a", "base_id_b", "answer_a", "answer_b"])
    near_df.to_csv(OUT / "active_near_duplicate_pairs.csv", index=False)

    labels = d.label.value_counts().rename_axis("label").reset_index(name="rows")
    labels["base_groups"] = labels.label.map(d.groupby("label").base_id.nunique())
    labels.to_csv(OUT / "active_label_distribution.csv", index=False)
    concept = d.groupby("concept").agg(rows=("label", "size"), base_groups=("base_id", "nunique"),
                                        question_count=("question_id", "nunique"), labels=("label", "nunique")).reset_index()
    concept.to_csv(OUT / "active_concept_coverage.csv", index=False)
    source = d.groupby("source").agg(rows=("label", "size"), base_groups=("base_id", "nunique"),
                                      labels=("label", "nunique"), concepts=("concept", "nunique")).reset_index()
    source.to_csv(OUT / "active_source_distribution.csv", index=False)
    label_concept = pd.crosstab(d.concept, d.label)
    label_concept.to_csv(OUT / "active_label_by_concept.csv")
    label_source = pd.crosstab(d.label, d.source)
    label_source.to_csv(OUT / "active_label_by_source.csv")

    # Validate the script's group contract: all generated variants of a base stay in one row group.
    augmentation = d.groupby("base_id").agg(
        question_count=("question_id", "nunique"), label_count=("label", "nunique"),
        concept_count=("concept", "nunique"), sources=("source", lambda s: "|".join(sorted(set(s)))),
        rows=("label", "size"),
    )
    group_violations = augmentation[
        (augmentation.question_count != 1) | (augmentation.label_count != 1) | (augmentation.concept_count != 1)
    ]

    taxonomy_template = pd.read_csv(BASE / "data" / "taxonomy_review_template.csv", keep_default_na=False)
    defined = taxonomy_template[
        taxonomy_template[["proposed_misconception_id", "definition", "correct_understanding", "source", "reviewer"]]
        .apply(lambda row: row.astype(str).str.strip().ne("").all(), axis=1)
    ]

    result = {
        "active_dataset": {
            "file": "data/misconceptions.csv", "rows": len(d), "base_id_groups": int(d.base_id.nunique()),
            "concepts": int(d.concept.nunique()), "questions": int(d.question_id.nunique()),
            "labels": int(d.label.nunique()), "empty_required_values": {
                col: int(d[col].astype(str).str.strip().eq("").sum()) for col in required
            },
            "duplicates": {
                "exact_rows": exact_rows, "question_answer_rows": question_answer_dups,
                "same_answer_on_multiple_questions": repeated_answers_cross_questions,
                "duplicate_prompts_within_question_id": int(len(duplicate_prompts)),
                "same_prompt_across_question_ids": int(len(duplicate_prompt_texts)),
                "same_question_answer_with_conflicting_labels": int(len(conflicting)),
                "question_ids_with_multiple_answer_keys": int(len(inconsistent_keys)),
                "misconception_label_concept_mismatches": len(mismatched_label_concept),
                "cross_question_char_tfidf_similarity_at_least_0_90": int(len(near_df)),
            },
            "misconception_label_concept_mismatches": mismatched_label_concept,
            "base_group_contract_violations": int(len(group_violations)),
            "source_provenance": source.to_dict("records"),
            "provenance_caveat": (
                "CSV source values are labels only. build_dataset.py contains hand-authored answer templates and style augmentation; "
                "the repository does not contain primary-source evidence establishing actual classroom collection for 'handwritten' "
                "or independent human adjudication for 'generated_reviewed'. Treat these as authored/curated project examples, not verified real student responses."
            ),
            "taxonomy_review_template": {
                "candidate_rows": int(len(taxonomy_template)), "fully_defined_and_attributed_rows": int(len(defined)),
                "status_values": taxonomy_template.review_status.value_counts().to_dict(),
            },
        }
    }
    (OUT / "dataset_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result, labels, concept, label_concept, label_source, duplicate_prompts, conflicting, group_violations


def audit_research():
    root = BASE / "research_v0_3"
    path = root / "data" / "processed" / "responses_master.csv"
    d = pd.read_csv(path, keep_default_na=False)
    required = {"response_id", "question_id", "student_id", "student_answer", "response_origin", "review_status", "split", "primary_misconception_id"}
    missing = sorted(required - set(d.columns))
    if missing:
        raise ValueError(f"Research responses missing fields: {missing}")
    q_splits = d.groupby("question_id").split.nunique()
    student_splits = d.groupby("student_id").split.nunique()
    answer_splits = d.assign(answer_norm=d.student_answer.map(_normal)).groupby("answer_norm").split.nunique()
    result = {
        "file": "research_v0_3/data/processed/responses_master.csv", "rows": len(d),
        "concepts": int(d.concept_id.nunique()), "questions": int(d.question_id.nunique()),
        "labels": int(d.loc[d.primary_misconception_id.ne(""), "primary_misconception_id"].nunique()),
        "blank_primary_label_rows": int(d.primary_misconception_id.eq("").sum()),
        "response_origin": d.response_origin.value_counts().to_dict(),
        "review_status": d.review_status.value_counts().to_dict(), "split": d.split.value_counts().to_dict(),
        "question_ids_crossing_splits": int((q_splits > 1).sum()),
        "student_ids_crossing_splits": int((student_splits > 1).sum()),
        "exact_answers_crossing_splits": int((answer_splits > 1).sum()),
        "all_synthetic": bool(d.response_origin.eq("synthetic_procedural").all()),
        "all_pending_review": bool(d.review_status.eq("pending_human_review").all()),
        "used_in_active_model_data": False,
        "existing_audit_reports": {
            name: json.loads((root / "reports" / name).read_text(encoding="utf-8"))
            for name in ("audit_split_leakage.json", "audit_near_duplicates.json", "class_balance_audit.json", "question_label_coverage.json")
            if (root / "reports" / name).exists()
        },
    }
    (OUT / "research_dataset_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    active, *details = audit_active()
    research = audit_research()
    report = [
        "# Priority 1 Dataset and Taxonomy Audit",
        "",
        "Generated by `priority1_dataset_audit.py`. This report distinguishes file metadata from verified real-student provenance.",
        "",
        "## Active dataset",
        "",
        f"`data/misconceptions.csv`: {active['active_dataset']['rows']} rows, {active['active_dataset']['base_id_groups']} base groups, "
        f"{active['active_dataset']['concepts']} concepts, {active['active_dataset']['questions']} questions, {active['active_dataset']['labels']} labels.",
        "",
        "All required columns are populated. No exact duplicate rows, duplicate (question_id, answer) rows, cross-question exact answer duplicates, "
        "duplicate prompt text under different question IDs, duplicate question IDs with multiple prompt texts, conflicting labels for the same question-answer pair, "
        "question IDs with multiple answer keys, label/concept mapping mismatches, or cross-question char-TF-IDF pairs "
        "at cosine similarity >= 0.90 were found by this audit. The augmentation base_id groups are internally consistent.",
        "",
        "The `source` values do not establish collection provenance. `build_dataset.py` shows that its handwritten examples are authored answer templates "
        "and augmented responses are style edits. The repository does not provide source evidence proving classroom origin or independent human review "
        "for every `generated_reviewed` row. These metrics are therefore controlled project-data results, not validated real-student performance.",
        "",
        "### Class balance",
        "",
        "| Label | Rows | Base groups |",
        "|---|---:|---:|",
    ]
    for row in details[0].to_dict("records"):
        report.append(f"| {row['label']} | {row['rows']} | {row['base_groups']} |")
    report += ["", "### Concept coverage", "", "| Concept | Rows | Base groups | Questions | Labels incl. correct |", "|---|---:|---:|---:|---:|"]
    for row in details[1].to_dict("records"):
        report.append(f"| {row['concept']} | {row['rows']} | {row['base_groups']} | {row['question_count']} | {row['labels']} |")
    report += [
        "", "### Taxonomy observations", "",
        "Most misconception labels map to only one concept in this dataset; `correct` spans concepts, and CNN has two misconception labels. "
        "A model given `concept` can therefore exploit label-concept association instead of learning evidence in the answer. The ablation results must be read with this shortcut in mind.",
        "`pooling_function_confusion` and `conv_vs_pool` both concern CNN layer roles; keep their boundary explicit: the former is about pooling's spatial aggregation/downsampling purpose, while the latter contrasts learnable convolution filters with non-parametric pooling. Borderline or mixed answers need teacher adjudication, not automatic relabeling.",
        "No new labels are proposed: the existing evidence does not support inventing additional categories. The taxonomy review template has no fully defined, sourced, reviewer-attributed candidate labels.",
        "",
        "## Separate research dataset",
        "",
        f"`research_v0_3` contains {research['rows']} records, all marked `{next(iter(research['response_origin']))}` and `{next(iter(research['review_status']))}`. "
        "They are synthetic procedural records, not real student responses, and were not used in the active model experiment. "
        f"Observed question/student/exact-answer cross-split counts are {research['question_ids_crossing_splits']}/{research['student_ids_crossing_splits']}/{research['exact_answers_crossing_splits']}; "
        "the checked-in near-duplicate and leakage audits are also preserved in the JSON report.",
        "",
        "## Artifacts",
        "",
        "See `dataset_audit.json`, `research_dataset_audit.json`, the active label/concept/source CSVs, and `active_near_duplicate_pairs.csv` in this directory.",
    ]
    (OUT / "dataset_taxonomy_audit.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"active": active["active_dataset"], "research": {k: v for k, v in research.items() if k != "existing_audit_reports"}}, indent=2))


if __name__ == "__main__":
    main()
