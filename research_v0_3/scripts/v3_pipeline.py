from __future__ import annotations
import argparse, csv, hashlib, itertools, json, random, re, shutil
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd
from domain_config import CONCEPTS, MISCONCEPTIONS
from question_bank_v3 import QUESTION_TEXTS, QUESTION_TYPES, DIFFICULTY_BY_TYPE_POSITION, COGNITIVE_LEVEL_BY_DIFFICULTY
from answer_authoring_v3 import (CORE_FACTS, UNCLASSIFIED_WRONG, UNCLASSIFIED_PARTIAL_VALID,
    UNCLASSIFIED_PARTIAL_INCOMPLETE, CORRECT_ANSWER, INSUFFICIENT_OPENERS, INSUFFICIENT_CLOSERS, OFF_TOPIC_THEMES, OFF_TOPIC_EXTRA, OFF_TOPIC_FINAL, OFF_TOPIC_LAST, INSUFFICIENT_FOLLOWUPS)
from response_variations_v3 import SPECIFIC_VARIATIONS, CORRECT_VARIATIONS, INSUFFICIENT_VARIATIONS
from question_contexts_v3 import ANSWER_CONTEXTS

VERSION = "0.3.0"
DEFAULT_SEED = 240517
CONCEPT_ORDER = ["GD_01", "OG_01", "RC_01", "TV_01"]
CORRECTNESS_ORDER = ["correct", "partially_correct", "incorrect", "insufficient_evidence", "off_topic"]
SPLITS = ["train", "validation", "test_unseen_questions"]
SOURCE_IDS = {
    "GD_01": ["SRC_008", "SRC_009"],
    "OG_01": ["SRC_004", "SRC_005"],
    "RC_01": ["SRC_001", "SRC_002", "SRC_003"],
    "TV_01": ["SRC_006", "SRC_007"],
}
STYLE_FAMILIES = [
    ("interpretation", "My interpretation is: ", " I would check the result against the stated objective."),
    ("main_point", "The main point is: ", " This is the reasoning I would use in the analysis."),
    ("explanation", "I would explain it this way: ", " I would record that interpretation in the report."),
    ("reasoning", "My answer is based on this reasoning: ", " The final decision should be supported by observed evidence."),
    ("case_statement", "For this case, I would state: ", " I would keep the interpretation consistent with the problem."),
    ("principle", "A relevant principle is: ", " That is the point I would carry into the final explanation."),
    ("rule", "The rule I would apply is: ", " I would use the same reasoning when reviewing the result."),
    ("summary", "I would summarize my reasoning as follows: ", " The conclusion should still be checked against the available evidence."),
    ("key_idea", "The key idea I would use is: ", " I would document the basis for that interpretation."),
    ("conclusion", "My conclusion rests on these points: ", " This is how I would justify the response."),
]
GENERAL_WRONG_FRAMES = [
    ("unclassified_assertion", "For this task, I would accept the following statement: ", " I would use it as the basis for my conclusion."),
    ("unclassified_interpretation", "My interpretation of the situation is: ", " I would apply that view to the final result."),
    ("unclassified_rule", "The rule I would follow here is: ", " I would not need another check before proceeding."),
    ("unclassified_reasoning", "I would explain my decision with this claim: ", " That is the reasoning I would record."),
    ("unclassified_position", "My position on the problem is: ", " I would keep that position for the whole task."),
    ("unclassified_conclusion", "I would draw this conclusion: ", " This is the decision I would report."),
    ("unclassified_assumption", "The assumption I would make is: ", " I would use this assumption consistently."),
    ("unclassified_direct", "I think the main point is: ", " I would not change the approach after that."),
    ("unclassified_review", "When reviewing the result, I would state: ", " I would treat this as enough evidence."),
    ("unclassified_decision", "My answer would rely on this idea: ", " I would proceed without adding another criterion."),
]
GENERAL_PARTIAL_FRAMES = [
    ("unclassified_partial_a", "A relevant point is: {good} My answer is incomplete because: {wrong}"),
    ("unclassified_partial_b", "I recognize that {good} However, I would leave out this important check: {wrong}"),
]


def json_text(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def first_lower(text: str) -> str:
    return text[:1].lower() + text[1:] if text else text


def dedupe_keep(items):
    out=[]; seen=set()
    for x in items:
        s=re.sub(r"\s+", " ", str(x)).strip()
        if s and s not in seen:
            out.append(s); seen.add(s)
    return out


def concept_misconceptions(cid):
    return [mid for mid, item in MISCONCEPTIONS.items() if item["concept_id"] == cid]



STOP_WORDS = {"a","an","the","and","or","to","of","in","on","for","with","from","by","as","at","is","are","be","this","that","it","its","how","what","when","why","which","would","should","could","your","you","then","than","does","do","can","may","must","will","about","into","after","before","while","where","whether","each","one","two","some","same","different","using","used","use","explain","describe","define","state","discuss","compare","interpret","recommend","identify","evaluate","analyze","justify","show","give","provide","include","consider","assume","suppose"}

def question_keypoints(cid, question_text, answer_context, question_number):
    """Choose question-relevant reference points from curated scientific facts."""
    facts = CORE_FACTS[cid]
    query_tokens = set(re.findall(r"[a-z0-9]+", (question_text + " " + answer_context).lower())) - STOP_WORDS
    ranked=[]
    for i, fact in enumerate(facts):
        fact_tokens=set(re.findall(r"[a-z0-9]+", fact.lower())) - STOP_WORDS
        score=len(query_tokens & fact_tokens)
        ranked.append((score, i))
    # Deterministic tie-break rotates with question number, avoiding one global answer key.
    ranked.sort(key=lambda item: (-item[0], (item[1] - question_number) % len(facts)))
    chosen=[facts[i] for score,i in ranked[:5]]
    if not chosen:
        raise ValueError(f"No reference points available for {cid}/{question_number}")
    return chosen

def make_questions(seed):
    rows=[]; split_ledger=[]; question_split={}
    rng = random.Random(seed)
    for cid in CONCEPT_ORDER:
        local_ids=[f"{cid}_Q{i:03d}" for i in range(1,41)]
        shuffled=local_ids[:]
        random.Random(seed + sum(ord(c) for c in cid)).shuffle(shuffled)
        group={"train":shuffled[:28],"validation":shuffled[28:34],"test_unseen_questions":shuffled[34:]}
        for split, ids in group.items():
            for qid in ids:
                question_split[qid]=split
                split_ledger.append({"question_id":qid,"concept_id":cid,"split":split})
        mid_list=concept_misconceptions(cid)
        if len(mid_list)!=3:
            raise ValueError(f"Expected exactly 3 taxonomy labels for {cid}, got {mid_list}")
        for type_idx, qtype in enumerate(QUESTION_TYPES):
            texts=QUESTION_TEXTS[cid][type_idx*5:(type_idx+1)*5]
            if len(texts)!=5:
                raise ValueError(f"Question bank mismatch for {cid}/{qtype}")
            for pos, qtext in enumerate(texts):
                n=type_idx*5+pos+1
                qid=f"{cid}_Q{n:03d}"
                diff=DIFFICULTY_BY_TYPE_POSITION[qtype][pos]
                cog=COGNITIVE_LEVEL_BY_DIFFICULTY[diff][(pos + type_idx) % len(COGNITIVE_LEVEL_BY_DIFFICULTY[diff])]
                subtopic=CONCEPTS[cid]["subtopics"][(type_idx + pos) % len(CONCEPTS[cid]["subtopics"])]
                question_text=qtext.strip()
                if cid=="GD_01":
                    if not re.search(r"gradient descent",question_text,re.I):
                        question_text="In this gradient descent minimization problem, " + first_lower(question_text)
                    elif not re.search(r"minimization",question_text,re.I):
                        question_text="This is a minimization problem for gradient descent. " + question_text
                if cid=="RC_01":
                    rc_contexts=[
                        "Relate your reasoning to what the target represents, what Logistic Regression's probability output means, and how a decision threshold is justified.",
                        "In your answer, connect the target type with the Logistic Regression score and the decision threshold that converts it into a class.",
                        "Explain how the Logistic Regression probability should be interpreted and how an application-specific cutoff affects the class decision.",
                        "Distinguish the target's meaning from Logistic Regression's probability score, then justify the decision threshold where one is used.",
                        "State what is being predicted, what the Logistic Regression output represents, and how a classification threshold should be evaluated.",
                    ]
                    if not re.search(r"logistic regression",question_text,re.I):
                        question_text += " Include the role of Logistic Regression in your explanation."
                    if not re.search(r"threshold",question_text,re.I):
                        question_text += " Explain how a classification threshold should be justified."
                    if not re.search(r"threshold|cutoff|decision rule|probabilit",question_text,re.I):
                        question_text += " " + rc_contexts[pos]
                answer_context=ANSWER_CONTEXTS[cid][n-1]
                keypoints=question_keypoints(cid,question_text,answer_context,n)
                reference_answer=(f"For {answer_context}, a complete explanation should address these points: " + " ".join(keypoints))
                rows.append({
                    "question_id":qid,"concept_id":cid,"subtopic":subtopic,"question_type":qtype,
                    "difficulty":diff,"cognitive_level":cog,"question_text":question_text.strip(),
                    "reference_answer":reference_answer,
                    "expected_key_points":json_text(keypoints),
                    "possible_misconception_ids":json_text(mid_list),
                    "answer_context":answer_context,
                    "answer_key_source":json_text(SOURCE_IDS[cid]),
                    "question_authoring_method":"newly_authored_v0.3.0_curated",
                    "review_status":"pending_instructor_review",
                    "split":question_split[qid],
                })
    if len(rows)!=160 or len({r["question_id"] for r in rows})!=160:
        raise ValueError("Question count/uniqueness invariant failed")
    return rows, split_ledger, question_split


def taxonomy_rows():
    rows=[]
    for mid, m in MISCONCEPTIONS.items():
        rows.append({
            "misconception_id":mid,"concept_id":m["concept_id"],"misconception_name":m["name"],
            "misconception_definition":m["definition"],"correct_understanding":m["correct"],
            "common_false_beliefs":json_text(m["beliefs"]),
            "positive_examples":json_text(m.get("positive_examples",[m.get("positive","")])),
            "negative_examples":json_text(m.get("negative_examples",[m.get("negative","")])),
            "borderline_cases":json_text(m.get("borderline_example_cases",[m.get("borderline","")])),
            "boundary_rules":json_text({"positive":m.get("positive",""),"negative":m.get("negative",""),"borderline":m.get("borderline",""),"evidence":m.get("evidence","")}),
            "confusable_categories":json_text(m.get("confusable",[])),
            "evidence_requirements":m.get("evidence",""),
            "remediation_reference":m.get("remediation",""),
            "review_status":"pending_sme_review",
        })
    return rows


def concept_rows():
    return [{"concept_id":cid,"concept_name":CONCEPTS[cid]["name"],"description":CONCEPTS[cid]["description"],
        "learning_objectives":json_text(CONCEPTS[cid]["objectives"]),"included_subtopics":json_text(CONCEPTS[cid]["subtopics"]),
        "scientific_sources":json_text(SOURCE_IDS[cid]),"review_status":"pending_instructor_review"} for cid in CONCEPT_ORDER]


def interventions_rows():
    out=[]
    for mid,m in MISCONCEPTIONS.items():
        for i, kind in enumerate(["micro_explanation","worked_example","contrastive_question"]):
            out.append({"intervention_id":f"INT_{mid}_{i+1}","misconception_id":mid,"intervention_type":kind,
                "explanation":m["correct"],"hint":m["remediation"],
                "remediation_question":m.get("borderline_example_cases",[m.get("borderline","")])[0] if kind=="contrastive_question" else m.get("positive_examples",[m.get("positive","")])[i % len(m.get("positive_examples",[m.get("positive","")]))],
                "reference_answer":m["correct"],"expected_learning_outcome":m["positive"],"difficulty":["easy","medium","hard"][i]})
    return out


def valid_claims(mid):
    m=MISCONCEPTIONS[mid]
    candidates=[]
    candidates.extend(m.get("positive_examples",[]))
    candidates.extend([m.get("positive",""),m.get("correct",""),m.get("borderline","")])
    return dedupe_keep(candidates)


def build_specific_answer(mid, correctness, k, answer_context):
    m=MISCONCEPTIONS[mid]
    beliefs=m["beliefs"]
    context_key=int(hashlib.sha256(answer_context.encode("utf-8")).hexdigest()[:8],16)
    variant_key=(context_key + (k + 1) * 2654435761) % (2**32)
    belief=beliefs[variant_key % len(beliefs)]
    belief_frame=[
        "For {context}, I would say that {belief}",
        "My conclusion about {context} is that {belief}",
        "I read the example about {context} as showing that {belief}",
        "Given {context}, my assumption is that {belief}",
        "When I consider {context}, I believe that {belief}",
        "The details of {context} make me think that {belief}",
        "I would interpret {context} this way: {belief}",
        "For the situation involving {context}, my view is that {belief}",
        "I take {context} as evidence that {belief}",
        "My reasoning for {context} starts with this idea: {belief}",
    ][(variant_key // 7) % 10]
    contextual_belief=belief_frame.format(context=answer_context,belief=first_lower(belief).rstrip(".!? "))
    fam,prefix,suffix=STYLE_FAMILIES[k % len(STYLE_FAMILIES)]
    if correctness=="incorrect":
        detail=SPECIFIC_VARIATIONS[mid][(k + context_key) % len(SPECIFIC_VARIATIONS[mid])]
        consequence = [
            "I would keep this assumption when deciding how to interpret the result in this example.",
            "That belief would guide my next step even if another check produced a different signal.",
            "I would use the same rule when explaining the choice to someone reviewing this case.",
            "The decision would follow from that interpretation rather than from a separate evaluation criterion.",
            "I would not revise the approach because I regard this statement as the governing principle.",
            "This is the assumption I would rely on when choosing what to do next in the case.",
            "I would carry that interpretation into the final decision without adding another qualification before I consider the alternative explanations.",
            "The conclusion seems settled to me once this principle has been applied to the example, even if other details are available.",
            "I would treat the stated belief as sufficient guidance for the remaining decision rather than revisiting the evidence.",
            "The same assumption would shape how I describe the outcome and justify the choice to another reviewer.",
        ][((k // 10) + (context_key % 10)) % 10]
        final_thought=[
            "I would keep that view for the case at hand.",
            "This would remain my preferred interpretation here.",
            "I would apply it when choosing the next step.",
            "The example would not change that conclusion for me.",
            "That is how I would record the result.",
            "I would retain this position in the final report.",
            "This is the rule I would follow in practice.",
            "I would use it as the basis for my decision.",
            "That point would guide my response to the case.",
            "I would keep the same interpretation through the analysis.",
        ][((k // 3) + (context_key // 10) % 10) % 10]
        answer=f"{prefix}{contextual_belief}. {detail} {consequence} {final_thought}{suffix}"
        return answer, contextual_belief, "", fam
    goods=valid_claims(mid)
    if not goods:
        raise ValueError(f"No correct positive example for {mid}")
    good_idx=(variant_key // 23) % len(goods)
    good=goods[good_idx]
    good_frame=[
        "One point I understand correctly is that {good}",
        "I do recognize that {good}",
        "It is accurate to say that {good}",
        "The part I would keep is this: {good}",
        "My explanation does include this correct point: {good}",
        "I can identify one sound principle, namely that {good}",
        "A useful part of my reasoning is that {good}",
        "I would retain the following statement as correct: {good}",
        "There is one distinction I have understood: {good}",
        "The accurate element in my answer is that {good}",
    ][(k * 3 + context_key) % 10]
    good_sentence=good_frame.format(good=first_lower(good).rstrip(".!? "))
    detail=SPECIFIC_VARIATIONS[mid][((k // 5) + context_key) % len(SPECIFIC_VARIATIONS[mid])]
    answer=f"{prefix}{good_sentence}. {contextual_belief}. {detail}{suffix}"
    return answer, contextual_belief, good_sentence, fam


def build_general_answer(cid, group, k, answer_context):
    style_idx=k % len(STYLE_FAMILIES)
    fam,prefix,suffix=STYLE_FAMILIES[style_idx]
    if group=="general_incorrect":
        claims=UNCLASSIFIED_WRONG[cid]
        claim=claims[(k//len(STYLE_FAMILIES)) % len(claims)]
        contextual_claim=f"In the setting of {answer_context}, {first_lower(claim)}"
        consequence = [
            "I would rely on that point when deciding what to record for this particular case.",
            "That is the rule I would use to interpret the available information and choose the next step.",
            "I would keep the same position when explaining the result to another reviewer.",
            "The conclusion would follow from this assumption rather than from a separate check.",
            "I would apply that interpretation consistently throughout the remaining analysis.",
            "This belief would be the main basis for the decision I make here.",
            "I would not add another criterion before accepting the result in this situation.",
            "The same reasoning would determine how I describe the outcome in the final report.",
            "I would use this idea to settle the choice for the example under discussion.",
            "That assumption would guide the next action without requiring additional evidence from another source or a separate comparison.",
        ][k % 10]
        # Each component is already a complete sentence; never append a lowercase
        # prepositional fragment after a terminal full stop.
        return f"{prefix}{contextual_claim} {consequence}{suffix}", contextual_claim, "", fam
    if group=="general_partial":
        goods=UNCLASSIFIED_PARTIAL_VALID[cid]
        wrongs=UNCLASSIFIED_PARTIAL_INCOMPLETE[cid]
        pair_idx=(k//len(STYLE_FAMILIES)) % (len(goods)*len(wrongs))
        good=goods[pair_idx % len(goods)]
        wrong=wrongs[(pair_idx//len(goods)) % len(wrongs)]
        contextual_wrong=f"In the setting of {answer_context}, {first_lower(wrong)}"
        answer=f"{prefix}{good} A further assumption in my answer is: {contextual_wrong}{suffix}"
        return answer, contextual_wrong, good, fam
    raise ValueError(group)

def insufficient_answers(cid, count, rng):
    first = [
        "I have not formed a reliable explanation yet.","I can recognize some of the terminology, but I cannot connect the ideas.",
        "My first thought is only a guess, not a supported explanation.","I would need to revisit the worked example before answering.",
        "The distinction is still unclear to me at this point.","I remember part of the lesson but not enough to justify a conclusion.",
        "I cannot explain the procedure confidently yet.","I am unsure which details matter for this question.",
        "I have not worked through this kind of example before.","I can only give an incomplete impression right now.",
        "I would prefer to check the relevant notes before deciding.","The topic is familiar, although I cannot explain its mechanism.",
        "I am not ready to defend a technical answer.","I may be mixing up several terms from the lecture.",
        "I cannot identify the main reasoning step yet.","I need another example before I can answer properly.",
        "I do not have enough confidence to choose an explanation.","My understanding is too limited for a reliable response.",
        "I can see what the question asks, but I cannot work it out.","I have not reached a clear interpretation so far.",
    ]
    second = INSUFFICIENT_CLOSERS
    combos=list(itertools.product(first,second)); rng.shuffle(combos)
    if count>len(combos): raise ValueError("Insufficient answer combinations")
    return [f"{a} {b}" for a,b in combos[:count]]


def off_topic_answers(count, rng):
    combos=[]
    for theme,(first,second) in OFF_TOPIC_THEMES.items():
        third,fourth=OFF_TOPIC_EXTRA[theme]
        fifth=OFF_TOPIC_FINAL[theme]
        sixth=OFF_TOPIC_LAST[theme]
        for a in first:
            for b in second:
                for c in third:
                    for d in fourth:
                        for e in fifth:
                            for f in sixth:
                                combos.append((theme,f"{a} {b} {c} {d} {e} {f}"))
    rng.shuffle(combos)
    if count>len(combos): raise ValueError(f"Off-topic bank has only {len(combos)} unique combinations")
    return combos[:count]


def make_response_plan(question_rows, question_split, seed):
    rng=random.Random(seed+3000)
    rows_by_concept={cid:[q["question_id"] for q in question_rows if q["concept_id"]==cid] for cid in CONCEPT_ORDER}
    plan=[]
    for cidx,cid in enumerate(CONCEPT_ORDER):
        mids=concept_misconceptions(cid)
        for split in SPLITS:
            if split=="train": specific_per_mid=210; correct_per_mid=105; partial_per_mid=105
            else: specific_per_mid=45
            split_items=[]
            for mid_idx,mid in enumerate(mids):
                if split=="train": inc=105; par=105
                elif split=="validation": inc=22 if mid_idx%2==0 else 23; par=45-inc
                else:
                    val_inc=22 if mid_idx%2==0 else 23
                    inc=45-val_inc; par=45-inc
                for k in range(inc): split_items.append({"concept_id":cid,"split":split,"correctness":"incorrect","group":"specific","mid":mid,"k":(0 if split=="train" else (22 if split=="validation" else 23))+k})
                for k in range(par): split_items.append({"concept_id":cid,"split":split,"correctness":"partially_correct","group":"specific","mid":mid,"k":(0 if split=="train" else (23 if split=="validation" else 22))+k})
            general_groups=["correct","general_incorrect","general_partial","insufficient_evidence","off_topic"]
            for gidx,group in enumerate(general_groups):
                if split=="train": count=105
                elif split=="validation": count=23 if (cidx+gidx)%2==0 else 22
                else:
                    vcount=23 if (cidx+gidx)%2==0 else 22
                    count=45-vcount
                for k in range(count):
                    if group=="correct": correctness="correct"
                    elif group=="general_incorrect": correctness="incorrect"
                    elif group=="general_partial": correctness="partially_correct"
                    elif group=="insufficient_evidence": correctness="insufficient_evidence"
                    else: correctness="off_topic"
                    split_items.append({"concept_id":cid,"split":split,"correctness":correctness,"group":group,"mid":"","k":(0 if split=="train" else (23 if split=="validation" and (cidx+gidx)%2==0 else 22))+k})
            rng.shuffle(split_items)
            qids=rows_by_concept[cid]
            q_by_split=[q for q in qids if question_split[q]==split]
            if len(q_by_split)!=(28 if split=="train" else 6): raise ValueError("Question split size mismatch")
            # Shuffle question rotation too, keeping label assignment independent from question wording.
            rotation=q_by_split[:]; rng.shuffle(rotation)
            for i,item in enumerate(split_items):
                item["question_id"]=rotation[i%len(rotation)]
                item["answer_context"]=next(q["answer_context"] for q in question_rows if q["question_id"]==item["question_id"])
                plan.append(item)
    # Assign a single monotonically increasing semantic-variant index across all splits
    # for each outcome group. This prevents identical phrase-bank combinations crossing splits.
    counters=Counter()
    for item in plan:
        key=(item["concept_id"],item["group"],item.get("mid",""),item["correctness"])
        item["k"]=counters[key]
        counters[key]+=1
    return plan


def make_student_answer(item, rng, insufficient_pool, offtopic_pool):
    cid=item["concept_id"]; group=item["group"]; k=item["k"]; correctness=item["correctness"]; context=item.get("answer_context", "the stated example")
    if group=="specific":
        answer,evidence,correct_span,family=build_specific_answer(item["mid"],correctness,k,context)
        status="diagnosed_single"
        primary=item["mid"]
        diagnosis=f"The response contains an explicit belief matching {primary}; the recorded evidence span is copied verbatim from the student-answer field."
        corr_reason="The answer includes a relevant but incorrect conceptual claim." if correctness=="incorrect" else "The answer contains a valid conceptual element together with a distinct incorrect claim."
        class_group="specific_misconception"
    elif group=="general_incorrect":
        answer,evidence,correct_span,family=build_general_answer(cid,group,k,context)
        status="unclassified_error"; primary=""
        diagnosis="The answer is relevant but its error is outside the 12-category taxonomy; no primary misconception is forced."
        corr_reason="The response makes a relevant but unsupported or incorrect claim outside the defined taxonomy."
        class_group="general_unclassified"
    elif group=="general_partial":
        answer,evidence,correct_span,family=build_general_answer(cid,group,k,context)
        status="unclassified_error"; primary=""
        diagnosis="The response combines a correct element with an incomplete or unrelated reasoning weakness that does not support one of the 12 specific labels."
        corr_reason="The answer contains a valid concept but omits or misuses an additional important consideration."
        class_group="general_unclassified"
    elif group=="correct":
        facts=CORE_FACTS[cid]
        combo_list=list(itertools.combinations(range(len(facts)),2))
        combo=combo_list[(k//len(STYLE_FAMILIES))%len(combo_list)]
        fact_text=" ".join(facts[i] for i in combo)
        family,prefix,suffix=STYLE_FAMILIES[k % len(STYLE_FAMILIES)]
        detail=CORRECT_VARIATIONS[cid][k % len(CORRECT_VARIATIONS[cid])]
        contextual_detail=f"In the setting of {context}, {first_lower(detail)}"
        answer=prefix + fact_text + " " + contextual_detail + suffix
        evidence=""; correct_span=""
        status="no_misconception"; primary=""
        diagnosis="The response expresses correct understanding and provides no supported misconception diagnosis."
        corr_reason="The answer covers the main scientific distinctions required for the concept."
        class_group="correct_understanding"
    elif group=="insufficient_evidence":
        family,prefix,suffix=STYLE_FAMILIES[k % len(STYLE_FAMILIES)]
        detail=INSUFFICIENT_VARIATIONS[k % len(INSUFFICIENT_VARIATIONS)]
        contextual_detail=f"I cannot yet justify how this reasoning applies to {context}."
        followup=INSUFFICIENT_FOLLOWUPS[k % len(INSUFFICIENT_FOLLOWUPS)]
        answer=prefix + insufficient_pool[k] + " " + detail + " " + contextual_detail + " " + followup + suffix
        evidence=""; correct_span=""
        status="insufficient_evidence"; primary=""
        diagnosis="The response does not contain enough relevant reasoning to support a reliable correctness or misconception decision."
        corr_reason="The answer is too incomplete or uncertain to assess the target knowledge."
        class_group="insufficient_evidence"
    elif group=="off_topic":
        family,prefix,suffix=STYLE_FAMILIES[k % len(STYLE_FAMILIES)]
        _,base_answer=offtopic_pool[k]
        answer=prefix + base_answer + suffix
        evidence=""; correct_span=""
        status="off_topic"; primary=""
        diagnosis="The response is unrelated to the educational question and is not used to infer a misconception."
        corr_reason="The answer does not address the educational question."
        class_group="off_topic"
    else:
        raise ValueError(f"Unknown group {group}")
    # Deterministic punctuation/whitespace gate; do not repair strings silently.
    if answer != answer.strip() or "  " in answer or re.search(r"(?<=[a-z])(?=[A-Z][a-z])", answer.replace("ML", "")):
        raise ValueError(f"Malformed generated answer: {answer!r}")
    if evidence and evidence not in answer: raise ValueError("Evidence is not an exact substring")
    if correct_span and correct_span not in answer: raise ValueError("Correct span is not an exact substring")
    return answer,evidence,correct_span,family,status,primary,diagnosis,corr_reason,class_group


def generate_dataset(seed, out_root):
    out_root=Path(out_root)
    if out_root.exists(): shutil.rmtree(out_root)
    proc=out_root/"data"/"processed"; split_dir=out_root/"data"/"splits"; raw=out_root/"data"/"raw"/"synthetic_v3"; templates=out_root/"data"/"templates"; reports=out_root/"reports"
    real_student=out_root/"data"/"raw"/"real_student"
    external_public=out_root/"data"/"raw"/"external_public"
    for p in [proc,split_dir,raw,templates,reports,real_student,external_public]: p.mkdir(parents=True,exist_ok=True)
    (real_student/".gitkeep").write_bytes(b"No real student records are included. Add data only with documented consent and anonymization.\n")
    (external_public/".gitkeep").write_bytes(b"No third-party dataset records are included in this release.\n")
    rng=random.Random(seed)
    questions,ledger,question_split=make_questions(seed)
    q_map={q["question_id"]:q for q in questions}
    plan=make_response_plan(questions,question_split,seed)
    # Pools are generated once and indexed by local sequence; their order is fixed by seed.
    insufficient_all=insufficient_answers("ALL",600,random.Random(seed+101))
    insufficient_by_concept={cid:insufficient_all[i*150:(i+1)*150] for i,cid in enumerate(CONCEPT_ORDER)}
    off_topic_all=off_topic_answers(600,random.Random(seed+9090))
    # Distribute global unique pools evenly across concepts; no cross-concept reuse.
    off_topic_by_concept={cid:off_topic_all[i*150:(i+1)*150] for i,cid in enumerate(CONCEPT_ORDER)}
    # Build canonical outputs.
    response_rows=[]
    for i,item in enumerate(plan,1):
        cid=item["concept_id"]; q=q_map[item["question_id"]]
        insufficient_pool=insufficient_by_concept[cid]
        off_topic_pool=off_topic_by_concept[cid]
        answer,evidence,correct_span,family,status,primary,diag_reason,corr_reason,class_group=make_student_answer(item,rng,insufficient_pool,off_topic_pool)
        # The returned authoring family is shared across all correctness classes and splits.
        tf=family
        concept_name=CONCEPTS[cid]["name"]
        input_answer=answer
        input_qa=f"Question: {q['question_text']}\nStudent answer: {answer}"
        input_qca=f"Question: {q['question_text']}\nConcept: {concept_name}\nStudent answer: {answer}"
        response_rows.append({
            "response_id":f"RSP_{i:05d}","question_id":q["question_id"],"concept_id":cid,
            "student_id":f"SYN_{item['split'].upper()}_{i:05d}","student_answer":answer,
            "correctness_label":item["correctness"],"correctness_rationale":corr_reason,
            "evidence_span":evidence,"correct_reasoning_span":correct_span,
            "diagnosis_status":status,"primary_misconception_id":primary,"secondary_misconception_ids":"[]",
            "secondary_evidence_spans":"[]","diagnosis_rationale":diag_reason,
            "response_origin":"synthetic_procedural","generator_model":"not_applicable_rule_based",
            "generation_prompt_version":"curated_semantic_composition_v3.0.0","generation_method":"curated_semantic_composition",
            "template_family":tf,"template_id":f"{tf.upper()}_V1",
            "annotator_1_label":"","annotator_2_label":"","adjudicated_label":"",
            "review_status":"pending_human_review","split":item["split"],"dataset_version":VERSION,
            "response_class_group":class_group,"input_answer_only":input_answer,
            "input_question_answer":input_qa,"input_question_concept_answer":input_qca,
        })
    # Generate extra canonical concept field by joining source tables.
    concept_rows_data=concept_rows(); taxonomy=taxonomy_rows()
    # Verify exact targets before serializing.
    responses=pd.DataFrame(response_rows)
    correct_counts=responses.correctness_label.value_counts().to_dict()
    expected={"correct":600,"partially_correct":2400,"incorrect":2400,"insufficient_evidence":600,"off_topic":600}
    if correct_counts!=expected: raise ValueError(f"Correctness distribution mismatch {correct_counts}")
    primary_counts=responses[responses.primary_misconception_id!=""].primary_misconception_id.value_counts().to_dict()
    if len(primary_counts)!=12 or set(primary_counts.values())!={300}: raise ValueError(f"Primary misconception distribution mismatch {primary_counts}")
    split_counts=responses.split.value_counts().to_dict()
    if split_counts!={"train":4620,"validation":990,"test_unseen_questions":990}: raise ValueError(f"Split distribution mismatch {split_counts}")
    # Serialize all CSVs.
    tables={
        proc/"concepts.csv":pd.DataFrame(concept_rows_data),
        proc/"questions.csv":pd.DataFrame(questions).drop(columns=["split"]),
        proc/"misconceptions.csv":pd.DataFrame(taxonomy),
        proc/"responses_master.csv":responses,
        proc/"interventions.csv":pd.DataFrame(interventions_rows()),
        proc/"answer_assessment.csv":responses[["response_id","question_id","concept_id","student_answer","correctness_label","correctness_rationale","evidence_span","correct_reasoning_span","input_answer_only","input_question_answer","input_question_concept_answer","split","review_status"]].copy(),
    }
    diag=responses[responses.diagnosis_status.isin(["diagnosed_single","diagnosed_multiple","unclassified_error"])].copy()
    tables[proc/"misconception_diagnosis.csv"]=diag[["response_id","question_id","concept_id","student_answer","correctness_label","diagnosis_status","primary_misconception_id","secondary_misconception_ids","diagnosis_rationale","evidence_span","correct_reasoning_span","secondary_evidence_spans","split","review_status"]]
    mtrain=responses[responses.primary_misconception_id!=""].copy()
    tables[proc/"misconception_training.csv"]=mtrain[["response_id","question_id","concept_id","student_answer","primary_misconception_id","evidence_span","split","review_status"]]
    for path,df in tables.items():
        df.to_csv(path,index=False,encoding="utf-8-sig",quoting=csv.QUOTE_MINIMAL,lineterminator="\n")
    # Split files are full canonical rows and remain unbalanced.
    for split in SPLITS:
        responses[responses.split==split].to_csv(split_dir/({"train":"train.csv","validation":"validation.csv","test_unseen_questions":"test_unseen_questions.csv"}[split]),index=False,encoding="utf-8-sig",lineterminator="\n")
    train=responses[responses.split=="train"]
    min_count=int(train.correctness_label.value_counts().min())
    balanced=pd.concat([train[train.correctness_label==lab].sample(n=min_count,random_state=seed) for lab in CORRECTNESS_ORDER],ignore_index=True)
    balanced=balanced.sample(frac=1,random_state=seed).reset_index(drop=True)
    balanced.to_csv(split_dir/"correctness_train_balanced.csv",index=False,encoding="utf-8-sig",lineterminator="\n")
    # Source data is reference-only; copy forward unchanged.
    original_sources=Path(__file__).resolve().parents[1]/"data"/"raw"/"data_sources.csv"
    if original_sources.exists(): shutil.copy2(original_sources,out_root/"data"/"raw"/"data_sources.csv")
    # Raw provenance snapshot.
    responses.to_csv(raw/"responses_master_synthetic_v3.csv",index=False,encoding="utf-8-sig",lineterminator="\n")
    # Question split ledger.
    pd.DataFrame(ledger).to_csv(reports/"question_split_ledger.csv",index=False,encoding="utf-8-sig",lineterminator="\n")
    # Templates.
    pd.DataFrame(columns=["response_id","question_id","concept_id","student_answer","correctness_label","primary_misconception_id","evidence_span","correct_reasoning_span","annotator_1_label","annotator_1_misconception_id","annotator_1_evidence_span","annotator_2_label","annotator_2_misconception_id","annotator_2_evidence_span","adjudicated_label","adjudicated_misconception_id","reviewer_notes","review_status"]).to_csv(templates/"annotation_template.csv",index=False,encoding="utf-8-sig",lineterminator="\n")
    pd.DataFrame(columns=["anonymous_student_id","question_id","student_answer","collection_date_optional","consent_recorded","consent_version","review_status"]).to_csv(templates/"real_student_response_template.csv",index=False,encoding="utf-8-sig",lineterminator="\n")
    # Stratified 200-row review sample: 10 per concept x correctness.
    sample_parts=[]
    for cid in CONCEPT_ORDER:
        for lab in CORRECTNESS_ORDER:
            subset=responses[(responses.concept_id==cid)&(responses.correctness_label==lab)]
            sample_parts.append(subset.sample(n=10,random_state=seed+sum(map(ord,cid))+len(lab)))
    review_sample=pd.concat(sample_parts,ignore_index=True)
    review_cols=["response_id","question_id","concept_id","student_answer","correctness_label","primary_misconception_id","diagnosis_status","evidence_span","correct_reasoning_span","secondary_misconception_ids","diagnosis_rationale","response_origin","review_status","annotator_1_label","annotator_2_label","adjudicated_label"]
    review_sample[review_cols].to_csv(templates/"human_review_sample_200.csv",index=False,encoding="utf-8-sig",lineterminator="\n")
    # Convenience quality counters.
    return {"output_root":str(out_root),"response_count":len(responses),"question_count":len(questions),"misconception_count":len(taxonomy),
        "correctness_distribution":correct_counts,"primary_misconception_distribution":primary_counts,"split_distribution":split_counts,
        "diagnosis_eligible_count":len(diag),"misconception_training_count":len(mtrain),"balanced_train_count":len(balanced),
        "response_frame_count":len(set(responses.template_family)),"question_split_distribution":{f"{k[0]}:{k[1]}":int(v) for k,v in pd.DataFrame(ledger).groupby(["concept_id","split"]).size().to_dict().items()}}


def main():
    parser=argparse.ArgumentParser(description="Generate Adaptive Tutor AI v0.3.0 synthetic dataset")
    parser.add_argument("--seed",type=int,default=DEFAULT_SEED)
    parser.add_argument("--output-root",type=Path,default=Path(__file__).resolve().parents[1]/"staging"/"v0.3.0")
    args=parser.parse_args()
    summary=generate_dataset(args.seed,args.output_root)
    print(json.dumps(summary,ensure_ascii=False,indent=2,default=str))

if __name__=="__main__": main()
