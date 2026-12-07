"""Rule-based next-activity selection using confident model outcomes and teacher-confirmed evidence."""
from decision_layer import ACCEPT, HINT, REVIEW, CORRECT


class AdaptivePolicy:
    def __init__(self, learner_store, question_bank, mastery_min_evidence=2, mastery_threshold=0.8):
        self.learners = learner_store
        self.bank = question_bank
        self.mastery_min_evidence = int(mastery_min_evidence)
        self.mastery_threshold = float(mastery_threshold)

    def recommend(self, student_id, question_id, decision, predicted_class, final_label=None):
        current = self.bank.get(question_id)
        if current is None:
            return {
                "action": "custom_question",
                "concept": None,
                "mastery": None,
                "question": None,
                "message": "This custom question is not mapped to a concept, so no next question can be selected yet.",
            }

        concept = current["concept"]
        mastery = self.learners.get_mastery(student_id, concept)
        if decision == REVIEW and final_label is None:
            return {
                "action": "await_teacher_review",
                "concept": concept,
                "mastery": mastery,
                "question": None,
                "message": "Wait for the teacher's review before the next adaptive activity.",
            }

        effective_label = final_label if final_label is not None else predicted_class
        effective_decision = ACCEPT if effective_label == CORRECT else HINT if final_label is not None else decision
        if effective_decision == HINT:
            repeated = self._repeated_misconception(student_id, concept, effective_label)
            if repeated >= 2:
                return self._recommend_question(
                    student_id, current, concept, mastery, "contrastive_question",
                    "The same misconception appeared repeatedly; try a contrastive question.",
                    activity_type="contrastive",
                )
            return self._recommend_question(
                student_id, current, concept, mastery, "targeted_practice",
                "Review the hint, then try another question on this concept.",
            )

        if effective_decision == ACCEPT:
            difficulty_is_reviewed = current.get("difficulty_reviewed", False) and current.get("difficulty") is not None
            if mastery["total_evidence"] >= self.mastery_min_evidence and mastery["score"] < 0.5:
                if not difficulty_is_reviewed:
                    return self._recommend_question(
                        student_id, current, concept, mastery, "practice_difficulty_unrated",
                        "Evidence is weak, but this question bank has no teacher-reviewed difficulty ratings, so it cannot safely choose an easier question.",
                    )
                return self._recommend_question(
                    student_id, current, concept, mastery, "easier_question",
                    "Recent accepted and teacher-reviewed evidence is weak; practise with an easier question.",
                    max_difficulty=current["difficulty"] - 1,
                )
            if (mastery["total_evidence"] >= self.mastery_min_evidence
                    and mastery["score"] >= self.mastery_threshold):
                if not difficulty_is_reviewed:
                    return self._recommend_question(
                        student_id, current, concept, mastery, "practice_difficulty_unrated",
                        "Evidence is strong, but this question bank has no teacher-reviewed difficulty ratings, so it cannot safely choose a harder question.",
                    )
                return self._recommend_question(
                    student_id, current, concept, mastery, "harder_question",
                    "The evidence shows strong performance; try a harder question on this concept.",
                    min_difficulty=current["difficulty"] + 1,
                )
            return self._recommend_question(
                student_id, current, concept, mastery, "same_concept_practice",
                "Keep practising this concept to build more evidence.",
            )

        return {
            "action": "no_adaptive_action",
            "concept": concept,
            "mastery": mastery,
            "question": None,
            "message": "No adaptive activity is available for this result.",
        }

    def _repeated_misconception(self, student_id, concept, current_label):
        repeats = 0
        for attempt in self.learners.concept_attempts(student_id, concept):
            if attempt["final_label"] is not None:
                label = attempt["final_label"]
                is_misconception = label != CORRECT
            elif attempt["decision"] == HINT:
                label = attempt["predicted_class"]
                is_misconception = True
            elif attempt["decision"] == ACCEPT:
                break
            else:
                continue

            if not is_misconception:
                break
            if label != current_label:
                break
            repeats += 1
        return repeats

    def _recommend_question(self, student_id, current, concept, mastery, action, message,
                            activity_type=None, max_difficulty=None, min_difficulty=None, exact_difficulty=None):
        history = self.learners.list_for_student(student_id, limit=10000)
        seen = {}
        for attempt in history:
            seen[attempt["question_id"]] = seen.get(attempt["question_id"], 0) + 1

        candidates = [
            item for item in self.bank.for_concept(concept)
            if item["question_id"] != current["question_id"]
            and (activity_type is None or item["activity_type"] == activity_type)
            and (max_difficulty is None or (item.get("difficulty_reviewed") and item["difficulty"] is not None and item["difficulty"] <= max_difficulty))
            and (min_difficulty is None or (item.get("difficulty_reviewed") and item["difficulty"] is not None and item["difficulty"] >= min_difficulty))
            and (exact_difficulty is None or (item.get("difficulty_reviewed") and item["difficulty"] == exact_difficulty))
        ]
        # If the bank lacks a contrastive item, still offer another concept question
        # while being explicit that it is ordinary practice, not a contrast exercise.
        fallback_to_practice = False
        if not candidates and activity_type == "contrastive":
            candidates = [item for item in self.bank.for_concept(concept) if item["question_id"] != current["question_id"]]
            fallback_to_practice = bool(candidates)
        candidates.sort(key=lambda item: (seen.get(item["question_id"], 0), item.get("difficulty") or 0, item["question_id"]))
        question = candidates[0] if candidates else None
        if fallback_to_practice:
            action = "additional_practice"
            message += " This concept has no teacher-reviewed contrastive question yet, so this is another practice question."
        if question is None:
            message += " The current question bank has no matching activity for this concept yet."
        return {
            "action": action if question else "question_bank_gap",
            "concept": concept,
            "mastery": mastery,
            "question": question,
            "message": message,
        }
