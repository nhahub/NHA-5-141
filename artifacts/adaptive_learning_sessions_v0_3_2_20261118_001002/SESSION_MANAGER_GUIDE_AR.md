# دليل جلسات Adaptive Tutor AI v0.3.2

1. `student_session_queue.csv` هو المحتوى المسموح بعرضه للطالب. لا تعرض ملف المراجع للطالب.
2. `reviewer_followup_assessment_queue.csv` يحتوي الإجابة المرجعية ومعرف التشخيص؛ احتفظ به للمراجع فقط.
3. اجمع إجابة المتابعة في `followup_responses_template.csv` باستخدام `session_id` المطابق.
4. لا تستخدم Correctness Baseline الحالي للحكم تلقائيًا على إجابة سؤال المتابعة؛ أسئلة التدخلات لم يُثبت بعد أن الموديل مدرّب/مُقيّم عليها.
5. اترك `mastery_status=not_assessed` حتى تُقيّم إجابة المتابعة باستخدام Rubric مستقل ومراجَع.
6. قيم `reviewer_decision` المقترحة للمراجع: `correct`, `partially_correct`, `incorrect`, `insufficient_evidence`, `needs_human_review`.

هذه الحزمة تنظّم جلسة المتابعة ولا تقيس مكسب التعلم أو تثبت إتقان الطالب. محتوى التدخلات الحالي يحمل حالة `ai_revised_pending_instructor_review`.
