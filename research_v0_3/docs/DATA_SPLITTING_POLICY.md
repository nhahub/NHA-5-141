# سياسة تقسيم البيانات ومنع التسريب — v0.3.0

1. التقسيم على مستوى `question_id` وليس صف الإجابة.
2. لكل مفهوم: 28 train و6 validation و6 test unseen؛ المجموع 112/24/24 سؤالًا.
3. جميع الردود التابعة لسؤال واحد توضع في split واحد فقط.
4. عدد الردود الفعلي: train=4,620، validation=990، test_unseen_questions=990.
5. `student_id` الاصطناعي فريد عبر الردود ولا يتكرر بين الأقسام؛ لا يمثل هوية طالب واقعي.
6. يتم موازنة correctness على train فقط عبر undersampling دون replacement: 420 لكل فئة؛ تظل validation/test على توزيعها الأصلي.
7. لا يتم fit لأي vectorizer أو vocabulary أو IDF أو scaler أو feature-selection على validation/test. أي preprocessing لاحق يجب fit على train فقط ثم transform للبقية.
8. عائلات الأسلوب ليست معزولة بين splits؛ بل هي مشتركة وموزعة في كل فئة لمنع split-specific style cues. ولذلك لا يعتبر اشتراك اسم family تسريبًا بمفرده. يراجع التدقيق التوزيع وعدم وجود علاقة حتمية بين family والlabel/split.
9. يجري فحص exact normalized duplicates وnear-duplicates عبر الأزواج بين الأقسام. threshold الحالي RapidFuzz ratio=90. الصفر لا يثبت انعدام التشابه الدلالي.
10. المدخلات المسموحة: `input_answer_only`, `input_question_answer`, `input_question_concept_answer`. لا تُدخل label أو rationale أو evidence أو IDs أو template metadata أو review status أو split كميزات.
11. Question-only baseline يستخدم نص السؤال فقط على 540 ردًا من 24 سؤال اختبار (6 لكل مفهوم)، ويهدف إلى كشف ارتباط السؤال بالوسم. لا يثبت تعلم دلالات إجابات الطلاب.
12. لا يتم تغيير التقسيم بعد الاطلاع على نتائج الاختبار. أي تعديل مستقبلي يتطلب إصدارًا جديدًا وتوثيقًا.
