# قاموس البيانات — Adaptive Tutor AI v0.3.0

جميع ملفات CSV بترميز UTF-8 مع BOM. القيم غير المتاحة تُترك فارغة؛ القوائم متعددة القيم تُخزن JSON داخل الخلية. الحقول الفارغة لا تعني فئة تشخيصية.

## 1) ملفات المفاهيم والتصورات والأسئلة

- `concepts.csv`: `concept_id`, `concept_name`, `description`, `learning_objectives`, `included_subtopics`.
- `questions.csv`: `question_id`, `concept_id`, `subtopic`, `question_type`, `difficulty`, `cognitive_level`, `question_text`, `reference_answer`, `expected_key_points`, `possible_misconception_ids`, `answer_key_source`, `review_status`, plus curated `answer_context` used to specialize reference points.
- `misconceptions.csv`: معرف التصور والمفهوم والاسم والتعريف والفهم الصحيح والمعتقدات الشائعة وقواعد الحدود والفئات الملتبسة ومراجع المعالجة وحالة المراجعة.

## 2) الإجابات والتشخيص

`responses_master.csv` هو المصدر الأساسي ويشمل:

- الهوية والربط: `response_id`, `question_id`, `student_id`, `concept_id`.
- النصوص والمدخلات: `student_answer`, `input_answer_only`, `input_question_answer`, `input_question_concept_answer`.
- صحة الإجابة: `correctness_label`, `correctness_rationale`.
- الدليل: `evidence_span`, `correct_reasoning_span`.
- التشخيص: `diagnosis_status`, `primary_misconception_id`, `secondary_misconception_ids`, `diagnosis_rationale`.
- المنشأ والمراجعة: `response_origin`, `generator_model`, `generation_prompt_version`, `generation_method`, `template_family`, `template_id`, `review_status`, `annotator_1_label`, `annotator_2_label`, `adjudicated_label`.
- الفصل والإصدار: `split`, `dataset_version`.

## 3) ملفات المهام

- `answer_assessment.csv`: سجلات مهمة الحكم على correctness؛ الهدف `correctness_label`.
- `misconception_diagnosis.csv`: 4,800 سجل تحليلي يضم الحالات ذات التصور المحدد والحالات غير المصنفة/التي تحتاج الامتناع عن التشخيص.
- `misconception_training.csv`: 3,600 سجل فقط لها primary misconception صالح؛ لا تدخل الحالات غير المصنفة في تصنيف الفئات الاثنتي عشرة.
- `interventions.csv`: الشرح والتلميح وسؤال المعالجة والإجابة المرجعية والناتج التعليمي لكل misconception.

## 4) التقسيمات

- `train.csv`: 4,620 ردًا.
- `validation.csv`: 990 ردًا.
- `test_unseen_questions.csv`: 990 ردًا على معرفات أسئلة غير موجودة في التدريب والتحقق.
- `correctness_train_balanced.csv`: 2,100 صف من train فقط، 420 لكل فئة دون replacement.

## 5) القوالب والمراجعة البشرية

- `annotation_template.csv`: صفوف فارغة لتسجيل ترميز المراجعين.
- `real_student_response_template.csv`: قالب جمع منفصل للبيانات الواقعية.
- `human_review_sample_200.csv`: عينة اصطناعية stratified، 10 أمثلة لكل تقاطع مفهوم × فئة correctness (4×5×10)، وجميع حقول المراجعة فارغة.

لا تستخدم أي `rationale`, `evidence_span`, `correctness_label`, `misconception_id`, `review_status`, أو split/IDs/metadata كميزات نموذجية. استخدم فقط أحد أعمدة `input_*` المقصودة.
