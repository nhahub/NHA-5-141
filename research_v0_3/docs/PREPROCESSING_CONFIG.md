# إعدادات تجهيز النص للنماذج — v0.3.0

## المدخلات الثلاثة

A. `input_answer_only`: نص `student_answer` حرفيًا.
B. `input_question_answer`: السؤال كاملًا ثم الإجابة الأصلية حرفيًا.
C. `input_question_concept_answer`: السؤال ثم اسم المفهوم ثم الإجابة الأصلية حرفيًا.

كلها تُبنى من الأعمدة canonical دون إعادة كتابة الإجابة، ويختبر التدقيق التطابق صفًا بصف. لا تُضف targets أو rationale أو evidence أو annotation/split/ID metadata إلى prompt النموذج.

## سياسات ما قبل التدريب

- احتفظ بـ`student_answer` الخام كما هو.
- لا تصحح الأخطاء اللغوية أو تحذف كلمات تقنية من النص الخام.
- اقسم البيانات أولًا على مستوى السؤال.
- قم بعمل `fit` للـtokenizer/vectorizer/IDF/feature selection على train فقط؛ ثم استخدم `transform` على validation/test.
- استخدم validation لاختيار الإعدادات وearly stopping، ولا تُكرر tuning على test.
- احتفظ بملف التدريب الأصلي غير المتوازن. `correctness_train_balanced.csv` اختياري للتجارب؛ لا توازن validation/test.
- اعرض precision/recall/F1 لكل فئة وmacro-F1 وconfusion matrix وcalibration/abstention analysis، وليس accuracy وحدها.
