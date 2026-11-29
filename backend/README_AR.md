# Adaptive Tutor AI — FastAPI Backend (Local Prototype)

هذا الـBackend يربط React بموديلات المشروع الحالية محليًا. لا يتم تحميل ملفات Joblib في المتصفح.

## متطلبات الملفات

يجب تشغيله من جذر المشروع الذي يحتوي على:

- `data/processed/questions.csv`
- `data/processed/misconceptions.csv`
- `data/processed/interventions.csv` (نسخة v0.3.1 ذات 36 تدخلًا)
- `artifacts/baseline_v0_3_0_20261117_171517/correctness_baseline.joblib`
- `artifacts/baseline_v0_3_0_20261117_171517/misconception_baseline.joblib`
- `artifacts/diagnosis_gate_candidate_v0_3_0_20261117_190356/diagnosis_gate_candidate.joblib`
- `artifacts/misconception_open_set_abstention_v0_3_0_20261117_213856/misconception_open_set_abstention_report.json`

**لا يحتوي هذا الحزمة على Model Artifacts.** سيتم تحميل الملفات من مشروعك الحالي دون نسخها أو تعديلها.

## 1) تثبيت الاعتمادات

من PowerShell داخل جذر المشروع:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\backend\requirements.txt
```

لا تعِد تثبيت scikit-learn ولا تحدّثه هنا. يجب أن يظل الإصدار `1.9.1` كما استُخدم عند بناء الـArtifacts.

## 2) تشغيل Backend

من جذر المشروع:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

أو شغّل `backend/run_backend.ps1` من PowerShell:

```powershell
.\backend\run_backend.ps1
```

عند التشغيل الناجح سيحمّل الموديلات والـTaxonomy والتدخلات مرة واحدة عند بدء الخدمة. إذا كان ملف Gate أو ملف مطلوب غير موجود، سيتوقف بدء الخدمة برسالة توضح المسار الناقص؛ لن يتحول إلى Demo بصمت.

تحقق من:

- `http://127.0.0.1:8000/api/v1/health`
- `http://127.0.0.1:8000/docs`

## 3) إعداد React

في `adaptive-tutor-react/.env`:

```env
VITE_DEMO_MODE=false
VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1
```

أوقف Vite ثم أعد تشغيله بعد تعديل `.env`:

```powershell
cd .\adaptive-tutor-react
npm run dev
```

## 4) API routes

- `GET /api/v1/health`
- `GET /api/v1/concepts`
- `POST /api/v1/sessions`
- `POST /api/v1/sessions/{session_id}/answers`
- `POST /api/v1/sessions/{session_id}/follow-up`
- `GET /api/v1/history`
- `GET /api/v1/progress`

الأسئلة تُقرأ من `questions.csv`. إذا وُجد عمود `question_split`، يستبعد الـBackend مجموعة `test_unseen_question` من بنك أسئلة الطالب. يتجنب تكرار السؤال للمتعلم المحلي حتى تنتهي الأسئلة المتاحة للمفهوم.

## 5) ماذا يسجل النظام؟

يُنشأ SQLite database في:

`artifacts/api_runtime/adaptive_tutor_sessions.sqlite3`

يسجل جلسات التدريب، الإجابة الأولية، نتيجة الـPipeline، والـFollow-up response. لا يتم تخزين `reference_answer` في Student Queue ولا إرساله إلى React.

## حدود الـPrototype

- Local prototype only: يستمع على `127.0.0.1` ولا يحتوي على تسجيل دخول أو إدارة حسابات؛ لا تعرّضه للإنترنت.
- محتوى التدخلات ما زال `ai_revised_pending_instructor_review`.
- الـMisconception score هو raw row-normalized `predict_proba` ranking score وليس احتمالًا معايرًا للصحة.
- Follow-up responses تُحفظ على أنها `received_pending_review`؛ لا يوجد تقييم دلالي تلقائي ولا يتم منح Mastery.
- لا تستخدم الأرقام أو النتائج السابقة على البيانات الاصطناعية كدليل على Learning Gain حقيقي.
