# Adaptive Tutor AI — React Dark UI + FastAPI Local Backend v0.3.0

هذه الحزمة تضيف Dark Mode افتراضيًا وتربط واجهة React بالـPython ML pipeline من خلال FastAPI محلي.

## ما الذي تم ربطه؟

- اختيار سؤال متغير من `data/processed/questions.csv` على الخادم.
- استبعاد مجموعة `test_unseen_question` من بنك أسئلة الطالب إذا كان عمود `question_split` متاحًا.
- تحميل Correctness Classifier وDiagnosis Gate وMisconception Classifier من مسارات Artifacts الموجودة في المشروع.
- تطبيق Diagnosis Gate threshold `0.9675421887000231` كما هو محفوظ في Gate bundle.
- تطبيق Misconception Open-Set threshold من تقرير التحقق السابق (المتوقع `0.6508670808898135`).
- اختيار Intervention من ملف `data/processed/interventions.csv` v0.3.1 ذي 36 صفًا.
- حفظ الجلسات والإجابات محليًا في SQLite.
- حفظ إجابة Follow-up للمراجعة فقط؛ لا يوجد semantic scoring أو Mastery award آلي.

## التثبيت

افك ضغط الحزمة داخل جذر مشروعك الحالي بجوار `data/`, `artifacts/`, و`.venv/`. اسمح باستبدال ملفات React وملفات backend فقط. لا تحذف أو تستبدل مجلدات `data/` أو `artifacts/` أو `.venv/`.

### 1. تثبيت FastAPI وUvicorn داخل نفس البيئة

من جذر المشروع:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\backend\requirements.txt
```

هذه الخطوة لا تغيّر إصدار scikit-learn؛ احتفظ بالإصدار `1.9.1` الذي أنشئت به النماذج.

### 2. تأكد من إعداد React

افتح `adaptive-tutor-react/.env` وضع:

```env
VITE_DEMO_MODE=false
VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1
```

يجب إيقاف Vite وإعادة تشغيله بعد تعديل `.env`.

### 3. تشغيل الـBackend

Terminal أو PowerShell الأول، من جذر المشروع:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

عند النجاح تظهر رسالة Uvicorn listening على `127.0.0.1:8000`.

افتح للتحقق:

- `http://127.0.0.1:8000/api/v1/health`
- `http://127.0.0.1:8000/docs`

### 4. تشغيل React

Terminal ثانٍ:

```powershell
cd .\adaptive-tutor-react
npm run dev
```

افتح `http://127.0.0.1:5173` ثم Settings وتحقق أن الاتصال Connected.

## Required artifacts and data

يجب أن تكون هذه الملفات موجودة بالفعل في مشروعك:

```text
artifacts/baseline_v0_3_0_20261117_171517/correctness_baseline.joblib
artifacts/baseline_v0_3_0_20261117_171517/misconception_baseline.joblib
artifacts/diagnosis_gate_candidate_v0_3_0_20261117_190356/diagnosis_gate_candidate.joblib
artifacts/misconception_open_set_abstention_v0_3_0_20261117_213856/misconception_open_set_abstention_report.json
data/processed/questions.csv
data/processed/misconceptions.csv
data/processed/interventions.csv
```

الـZIP لا يحتوي على Model Artifacts. سيقرأ الـBackend الملفات من المسارات الحالية. لو ظهر Missing file عند تشغيل Uvicorn، لا تنشئ موديلًا بديلًا ولا تغيّر المسارات عشوائيًا؛ ابعت رسالة الخطأ.

## اختبارات المطور

من جذر المشروع:

```powershell
.\.venv\Scripts\python.exe -m pytest .\backend\tests -q
cd .\adaptive-tutor-react
npm run test:questions
npm run build
```

## حدود الأمان والاستخدام

- هذا Local Prototype فقط، ويستمع إلى `127.0.0.1`؛ لا تنشره على الإنترنت قبل إضافة Authentication وAuthorization وHTTPS وسياسة خصوصية وإدارة بيانات.
- قواعد CORS تسمح فقط بأصول localhost/127.0.0.1 الخاصة بـVite.
- لا تُرسل الإجابات المرجعية أو expected key points إلى المتصفح.
- يظل `validation_status` للتدخلات `ai_revised_pending_instructor_review`.
- الـMisconception max score هو raw normalized `predict_proba` ranking score وليس احتمالًا معايرًا لصحة التشخيص.
- Follow-up response يُحفظ للمراجعة؛ لا يتم تقييمه دلاليًا تلقائيًا ولا يتم إعلان Mastery.
- البيانات التي تم تقييم النماذج عليها اصطناعية؛ لا تثبت النتائج مكاسب تعلم حقيقية.
