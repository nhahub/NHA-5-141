# Adaptive Tutor AI — React Student Interface v0.3.0

تم تحديث الواجهة إلى Dark Mode افتراضيًا مع زر للتبديل إلى Light Mode. كما تم تجهيز React للاتصال بخادم FastAPI المحلي.

راجع الدليل الرئيسي: `ADAPTIVE_TUTOR_FULLSTACK_v0_3_0_START_HERE_AR.md` في جذر المشروع.

متغيرات الاتصال في `adaptive-tutor-react/.env`:

```env
VITE_DEMO_MODE=false
VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1
```

شغّل Python API من جذر المشروع في Terminal منفصل، ثم شغّل React بـ`npm run dev`. لا تحمّل ملفات Joblib في المتصفح؛ تبقى داخل Backend.
