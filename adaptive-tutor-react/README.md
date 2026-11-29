# Adaptive Tutor AI — React Student UI

React 19 + Vite student interface. The default visual theme is dark, with a user-controlled light/dark toggle.

## Run

```powershell
npm install
npm run dev
```

## Connect to the local FastAPI backend

Set `adaptive-tutor-react/.env`:

```env
VITE_DEMO_MODE=false
VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1
```

Start the FastAPI service from the project root in a separate terminal:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\backend\requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Then restart Vite. See `../ADAPTIVE_TUTOR_FULLSTACK_v0_3_0_START_HERE_AR.md` for the complete setup and required model paths.

## Tests

```powershell
npm run test:questions
npm run build
```

The frontend never loads Joblib artifacts. All inference remains in the Python backend.
