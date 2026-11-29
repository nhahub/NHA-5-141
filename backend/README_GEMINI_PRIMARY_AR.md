# Adaptive Tutor AI — Gemini Primary Candidate v0.4.3

This candidate keeps `backend/main.py` untouched. It does not load or call the Local ML predictor for student-facing evaluation.

## Primary evaluation flow

1. Student answer is retained in SQLite while its session remains retryable.
2. Gemini evaluates correctness, expected key-point coverage, and evidence-backed misconception candidates.
3. Candidate diagnoses remain pending human/SME review; confidence is a model self-estimate, not calibrated.
4. Gemini generates a targeted follow-up question.
5. The follow-up answer is sent back to Gemini with the original question, original answer, follow-up prompt, and previous assessment.
6. Gemini returns a semantic follow-up assessment. A single response never establishes mastery.
7. Gemini/provider failures return HTTP 503. There is no Local ML fallback and no automatic retry.

## Evidence and safety limitations

- `evidence_contracts_candidate_v0_1.json` is a draft artifact; its contracts are not SME-approved.
- Exact quote checks prove that an excerpt exists in the answer, not that the excerpt semantically entails a misconception.
- All diagnosis candidates and generated intervention content remain pending instructor/SME review.
- Test only with synthetic or properly anonymized student text. The environment flag is an operator assertion, not a privacy detector.
- Do not commit `.env` or expose `GEMINI_API_KEY`.

## Install and run (PowerShell)

From the project root, install the backend requirements into the existing project environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\backend\requirements.txt
```

Create `backend\.env` from `.env.gemini-primary.example`, then set a valid `GEMINI_API_KEY` privately in that file. Do not paste the key into chat or commit it.

Run the candidate on port 8002:

```powershell
.\backend\run_gemini_primary_v043.ps1
```

Health endpoint:

`http://127.0.0.1:8002/api/v1/health`

Expected healthy mode is `gemini_primary`, with `evaluation_provider=gemini`, `gemini_ready=true`, and `local_ml_authoritative=false`.

For React, use:

```powershell
cd .\adaptive-tutor-react
$env:VITE_API_BASE_URL="http://127.0.0.1:8002/api/v1"
$env:VITE_DEMO_MODE="false"
npm run dev -- --port 5174
```

## Automated tests

From `backend`:

```powershell
..\.venv\Scripts\python.exe -m pytest -q tests/test_gemini_primary_v043.py
```

These tests mock Gemini and verify routing/fail-closed behavior. They do not call the real Gemini API and do not measure model quality.
