$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

if (-not (Test-Path ".\\.venv\\Scripts\\python.exe")) {
    throw "Project virtual environment not found at .venv. Activate or create the project's existing .venv first."
}

# These flags explicitly enable Gemini as the sole evaluator for synthetic-data testing.
$env:GEMINI_PRIMARY_MODE = "true"
$env:GEMINI_SYNTHETIC_DATA_ONLY = "true"

& ".\\.venv\\Scripts\\python.exe" -m uvicorn backend.main_gemini_primary_v043_candidate:app --host 127.0.0.1 --port 8002
