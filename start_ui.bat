@echo off
cd /d "%~dp0"
if not exist ".venv" (
    python -m venv --system-site-packages .venv
    .venv\Scripts\python -m pip install -r requirements-lite.txt
)

rem Start the API in the background if it is not already running
powershell -NoProfile -WindowStyle Hidden -Command "try { Invoke-WebRequest -Uri 'http://127.0.0.1:8000/health' -UseBasicParsing -TimeoutSec 1 | Out-Null } catch { Start-Process -FilePath (Join-Path (Get-Location) '.venv\Scripts\python.exe') -ArgumentList '-m','uvicorn','api:app','--host','127.0.0.1','--port','8000' -WorkingDirectory (Get-Location) -WindowStyle Hidden }"

.venv\Scripts\python -m streamlit run test_ui\streamlit_app.py
