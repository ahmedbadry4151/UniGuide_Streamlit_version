@echo off
cd /d "%~dp0"
if not exist ".venv" (
    python -m venv --system-site-packages .venv
    .venv\Scripts\python -m pip install -r requirements.txt
)
.venv\Scripts\python -m uvicorn api:app --host 0.0.0.0 --port 8000
