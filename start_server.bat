@echo off
cd /d "%~dp0"
if not exist ".venv" (
    python -m venv --system-site-packages .venv
    .venv\Scripts\python -m pip install -r requirements-lite.txt
)
start "" powershell -NoProfile -WindowStyle Hidden -Command "for ($i=0; $i -lt 60; $i++) { try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/health' -UseBasicParsing -TimeoutSec 1; if ($r.StatusCode -eq 200) { Start-Process -FilePath (Join-Path (Get-Location) '.venv\Scripts\python.exe') -ArgumentList '-m','streamlit','run','test_ui\streamlit_app.py' -WorkingDirectory (Get-Location) -WindowStyle Hidden; break } } catch {}; Start-Sleep -Milliseconds 500 }"
.venv\Scripts\python -m uvicorn api:app --host 0.0.0.0 --port 8000
