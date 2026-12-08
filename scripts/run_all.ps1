# Launch FastAPI backend and Streamlit frontend together on Windows PowerShell
$ErrorActionPreference = "Stop"

Write-Host "Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$backend = Start-Process -FilePath ".venv\Scripts\python.exe" -ArgumentList "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000" -PassThru

Start-Sleep -Seconds 2
Write-Host "Starting Streamlit dashboard on http://127.0.0.1:8501 ..." -ForegroundColor Green
try {
    & ".venv\Scripts\python.exe" -m streamlit run frontend/app.py --server.port 8501
}
finally {
    if ($backend -and !$backend.HasExited) {
        Stop-Process -Id $backend.Id -Force
    }
}
