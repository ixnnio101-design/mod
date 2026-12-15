@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Run setup.bat first.
  pause
  exit /b 1
)

start "NEXUS API" cmd /k "cd /d ""%~dp0"" && "".venv\Scripts\python.exe"" -m uvicorn nexus.api:app --host 127.0.0.1 --port 8000"
start "NEXUS UI" cmd /k "cd /d ""%~dp0"" && "".venv\Scripts\python.exe"" -m http.server 5173 --bind 127.0.0.1 --directory app"

timeout /t 2 /nobreak >nul
start "" "http://127.0.0.1:5173"
