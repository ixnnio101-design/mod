@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Run setup.bat first.
  pause
  exit /b 1
)

call ".venv\Scripts\activate.bat"
echo This replaces the CPU llama-cpp-python wheel with the CUDA 12.1 wheel.
echo It requires a compatible NVIDIA driver and supported GPU.
set /p CONFIRM=Continue? (Y/N):
if /I not "%CONFIRM%"=="Y" exit /b 0

python -m pip uninstall -y llama-cpp-python
if errorlevel 1 goto failed
python -m pip install "llama-cpp-python>=0.3.8,<1" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121
if errorlevel 1 goto failed

echo.
echo CUDA runtime installed. Restart NEXUS and check GPU layers in the learning tab.
pause
exit /b 0

:failed
echo.
echo CUDA wheel installation failed. Re-run setup.bat to restore the CPU runtime.
pause
exit /b 1
