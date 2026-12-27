@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Prepare the project virtual environment as described in README.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m src.launch
if errorlevel 1 pause
