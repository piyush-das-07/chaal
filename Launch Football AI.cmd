@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.ps1 or prepare the project virtual environment before launching.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m src.app
