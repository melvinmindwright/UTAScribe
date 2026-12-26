@echo off
setlocal
cd /d "%~dp0"
if exist "venv3\Scripts\activate.bat" (
    call venv3\Scripts\activate.bat
) else (
    echo [!] venv3 not found. Run setup_v3.bat first, or activate your Python environment.
    pause
    exit /b 1
)
echo Launching UTAScribe Studio v3.8.1-alpha...
python -m src.studio_app
pause
