@echo off
REM ============================================================
REM UAV Detection & Tracking Dashboard Launcher
REM ============================================================
REM This script launches the Streamlit dashboard with one click.
REM 
REM Prerequisites:
REM   - .venv exists and has dependencies installed
REM   - Run export_detections.py and build_metrics.py first
REM ============================================================

cd /d %~dp0\..

echo ============================================================
echo  UAV Detection ^& Tracking Dashboard
echo ============================================================
echo.

REM Activate virtual environment
if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
) else (
    echo ERROR: Virtual environment not found at .venv\
    echo Please run: python -m venv .venv
    echo Then: .venv\Scripts\activate ^& pip install -r requirements.txt
    pause
    exit /b 1
)

echo Starting Streamlit server...
echo Dashboard will open in your browser.
echo Press Ctrl+C to stop.
echo.

streamlit run app.py --server.headless true --browser.gatherUsageStats false

pause
