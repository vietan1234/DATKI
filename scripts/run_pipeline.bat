@echo off
REM ============================================================
REM Full Pipeline: Export detections + Build metrics + Dashboard
REM ============================================================

cd /d %~dp0\..

echo ============================================================
echo  UAV Detection Analysis Pipeline
echo ============================================================
echo.

if not exist ".venv\Scripts\activate.bat" (
    echo ERROR: Virtual environment not found!
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat

REM Check if baseline run exists
if not exist "outputs\baseline" (
    echo WARNING: outputs\baseline not found.
    echo Please run detection first with scripts\run_detect.py
    pause
    exit /b 1
)

echo [1/3] Exporting detections...
python scripts\export_detections.py --run baseline
if errorlevel 1 (
    echo ERROR: export_detections.py failed!
    pause
    exit /b 1
)

echo.
echo [2/3] Building metrics...
python scripts\build_metrics.py --run baseline
if errorlevel 1 (
    echo ERROR: build_metrics.py failed!
    pause
    exit /b 1
)

echo.
echo [3/3] Launching dashboard...
echo.
streamlit run app.py --server.headless true --browser.gatherUsageStats false

pause
