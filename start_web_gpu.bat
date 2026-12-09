@echo off
REM ============================================================
REM  start_web_gpu.bat - launch the web app with AMD GPU accel
REM ============================================================
REM  Uses the Python 3.12 .venv-gpu virtual environment so
REM  torch-directml is available. Falls back to CPU cleanly if
REM  the venv is missing or DirectML cannot initialize.
REM ============================================================
cd /d "%~dp0"

if not exist ".venv-gpu\Scripts\activate.bat" (
    echo ERROR: .venv-gpu not found.
    echo Run this one-time setup first:
    echo   py -3.12 -m venv .venv-gpu
    echo   .venv-gpu\Scripts\activate
    echo   pip install torch-directml "numpy^<2.1" pandas scipy scikit-learn optuna nba_api psutil
    pause
    exit /b 1
)

call .venv-gpu\Scripts\activate.bat
python -c "import torch_directml; print('DirectML device:', torch_directml.device_name(0))" || (
    echo WARNING: torch_directml import failed. The app will run on CPU.
)

REM Fitted field model for the contest-field simulation (field_engine.py). Delete the next line to go back to the old field.
set FIELD_ENGINE=learner
python web_app.py
pause