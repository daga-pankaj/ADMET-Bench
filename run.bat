@echo off
cd /d "%~dp0"

rem Use a project-local venv so another "python" on PATH (e.g. the
rem Python 2.7 bundled with MGLTools) cannot hijack the launch.
set "VENV_PY=%~dp0.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo Creating virtual environment in .venv ...
    py -3 -m venv .venv
    if errorlevel 1 (
        echo ERROR: could not create .venv. Install Python 3.10+ with the "py" launcher.
        pause
        exit /b 1
    )
)

"%VENV_PY%" -c "import streamlit, rdkit, xgboost, lightgbm, optuna" >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies...
    "%VENV_PY%" -m pip install --upgrade pip
    "%VENV_PY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo ERROR: dependency install failed.
        pause
        exit /b 1
    )
)

rem Uncomment to train XGBoost on the GPU
rem set ADMET_GPU=1

"%VENV_PY%" -m streamlit run app.py
