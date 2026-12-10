@echo off
REM Run this script after installing requirements.txt in your Python environment.
python -m streamlit run app.py
if errorlevel 1 (
    echo.
    echo Streamlit not found? Run: python -m pip install -r requirements.txt
    pause
)
