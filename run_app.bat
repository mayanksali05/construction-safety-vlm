@echo off
REM Starts the safety inspector demo in your browser.
cd /d "%~dp0"
set HF_HOME=%~dp0hf_cache
call venv-vlm\Scripts\activate.bat
python -c "import streamlit" 2>nul || pip install streamlit
streamlit run app\streamlit_app.py
pause
