@echo off
REM Saves 25 test images (with the right answers) into the test_images folder.
cd /d "%~dp0"
set HF_HOME=%~dp0hf_cache
call venv-vlm\Scripts\activate.bat
python scripts\11_export_test_images.py
pause
