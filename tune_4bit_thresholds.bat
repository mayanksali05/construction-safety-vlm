@echo off
REM Tunes the demo app's thresholds for 4-bit base weights (small GPUs).
REM Scores the 709 validation images with the Run 3 adapter in 4-bit, picks
REM the best threshold per rule, and puts the file in models\run3.
REM Takes a while on a 4 GB GPU. If it stops, run it again: it carries on.
REM Do not press Inspect in the app while this runs (both need the GPU).
cd /d "%~dp0"
set HF_HOME=%~dp0hf_cache
set HF_HUB_OFFLINE=1
set HF_DATASETS_OFFLINE=1
call venv-vlm\Scripts\activate.bat

python scripts\05_predict.py --adapter models\run3 --split val --prompt inspect --load-4bit --batch-size 1 --out outputs\pyes_run3_val_4bit.jsonl
if errorlevel 1 goto failed

python scripts\06_thresholds.py --val outputs\pyes_run3_val_4bit.jsonl
if errorlevel 1 goto failed

copy /y outputs\pyes_run3_val_4bit.thresholds.json models\run3\ >nul
if errorlevel 1 goto failed
echo.
echo Done. 4-bit thresholds are in models\run3. Restart the app to use them.
pause
exit /b 0

:failed
echo.
echo Something went wrong (see the message above). Run this file again to resume.
pause
exit /b 1
