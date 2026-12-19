@echo off
rem ============================================================
rem  img2chapter - download the optional TrOCR model (resumable)
rem  Model: microsoft/trocr-base-printed (English printed text)
rem  For Chinese scans the default RapidOCR engine is recommended;
rem  its models ship inside the rapidocr-onnxruntime package.
rem  Keep this file ASCII-only.
rem ============================================================
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "PY=python"
where python >nul 2>nul
if errorlevel 1 (
    where py >nul 2>nul
    if not errorlevel 1 set "PY=py -3"
)

echo.
echo [1/3] check local model
%PY% probes\fetch_model.py --check
if not errorlevel 1 (
    echo Model is already complete, skip download.
    goto probe
)

echo.
echo [2/3] download via hf-mirror.com (resumable)
%PY% probes\fetch_model.py --model microsoft/trocr-base-printed --dest models\trocr --mirror https://hf-mirror.com --workers 2
if not errorlevel 1 goto probe

echo.
echo [warn] snapshot failed, retrying with plain HTTP ...
%PY% probes\fetch_model.py --plain --model microsoft/trocr-base-printed --dest models\trocr --mirror https://hf-mirror.com --workers 2
if errorlevel 1 (
    echo.
    echo [FAILED] Download it manually from:
    echo   https://hf-mirror.com/microsoft/trocr-base-printed/tree/main
    echo and put the files into: %~dp0models\trocr\
)

:probe
echo.
echo ---------- probe ----------
%PY% run_cli.py probe
echo.
pause
exit /b 0
