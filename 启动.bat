@echo off
rem Keep this file ASCII-only: cmd.exe parses .bat with the OEM code page.
cd /d "%~dp0"

set "PY=python"
where python >nul 2>nul
if errorlevel 1 (
    where py >nul 2>nul
    if not errorlevel 1 set "PY=py -3"
)

%PY% run_gui.py
if errorlevel 1 (
    echo.
    echo Failed to start. If a dependency is missing, run:
    echo    python -m pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple
    pause
)
