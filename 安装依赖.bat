@echo off
rem ============================================================
rem  img2chapter - install dependencies from domestic mirrors
rem  Keep this file ASCII-only: cmd.exe reads .bat in the OEM
rem  code page, so non-ASCII text would break parsing.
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
echo [1/3] Python
%PY% -c "import sys; print(sys.version.split()[0], sys.executable)"
if errorlevel 1 goto fail

echo.
echo [2/3] pip install -r requirements.txt (aliyun mirror)
%PY% -m pip install --index-url https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com -r requirements.txt
if errorlevel 1 goto fail

echo.
echo [3/3] Environment check
%PY% run_cli.py probe
if errorlevel 1 goto fail
echo.
echo All done. Run: %PY% run_gui.py  (or double-click start bat)
pause
exit /b 0

:fail
echo.
echo [ERROR] install failed, see the messages above.
echo   You can also set a different mirror, for example:
echo     -i https://pypi.tuna.tsinghua.edu.cn/simple
pause
exit /b 1
