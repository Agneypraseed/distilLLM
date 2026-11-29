@echo off
setlocal
where py >nul 2>&1
if not errorlevel 1 (
    py -3 "%~dp0app.py" %*
    exit /b
)
where python >nul 2>&1
if errorlevel 1 (
    echo Install Python 3 before starting the local handover app.
    pause
    exit /b 1
)
python "%~dp0app.py" %*
exit /b
