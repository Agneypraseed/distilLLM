@echo off
setlocal
where py >nul 2>&1
if not errorlevel 1 (
    py -3 "%~dp0run.py" serve --open %*
    exit /b
)
python "%~dp0run.py" serve --open %*
