@echo off
setlocal
set PY=%USERPROFILE%\.venvs\p03\Scripts\python.exe

if not exist "%PY%" (
    echo [x] no env found. Run setup_env.bat first.
    pause
    exit /b 1
)

cd /d "%~dp0"
"%PY%" %*
