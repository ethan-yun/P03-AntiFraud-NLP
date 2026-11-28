@echo off
setlocal
set VENV=%USERPROFILE%\.venvs\p03
set PY=%VENV%\Scripts\python.exe

echo ============================================
echo  P03 Anti-Fraud NLP - Python env setup
echo  venv: %VENV%
echo ============================================
echo.

where py >nul 2>nul
if errorlevel 1 (
    echo [x] py launcher not found. Install Python 3.12 first:
    echo     https://www.python.org/downloads/
    echo     remember to tick Add python.exe to PATH
    pause
    exit /b 1
)

if not exist "%PY%" (
    echo [1/3] creating venv ...
    py -3.12 -m venv "%VENV%"
    if errorlevel 1 goto :err
) else (
    echo [1/3] venv already exists, skip
)

echo [2/3] installing torch CPU build, about 200MB ...
"%PY%" -m pip install --quiet --upgrade pip
"%PY%" -m pip install --timeout 60 --retries 5 --find-links https://mirrors.aliyun.com/pytorch-wheels/cpu/ --index-url https://pypi.tuna.tsinghua.edu.cn/simple torch
if errorlevel 1 goto :err

echo [3/3] installing transformers and matplotlib ...
"%PY%" -m pip install --quiet --timeout 60 --retries 5 -i https://pypi.tuna.tsinghua.edu.cn/simple transformers matplotlib
if errorlevel 1 goto :err

echo.
"%PY%" -c "import torch, transformers, matplotlib; print('[ok] torch', torch.__version__, '| transformers', transformers.__version__, '| matplotlib', matplotlib.__version__)"
echo.
echo ============================================
echo  Done. Now run inside this folder:
echo    run.bat demo_attack.py
echo    run.bat run_pipeline.py --model textcnn --epochs 8
echo ============================================
pause
exit /b 0

:err
echo.
echo [x] install failed. Common causes:
echo     1. network or proxy, try: set HTTPS_PROXY=http://127.0.0.1:7890
echo     2. disk space, torch needs about 2GB
pause
exit /b 1
