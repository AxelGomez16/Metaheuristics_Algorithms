@echo off
setlocal
pushd "%~dp0" || exit /b 1

echo Choose an environment manager:
echo   M - micromamba
echo   C - Anaconda/conda
echo   P - Python 3.12 venv
choice /c MCP /n /m "Enter M, C, or P: "
if errorlevel 255 goto failed
if errorlevel 3 goto python
if errorlevel 2 goto conda
if errorlevel 1 goto micromamba
goto failed

:micromamba
where micromamba >nul 2>&1
if errorlevel 1 (
    echo ERROR: micromamba was not found on PATH.
    goto failed
)
call micromamba create -f ma_venv.yml
if errorlevel 1 goto failed
call micromamba run -n ma_venv python -m pip install -r requirements.txt
if errorlevel 1 goto failed
call micromamba run -n ma_venv python -m pip install -e .
if errorlevel 1 goto failed
echo Environment ready. Run commands with: micromamba run -n ma_venv python ...
goto success

:conda
where conda >nul 2>&1
if errorlevel 1 (
    echo ERROR: conda was not found on PATH. Open an Anaconda Prompt and try again.
    goto failed
)
call conda env create -f ma_venv.yml
if errorlevel 1 goto failed
call conda run -n ma_venv python -m pip install -r requirements.txt
if errorlevel 1 goto failed
call conda run -n ma_venv python -m pip install -e .
if errorlevel 1 goto failed
echo Environment ready. Run commands with: conda run -n ma_venv python ...
goto success

:python
if exist ".venv" (
    echo ERROR: .venv already exists. Choose another setup method or move it first.
    goto failed
)
py -3.12 -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" >nul 2>&1
if not errorlevel 1 (
    py -3.12 -m venv .venv
) else (
    python -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" >nul 2>&1
    if errorlevel 1 (
        echo ERROR: Python 3.12 was not found. Install it or use micromamba or conda.
        goto failed
    )
    python -m venv .venv
)
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -e .
if errorlevel 1 goto failed
echo Environment ready. Activate it with: .venv\Scripts\activate.bat
goto success

:failed
echo Setup failed. An environment may have been partially created; check it before retrying.
popd
exit /b 1

:success
popd
exit /b 0
