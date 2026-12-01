@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo AstraTag needs the project Python environment in .venv.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" "astratag_gui.py" %*
