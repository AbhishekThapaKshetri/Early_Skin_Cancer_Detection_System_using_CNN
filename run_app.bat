@echo off
setlocal
cd /d "%~dp0"
set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
  where py >nul 2>nul
  if errorlevel 1 (
    echo Python was not found. Install Python 3.12 or newer and try again.
    pause
    exit /b 1
  )
  py -3 -m venv ".venv"
  if errorlevel 1 (
    echo Could not create the Python environment.
    pause
    exit /b 1
  )
)

"%PYTHON_EXE%" -c "import numpy, PIL, tensorflow" >nul 2>nul
if errorlevel 1 (
  echo Installing the app's Python packages. This may take several minutes.
  "%PYTHON_EXE%" -m pip install -r requirements-app.txt
  if errorlevel 1 (
    echo Package installation failed. Check your internet connection and Python version.
    pause
    exit /b 1
  )
)

"%PYTHON_EXE%" app.py
if errorlevel 1 (
  echo The app stopped because of an error. Check the message above.
  pause
  exit /b 1
)
