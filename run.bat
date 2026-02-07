@echo off
setlocal

set "PY=.\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [ERROR] Virtual environment python not found at %PY%
  echo Create it with: python -m venv .venv
  exit /b 1
)

"%PY%" -m streamlit run app.py %*
