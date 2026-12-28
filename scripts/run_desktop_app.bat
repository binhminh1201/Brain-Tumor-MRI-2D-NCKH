@echo off
chcp 65001 >nul
cd /d "%~dp0.."
if not exist ".venv\Scripts\pythonw.exe" (
  echo [!] Chua khoi tao moi truong .venv. Hay cai dat theo README.md truoc.
  pause
  exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" app\desktop_app.py
