@echo off
REM Double-click this file in Windows Explorer to start the web server
REM and open the app in your default browser.
cd /d "%~dp0"
start "Digit Recognizer Server" ".venv\Scripts\python.exe" app.py
timeout /t 2 >nul
start "" "http://127.0.0.1:5000"
