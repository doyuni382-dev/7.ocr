@echo off
REM Double-click this file in Windows Explorer to launch the digit recognizer.
REM %~dp0 resolves to this .bat file's own folder, so it works from any location.
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0digit_recognizer.py"
