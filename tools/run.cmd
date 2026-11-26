@echo off
rem Builds Fruit-Finder if needed and runs it with tracking. Same options as tools\run.ps1;
rem this wrapper only exists so it works where PowerShell's execution policy blocks scripts.
rem   tools\run.cmd
rem   tools\run.cmd -Webcam -Detector classical
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*
exit /b %ERRORLEVEL%
