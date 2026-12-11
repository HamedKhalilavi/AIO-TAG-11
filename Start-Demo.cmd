@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start-demo.ps1" %*
set "demo_error=%errorlevel%"
if not "%demo_error%"=="0" pause
exit /b %demo_error%
