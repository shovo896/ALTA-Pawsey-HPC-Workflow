@echo off
setlocal
cd /d "%~dp0"
title Pawsey 4-GPU Jupyter Launcher
echo.
echo Starting Pawsey Jupyter launcher from:
echo %CD%
echo Enter your Pawsey password only when OpenSSH prompts for it.
echo This window will remain open if Pawsey rejects or disconnects the session.
echo.

py -3 -u "%~dp0start_pawsey_jupyter_4gpu.py"
set "EXIT_CODE=%ERRORLEVEL%"

echo.
echo Launcher exited with code %EXIT_CODE%.
echo Copy the error shown above before closing this window.
pause
exit /b %EXIT_CODE%
