@echo off
setlocal
cd /d "%~dp0"
title FD Research check
set PY=python
if exist ".venv-gpu\Scripts\python.exe" set PY=.venv-gpu\Scripts\python.exe
echo.
echo  FD RESEARCH CHECK
echo  -----------------
echo  Reads the newest FanDuel Research file in projection_data\fd_research_inbox and matches it to the newest DFF pull in uploads.
echo  It changes nothing about your builds. Use it to confirm a download was picked up and matched.
echo.
%PY% fd_intake.py
echo.
pause
