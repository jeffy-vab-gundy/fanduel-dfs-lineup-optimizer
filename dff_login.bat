@echo off
setlocal
cd /d "%~dp0"
title DFF login
set PY=python
if exist ".venv-gpu\Scripts\python.exe" set PY=.venv-gpu\Scripts\python.exe
echo.
echo  DFF LOGIN
echo  ---------
echo  Use this whenever the web app says the DFF login expired (or DFF only sends 25 players).
echo  A browser opens: log in, then close the window. The script then tests the login and tells you if it works.
echo.
%PY% dff_login.py
echo.
pause
