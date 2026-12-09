@echo off
setlocal
cd /d "%~dp0"
title DFF-down fallback slate
set PY=python
if exist ".venv-gpu\Scripts\python.exe" set PY=.venv-gpu\Scripts\python.exe
echo.
echo  DFF-DOWN FALLBACK SLATE (contingency only - keep using DFF while it works)
echo  -------------------------------------------------------------------------
echo  Makes tonight's projection file WITHOUT DFF: FanDuel player list + in-house model + props.
echo  First download tonight's FanDuel player list into the uploads folder. Takes under a minute.
echo  Then pick FALLBACK_slate_... in the Build tab's slate dropdown. See docs\DFF_DOWN_RUNBOOK.md.
echo.
%PY% experiments\dff_fallback_slate.py %*
echo.
pause
