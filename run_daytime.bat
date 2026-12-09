@echo off
REM Overnight backtest queue (about 4.5 hours, for daytime). Resumable: close the window to stop, run again to continue.
REM Stop early and cleanly: create an empty file experiments\out\overnight\STOP
REM Progress: experiments\out\overnight\overnight.log   Results: experiments\out\overnight\report.txt (rewritten after every run)
cd /d "%~dp0"
call .venv-gpu\Scripts\activate.bat
set FIELD_ENGINE=learner
if not exist experiments\out\overnight mkdir experiments\out\overnight
python experiments\overnight_suite.py run --hours 4.5 %* >> experiments\out\overnight\console.log 2>&1
python experiments\overnight_suite.py report
pause
