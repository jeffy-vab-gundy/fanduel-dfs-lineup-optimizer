@echo off
setlocal
cd /d "%~dp0"
title Import contest results
set PY=python
if exist ".venv-gpu\Scripts\python.exe" set PY=.venv-gpu\Scripts\python.exe
if not exist "results_inbox" mkdir "results_inbox"
echo.
echo  IMPORT CONTEST RESULTS
echo  ----------------------
echo  Put the FanDuel contest results CSV file(s) in the  results_inbox  folder (any file name),
echo  then run this. Or drag the files onto this .bat.
echo  Each file is filed into slate_archive as results.csv and the ownership, projection and
echo  field models are updated. Nothing is deleted; originals move to results_inbox\done.
echo.
%PY% import_results_all.py %*
echo.
echo  IN-HOUSE PROJECTIONS FOR THE NEW SLATE(S) - GB24+DIS needs them before round 7 (12/7, owner OK)
python experiments\standalone_proj.py --missing
echo.
echo  UPDATING THE BACKTEST TABLE (Top Lineups tab)
echo  ---------------------------------------------
echo  12/1: round 7 only - every setup on the newly imported slate(s), 5 seeds
echo  (picking seeds 101/202/303, held-out seeds 404/505). About 25-30 minutes per new slate.
echo  Do not start a build until this finishes. Close this window to skip it.
echo.
set OUT_SUFFIX=
set CFG_KEEP=
set ENGINE=
set OWN_TILT=
set FIELD_ENGINE=learner
set OPENBLAS_NUM_THREADS=4
for %%S in (101 202 303 404 505) do (
  echo  round 7 seed %%S ...
  if not exist "experiments\out\rules_backtest7_seed%%S" mkdir "experiments\out\rules_backtest7_seed%%S"
  %PY% experiments\rules_backtest.py run --round 7 --seed %%S >> "experiments\out\rules_backtest7_seed%%S\console.log" 2>&1
)
%PY% experiments\backtest_summary.py
echo.
echo  GAP vs THE FIELD (now with the new slate's G replays)
echo  -----------------------------------------------------
%PY% experiments\gap_tracker.py
echo.
pause
