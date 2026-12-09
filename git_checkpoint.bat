@echo off
rem ============================================================================
rem  git_checkpoint.bat  -  save a labelled snapshot ("checkpoint") of your code.
rem
rem  Double-click it after you change something, type one line about what changed.
rem  Run it from a command window as:   git_checkpoint.bat "tightened ownership floor"
rem
rem  First run creates the history. Only code, small configs and small data are saved
rem  (see .gitignore). Nothing is ever deleted or changed in your files.
rem
rem  See your history:      git log --oneline          (in a command window in this folder)
rem  See what changed:      git diff HEAD~1 -- web_app.py
rem  Get an old version of one file back (writes it next to the original, nothing overwritten):
rem        git show <checkpoint id>:web_app.py > web_app_old.py
rem ============================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "GIT="
where git >nul 2>nul && set "GIT=git"
if not defined GIT if exist "%ProgramFiles%\Git\cmd\git.exe" set "GIT=%ProgramFiles%\Git\cmd\git.exe"
if not defined GIT if exist "%ProgramFiles(x86)%\Git\cmd\git.exe" set "GIT=%ProgramFiles(x86)%\Git\cmd\git.exe"
if not defined GIT if exist "%LocalAppData%\Programs\Git\cmd\git.exe" set "GIT=%LocalAppData%\Programs\Git\cmd\git.exe"
if not defined GIT goto :nogit

echo.
echo ================  CHECKPOINT  ================
if exist ".git" goto :haverepo
echo First run: creating the history for this folder...
"%GIT%" init >nul 2>nul
"%GIT%" symbolic-ref HEAD refs/heads/main >nul 2>nul
:haverepo
"%GIT%" config core.autocrlf false
"%GIT%" config user.name >nul 2>nul || "%GIT%" config user.name "NBA DFS"
"%GIT%" config user.email >nul 2>nul || "%GIT%" config user.email "nba-dfs@localhost"

set "MSG=%*"
if not defined MSG set /p "MSG=What did you change? (one short line, Enter = checkpoint): "
if not defined MSG set "MSG=checkpoint"

"%GIT%" add -A
echo.
echo Files in this checkpoint:
"%GIT%" --no-pager diff --cached --stat
echo.
"%GIT%" commit -q -m "!MSG!"
echo.
echo Latest checkpoints:
"%GIT%" --no-pager log --oneline -8
echo.
pause
exit /b 0

:nogit
echo.
echo Git is not installed on this PC yet (free, one-time install).
where winget >nul 2>nul
if errorlevel 1 goto :manual
choice /m "Install Git now with winget"
if errorlevel 2 goto :manual
winget install --id Git.Git -e --source winget
echo.
echo When the install finishes, double-click git_checkpoint.bat again.
pause
exit /b 0
:manual
echo Download "Git for Windows" from https://git-scm.com/download/win , install it with the default
echo options, then double-click git_checkpoint.bat again.
pause
exit /b 1
