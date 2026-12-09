@echo off
rem Reopen what free_memory.bat closed.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0restore_memory.ps1" %*
