@echo off
rem Close background apps to free RAM. Right-click > Run as administrator to also stop MySQL.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0free_memory.ps1" %*
