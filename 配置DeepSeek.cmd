@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -STA -File ".\scripts\configure.ps1"
