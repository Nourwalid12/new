@echo off
REM Restarts ONLY the Flask app (portal-only mode). The Cloudflare tunnel and the friends link stay the same.
cd /d "%~dp0"
set PORTAL_ONLY=1
taskkill /F /IM python.exe /T >nul 2>&1
timeout /t 2 >nul
start "sign-app (portal only)" cmd /k python app.py
exit
