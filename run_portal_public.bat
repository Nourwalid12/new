@echo off
REM Starts the app in PORTAL-ONLY mode and opens a free Cloudflare HTTPS tunnel.
REM Close this window to take the portal offline again.
cd /d "%~dp0"
set PORTAL_ONLY=1
taskkill /F /IM cloudflared.exe /T >nul 2>&1
taskkill /F /IM python.exe /T >nul 2>&1
start "sign-app (portal only)" cmd /k python app.py
timeout /t 5 >nul
echo Starting HTTPS tunnel... the new public address is printed below (look for trycloudflare.com)
cloudflared.exe tunnel --protocol http2 --url http://127.0.0.1:5000 --logfile tunnel.log --loglevel info
