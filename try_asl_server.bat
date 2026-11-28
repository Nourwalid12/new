@echo off
cd /d "%~dp0"
echo Stopping an old ASL server if one is still running on port 5002...
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 5002 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }"
echo Starting the ASL server (words + letters)...  close this window to stop.
echo The test page opens by itself when the models are loaded (10-20 seconds).
python asl\server\asl_server.py --save-debug
pause
