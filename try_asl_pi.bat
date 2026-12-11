@echo off
setlocal
cd /d "%~dp0"

set /p "PI_STREAM_URL=Enter the Raspberry Pi MJPEG URL: "

if "%PI_STREAM_URL%"=="" (
  echo A Raspberry Pi stream URL is required.
  pause
  exit /b 1
)

for /f %%P in ('powershell -NoProfile -Command "(Get-NetTCPConnection -LocalPort 5002 -State Listen -ErrorAction SilentlyContinue | Measure-Object).Count"') do set "PORT_5002_LISTENERS=%%P"
if not "%PORT_5002_LISTENERS%"=="0" (
  echo Port 5002 is already in use. Stop the existing ASL server with Ctrl+C, then try again.
  pause
  exit /b 1
)

echo Starting ASL server with the Raspberry Pi camera...
venv\Scripts\python.exe asl\server\asl_server.py --stream "%PI_STREAM_URL%"
pause
