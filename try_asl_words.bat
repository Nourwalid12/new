@echo off
cd /d "%~dp0"
echo Starting the ASL words test page (Transformer model)...
start "" http://127.0.0.1:5001
python asl\tools\asl_test_web.py
pause
