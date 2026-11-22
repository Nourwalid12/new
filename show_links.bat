@echo off
REM Shows the current public recording links (read from tunnel.log).
cd /d "%~dp0"
powershell -NoProfile -Command "$m = Select-String -Path tunnel.log -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' -AllMatches | ForEach-Object { $_.Matches } | Select-Object -Last 1; if (-not $m) { Write-Host 'No link yet - run run_portal_public.bat first and wait 20 seconds.'; exit }; $u = $m.Value; Write-Host ''; Write-Host ('Round 3 (words):   ' + $u + '/portal/r/Su3yjyZC'); Write-Host ('Round 4 (letters): ' + $u + '/portal/r/3NPLsUpP'); Write-Host ''; Set-Clipboard ($u + '/portal/r/3NPLsUpP'); Write-Host 'The round 4 link is copied - paste it in WhatsApp with Ctrl+V'"
echo.
pause
