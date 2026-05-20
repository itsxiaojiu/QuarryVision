@echo off
chcp 65001 >nul
cd /d "%~dp0"
cloudflared tunnel --url http://localhost:8000
pause
