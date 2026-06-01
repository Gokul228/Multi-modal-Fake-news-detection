@echo off
cd /d "%~dp0"
where py >nul 2>nul && py -m http.server 8765 --bind 127.0.0.1 && exit /b 0
where python >nul 2>nul && python -m http.server 8765 --bind 127.0.0.1 && exit /b 0
echo No "py" or "python" on PATH. Install Python or fix PATH, then try again.
exit /b 1
