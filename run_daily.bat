@echo off
cd /d %~dp0
call venv\Scripts\activate.bat
python daily_update.py >> data\daily_log.txt 2>&1
