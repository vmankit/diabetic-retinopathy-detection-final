@echo off
chcp 65001 >nul 2>&1
cd /d C:\maj_proj
echo TTA started at %date% %time% > tta_status.txt
C:\maj_proj\.venv\Scripts\python.exe -u tta_v2.py > tta_output.txt 2>&1
echo TTA finished at %date% %time% >> tta_status.txt
echo Exit code: %errorlevel% >> tta_status.txt
