@echo off
chcp 65001 >nul 2>&1
cd /d C:\maj_proj
echo P3 Training started at %date% %time% > training_status.txt
echo RUNNING >> training_status.txt
C:\maj_proj\.venv\Scripts\python.exe train_p3.py > training_output.txt 2>&1
echo P3 Training finished at %date% %time% >> training_status.txt
echo DONE >> training_status.txt
echo Exit code: %errorlevel% >> training_status.txt
