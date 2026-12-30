@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Ilk kurulum: Python 3.12 ve internet gerekli.
    py -3.12 -m venv .venv
    if errorlevel 1 goto error
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto error
)
".venv\Scripts\python.exe" -X utf8 main.py
if errorlevel 1 goto error
exit /b 0
:error
echo Uygulama baslatilamadi. README.md dosyasina bak.
pause
exit /b 1
