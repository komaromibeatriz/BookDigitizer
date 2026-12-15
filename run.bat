@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Creating Python environment...
  py -3.12 -m venv .venv
  if errorlevel 1 py -3.11 -m venv .venv
  if errorlevel 1 goto failed
  echo Installing project libraries. This may take a few minutes...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  if errorlevel 1 goto failed
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto failed
)

".venv\Scripts\python.exe" main.py --no-preview %*
if errorlevel 1 goto failed
echo.
echo Finished. Open output\book.pdf
pause
exit /b 0

:failed
echo.
echo The project could not start. Check that Python, Tesseract OCR, and the video are installed.
pause
exit /b 1
