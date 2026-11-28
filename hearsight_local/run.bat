@echo off
cd /d "%~dp0"
if not exist .venv (
  echo Membuat environment Python...
  python -m venv .venv || (echo Python belum terpasang. Pasang Python 3.10-3.12 dulu. & pause & exit /b 1)
)
call .venv\Scripts\activate
python -c "import fastapi, uvicorn, faster_whisper" 2>nul || (
  echo Memasang dependensi (pertama kali saja)...
  pip install -r requirements.txt || (echo Gagal memasang dependensi. & pause & exit /b 1)
)
python server.py
pause
