#!/usr/bin/env bash
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
python -c "import fastapi, uvicorn, faster_whisper" 2>/dev/null || pip install -r requirements.txt
python server.py
