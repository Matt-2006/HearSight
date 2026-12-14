"""HearSight: caption real-time Bahasa Indonesia dari mikrofon, berjalan lokal di laptop.

Jalankan:  python server.py   (otomatis membuka http://localhost:8000)

Browser menangkap suara dari mikrofon, mengubahnya ke 16 kHz mono, dan mengirimnya lewat WebSocket ke server lokal ini.
Server menjalankan Whisper (faster-whisper) dan mengirim caption kembali. Tidak ada API eksternal.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
import webbrowser
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, WebSocket  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from hearsight import engine  # noqa: E402
from hearsight.session import Session  # noqa: E402

MODELS_DIR = ROOT / "models"
WEB_DIR = ROOT / "web"

# Satu profil: parameter sama dengan notebook (commit 6 s, buffer 15 s, greedy). Chunk 2 s dipilih dari hasil eksperimen.
PROFILES = [
    dict(id="recommended", label="Disarankan (hasil eksperimen)", note="chunk 2,0 · commit 6 · buffer 15",
         chunk=2.0, commit=6.0, buffer=15.0, fast=False),
]

# Hasil eksperimen streaming (model fine-tuned, GTX 1660 SUPER, 200 ujaran uji FLEURS id_id); sama dengan slide dan notebook.
EXPERIMENT = {
    "0.5": dict(wer=24.78, rtf=1.80, lag=84.1, note="tidak real-time di GPU ini"),
    "1.0": dict(wer=24.02, rtf=0.95, lag=56.0, note="pas-pasan, sering tertinggal"),
    "2.0": dict(wer=24.60, rtf=0.51, lag=0.5, note="disarankan"),
}
ALLOWED_HOSTS = {"localhost", "127.0.0.1"}

app = FastAPI(title="HearSight")
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

_models: dict[tuple[str, str], tuple] = {}
_models_lock = threading.Lock()


def find_finetuned() -> Path | None:
    """Cari model CTranslate2 hasil fine-tuning: models/<nama>/ atau hasil notebook (hearsight_outputs/models/ct2-small-id)."""
    cands = sorted(MODELS_DIR.glob("*"))
    for base in (ROOT, ROOT.parent):
        cands.append(base / "hearsight_outputs" / "models" / "ct2-small-id")
    for p in cands:
        if p.is_dir() and (p / "model.bin").exists():
            return p
    return None


def model_options() -> list[dict]:
    opts = [dict(label="Pretrained · Whisper small", value="small")]
    ft = find_finetuned()
    if ft:
        opts.append(dict(label=f"Fine-tuned · {ft.name}", value=str(ft)))
    return opts


def get_model(path: str, device: str):
    with _models_lock:
        key = (path, device)
        if key not in _models:
            _models[key] = engine.load_model(path, device)
        return _models[key]


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/config")
def config():
    opts = model_options()
    return dict(
        models=opts,
        default_model=opts[-1]["value"] if find_finetuned() else "small",
        profiles=PROFILES,
        experiment=EXPERIMENT,
        silence=engine.SILENCE_RMS,
        has_asr=engine.has_faster_whisper(),
    )


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    origin = ws.headers.get("origin")                  # tolak halaman web lain yang mencoba memakai mikrofon/model lokal
    if origin and (urlparse(origin).hostname or "") not in ALLOWED_HOSTS:
        await ws.close(code=1008)
        return
    await ws.accept()
    sess: Session | None = None
    sender: asyncio.Task | None = None
    meta: dict = {}

    async def send(obj: dict) -> None:
        await ws.send_text(json.dumps(obj))

    async def push_loop() -> None:
        while True:
            await asyncio.sleep(0.1)
            snap = sess.snapshot()
            await send(dict(type="caption", committed=snap["committed"], partial=snap["partial"],
                            latency=snap["latency"], audio_sec=snap["audio_sec"], backlog=snap["backlog_sec"]))

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                if sess is not None:
                    sess.push_pcm16(msg["bytes"])
                continue
            data = json.loads(msg.get("text") or "{}")

            if data.get("type") == "start":
                if not engine.has_faster_whisper():
                    await send(dict(type="error", message="faster-whisper belum terpasang. Jalankan pip install -r requirements.txt"))
                    continue
                await send(dict(type="status", text="Memuat model… (pertama kali bisa beberapa saat)"))
                try:
                    model, dev, compute = await asyncio.to_thread(get_model, data["model"], data.get("device", "auto"))
                except Exception as exc:  # noqa: BLE001
                    await send(dict(type="error", message=f"Tidak bisa memuat model: {exc}"))
                    continue
                asr = engine.StreamingASR(model, silence_rms=float(data["silence"]), min_commit_sec=float(data["commit"]),
                                          max_buffer_sec=float(data["buffer"]), fast=bool(data.get("fast", False)))
                sess = Session(asr, float(data["chunk"]))
                sess.start()
                meta = dict(model=data.get("model_label", data["model"]), device=f"{dev} · {compute}", chunk=float(data["chunk"]))
                sender = asyncio.create_task(push_loop())
                await send(dict(type="ready", device=meta["device"]))

            elif data.get("type") == "stop" and sess is not None:
                if sender:
                    sender.cancel()
                    sender = None
                snap = await asyncio.to_thread(sess.end)
                summary = dict(type="summary", text=snap["text"], audio_sec=snap["audio_sec"], **meta)
                if snap["steps"]:
                    res = engine.StreamResult(steps=snap["steps"], text=snap["text"], audio_sec=snap["audio_sec"], onset=snap["onset"])
                    infer = [s["infer"] for s in res.steps]
                    summary.update(rtf=res.rtf, infer_mean=sum(infer) / len(infer), first_word=res.first_word_latency,
                                   lag_pct=100 * sum(s["lag"] for s in res.steps) / len(res.steps))
                sess = None
                await send(summary)
    except WebSocketDisconnect:
        pass
    finally:
        if sender:
            sender.cancel()
        if sess is not None:
            await asyncio.to_thread(sess.end, False)


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    url = f"http://localhost:{args.port}"
    print(f"HearSight berjalan di {url}  (Ctrl+C untuk berhenti)")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
