"""HearSight: caption real-time Bahasa Indonesia dari mikrofon.

Jalankan:  streamlit run app.py   (lalu buka http://localhost:8501)
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="HearSight", page_icon="🎧", layout="centered", initial_sidebar_state="collapsed")

from hearsight import engine  # noqa: E402
from hearsight.mic import MicSession  # noqa: E402
from hearsight.theme import callout, caption_html, inject_css, tags, _h  # noqa: E402

try:
    from streamlit_webrtc import WebRtcMode, webrtc_streamer
    HAS_WEBRTC = True
except Exception:  # noqa: BLE001
    HAS_WEBRTC = False

MODELS_DIR = ROOT / "models"

inject_css()
st.markdown(_h('<div class="hs-eyebrow">HearSight</div><h1 class="hs-title" style="font-size:40px">Caption real-time</h1>'
               '<div class="hs-sub">Klik START lalu bicara. Teks <span style="color:#7dd3fc">sementara</span> berubah saat kamu berbicara, '
               'lalu menjadi teks <b>final</b> setelah ada jeda. Semua proses berjalan lokal, tanpa API eksternal.</div>'),
            unsafe_allow_html=True)


def find_finetuned():
    """Cari model CTranslate2 hasil fine-tuning di folder models/."""
    for p in sorted(MODELS_DIR.glob("*")):
        if p.is_dir() and (p / "model.bin").exists():
            return p
    return None


@st.cache_resource(show_spinner=False)
def get_model(path: str, device: str):
    return engine.load_model(path, device)


# ------------------------------------------------------------------ pengaturan
ft = find_finetuned()
options = {"Pretrained · Whisper small": "small"}
if ft:
    options[f"Fine-tuned · {ft.name}"] = str(ft)

with st.expander("Pengaturan"):
    c1, c2, c3 = st.columns([1.4, 1, 1])
    model_label = c1.selectbox("Model", list(options), index=len(options) - 1)
    chunk_s = c2.select_slider("Ukuran chunk (detik)", options=[0.5, 1.0, 2.0], value=1.0)
    device = c3.selectbox("Perangkat", ["auto", "cuda", "cpu"], help="auto = GPU bila ada, otomatis pindah ke CPU.")
    if not ft:
        st.caption("Salin folder model hasil fine-tuning (`ct2-small-id`) ke folder `models/` agar muncul sebagai pilihan.")
    a, b, d = st.columns(3)
    silence = a.number_input("Ambang hening (RMS)", 0.001, 0.1, engine.SILENCE_RMS, 0.001, format="%.3f")
    min_commit = b.number_input("Min. commit (detik)", 1.0, 20.0, engine.MIN_COMMIT_SEC, 0.5)
    max_buf = d.number_input("Maks. buffer (detik)", 5.0, 40.0, engine.MAX_BUFFER_SEC, 1.0)
model_path = options[model_label]

# ------------------------------------------------------------------ model
model = dev_used = compute = None
if not engine.has_faster_whisper():
    st.markdown(callout("<b>faster-whisper belum terpasang.</b> Jalankan <code>pip install -r requirements.txt</code> lalu muat ulang.",
                        "amber"), unsafe_allow_html=True)
elif not HAS_WEBRTC:
    st.markdown(callout("<b>streamlit-webrtc belum terpasang.</b> Jalankan <code>pip install -r requirements.txt</code> lalu muat ulang.",
                        "amber"), unsafe_allow_html=True)
else:
    try:
        with st.spinner("Memuat model… (pertama kali bisa beberapa saat)"):
            model, dev_used, compute = get_model(model_path, device)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Tidak bisa memuat model: {exc}")

if "mic" not in st.session_state:
    st.session_state["mic"] = MicSession()
mic: MicSession = st.session_state["mic"]

# ------------------------------------------------------------------ mikrofon
ctx = None
if model is not None:
    async def on_audio(frames):
        mic.push(frames)          # hanya meneruskan audio; inferensi berjalan di thread terpisah
        return frames

    ctx = webrtc_streamer(
        key="hearsight-mic",
        mode=WebRtcMode.SENDONLY,
        queued_audio_frames_callback=on_audio,
        media_stream_constraints={"video": False, "audio": True},
        rtc_configuration={"iceServers": []},        # koneksi lokal, tanpa server STUN
        audio_receiver_size=1024,
        async_processing=True,
    )
    st.caption("Izinkan akses mikrofon di browser. Mikrofon hanya bisa dipakai lewat `localhost` atau HTTPS.")

caption_ph, status_ph = st.empty(), st.empty()
caption_ph.markdown(caption_html("", "", "Caption akan muncul di sini."), unsafe_allow_html=True)


def show_live(snap, status):
    caption_ph.markdown(caption_html(snap["committed"], snap["partial"], status), unsafe_allow_html=True)
    last = snap["steps"][-1] if snap["steps"] else None
    status_ph.markdown(tags(f"Status: {status}",
                            "Latensi: " + ("-" if last is None else f"{last['latency']:.2f} s"),
                            f"Audio: {snap['audio_sec']:.1f} s",
                            f"Antrean: {snap['backlog_sec']:.1f} s"), unsafe_allow_html=True)


# ------------------------------------------------------------------ jalankan sesi
if ctx is not None:
    if ctx.state.playing and not mic.active:
        mic.begin(engine.StreamingASR(model, silence_rms=silence, min_commit_sec=min_commit, max_buffer_sec=max_buf), chunk_s)
        st.session_state.pop("last", None)           # sesi baru: buang ringkasan lama
        st.session_state["meta"] = dict(chunk=chunk_s, model=model_label, device=f"{dev_used} · {compute}")
    while ctx.state.playing and mic.active:
        show_live(mic.snapshot(), "Mendengarkan")
        time.sleep(0.25)
    if mic.active:                                    # STOP ditekan: proses sisa audio, simpan hasil
        snap = mic.end()
        if snap["steps"]:
            res = engine.StreamResult(steps=snap["steps"], text=snap["text"], audio_sec=snap["audio_sec"], onset=snap["onset"])
            st.session_state["last"] = dict(res=res, meta=st.session_state.get("meta", {}))

# ------------------------------------------------------------------ ringkasan sesi terakhir
last = st.session_state.get("last")
if last:
    res = last["res"]
    meta = last["meta"]
    caption_ph.markdown(caption_html(res.text, "", "—"), unsafe_allow_html=True)
    infer = [s["infer"] for s in res.steps]
    lag = 100 * sum(s["lag"] for s in res.steps) / len(res.steps)
    fw = res.first_word_latency
    status_ph.markdown(tags(f"{meta.get('model', '')} · {meta.get('device', '')} · chunk {meta.get('chunk', '')} s",
                            f"Durasi: {res.audio_sec:.1f} s",
                            f"RTF: {res.rtf:.2f}",
                            f"Latensi/update: {sum(infer) / len(infer):.2f} s",
                            f"Kata pertama: {'-' if fw is None else f'{fw:.2f} s'}",
                            f"Lag: {lag:.0f}%"), unsafe_allow_html=True)
    st.download_button("Unduh transkrip (.txt)", res.text, "hearsight_transkrip.txt", "text/plain")
