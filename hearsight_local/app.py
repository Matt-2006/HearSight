"""HearSight: caption real-time Bahasa Indonesia dari mikrofon.

Jalankan:  streamlit run app.py   (lalu buka http://localhost:8501)
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402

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

# Hasil eksperimen streaming (model fine-tuned, GTX 1660 SUPER, 200 ujaran uji FLEURS id_id).
# Dipakai untuk keterangan di Pengaturan; angka sama dengan slide Technical Experiment dan notebook.
EXPERIMENT = {
    0.5: dict(wer=24.78, rtf=1.80, lag=84.1, note="tidak real-time di GPU ini"),
    1.0: dict(wer=24.02, rtf=0.95, lag=56.0, note="pas-pasan, sering tertinggal"),
    2.0: dict(wer=24.60, rtf=0.51, lag=0.5, note="disarankan"),
}
DEFAULT_CHUNK = 2.0

INDICATOR_CSS_RAW = """
.hs-ind { display:flex; align-items:center; gap:12px; font-size:14px; color:#94a3b8; min-height:44px; }
.hs-ind .bars { display:flex; align-items:center; gap:4px; height:40px; }
.hs-ind .bars i { width:5px; border-radius:3px; background:#475569; transition:height .2s ease; }
.hs-ind.hearing { color:#86efac; } .hs-ind.hearing .bars i { background:#4ade80; }
.hs-ind.quiet { color:#cbd5e1; } .hs-ind.quiet .bars i { background:#64748b; }
.hs-ind.connecting { color:#fcd34d; } .hs-ind.connecting .bars i { background:#fbbf24; animation:hs-pulse 1s ease-in-out infinite; }
.hs-ind.connecting .bars i:nth-child(2){animation-delay:.1s} .hs-ind.connecting .bars i:nth-child(3){animation-delay:.2s}
.hs-ind.connecting .bars i:nth-child(4){animation-delay:.3s} .hs-ind.connecting .bars i:nth-child(5){animation-delay:.4s}
.hs-ind.problem { color:#fda4af; } .hs-ind.problem .bars i { background:#fb7185; }
@keyframes hs-pulse { 0%,100% { height:6px } 50% { height:26px } }
"""

inject_css()
st.markdown(_h('<div class="hs-eyebrow">HearSight</div><h1 class="hs-title" style="font-size:40px">Caption real-time</h1>'
               '<div class="hs-sub">Klik START lalu bicara. Teks <span style="color:#7dd3fc">sementara</span> berubah saat kamu berbicara, '
               'lalu menjadi teks <b>final</b> setelah ada jeda. Semua proses berjalan lokal, tanpa API eksternal.</div>'),
            unsafe_allow_html=True)


def find_finetuned():
    """Cari model CTranslate2 hasil fine-tuning: models/<nama>/ atau hasil notebook (hearsight_outputs/models/ct2-small-id)."""
    cands = sorted(MODELS_DIR.glob("*"))
    for base in (ROOT, ROOT.parent):
        cands.append(base / "hearsight_outputs" / "models" / "ct2-small-id")
    for p in cands:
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
    chunk_s = c2.select_slider("Ukuran chunk (detik)", options=[0.5, 1.0, 2.0], value=DEFAULT_CHUNK,
                               help="Makin kecil makin cepat muncul, tetapi inferensi harus selesai dalam waktu chunk.")
    device = c3.selectbox("Perangkat", ["auto", "cuda", "cpu"], help="auto = GPU bila ada, otomatis pindah ke CPU.")
    ex = EXPERIMENT[chunk_s]
    st.caption(f"Hasil eksperimen (fine-tuned, GTX 1660 SUPER): chunk {chunk_s:g} s → WER {ex['wer']:.2f}%, "
               f"RTF {ex['rtf']:.2f}, langkah terlambat {ex['lag']:.1f}% ({ex['note']}). Pada GPU/CPU lain hasilnya bisa berbeda.")
    if not ft:
        st.caption("Salin folder model hasil fine-tuning (`ct2-small-id`, dari `hearsight_outputs/models/`) ke folder `models/` "
                   "agar pilihan Fine-tuned muncul.")
    use_stun = st.checkbox("Pakai server STUN (disarankan; matikan jika tanpa internet)", value=True,
                           help="Membantu koneksi WebRTC antara browser dan aplikasi. Audio tidak dikirim ke luar komputer.")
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
        key=f"hearsight-mic-{'stun' if use_stun else 'local'}",
        mode=WebRtcMode.SENDONLY,
        queued_audio_frames_callback=on_audio,
        media_stream_constraints={"video": False, "audio": {"autoGainControl": True}},
        # STUN hanya dipakai untuk membantu koneksi browser-server; audio dan model tetap lokal.
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}] if use_stun else []},
        audio_receiver_size=1024,
        async_processing=True,
        video_html_attrs={"style": {"display": "none"}},
    )
    indicator_ph = st.empty()
    # Tampilan tombol bawaan streamlit-webrtc dirapikan lewat skrip kecil (komponennya berada di iframe yang sama origin):
    #  - kotak pratinjau kamera di panel "Select Device" disembunyikan (aplikasi ini hanya memakai mikrofon)
    #  - indikator audio ditampilkan tepat di sebelah tombol START, "Select Device" ada di pojok kanan
    components.html("""<script>
    const CSS = %s;
    const hostDoc = window.parent.document;
    const tick = () => {
      let mirrored = false;
      for (const frame of hostDoc.querySelectorAll("iframe")) {
        let doc; try { doc = frame.contentDocument; } catch (e) { continue; }
        if (!doc || !doc.getElementById("root")) continue;
        if (!doc.getElementById("hs-style")) {
          const st = doc.createElement("style"); st.id = "hs-style"; st.textContent = CSS; doc.head.appendChild(st);
        }
        for (const label of doc.querySelectorAll("label")) {
          if (label.textContent.trim() !== "Audio Input") continue;
          const form = label.closest(".MuiFormControl-root");
          const box = form && form.parentElement && form.parentElement.previousElementSibling;
          if (box) box.style.display = "none";
          if (form && form.parentElement) form.parentElement.style.paddingTop = "24px";
        }
        const pick = [...doc.querySelectorAll("button")].find(b => b.textContent.trim().toLowerCase() === "select device");
        const src = hostDoc.querySelector(".hs-ind-src");
        if (pick && src) {
          let box = doc.getElementById("hs-ind-mirror");
          if (!box) {
            box = doc.createElement("div"); box.id = "hs-ind-mirror";
            box.style.cssText = "margin:0 auto 0 16px;display:flex;align-items:center";
            pick.parentElement.insertBefore(box, pick);
          }
          if (box.innerHTML !== src.innerHTML) box.innerHTML = src.innerHTML;
          mirrored = true;
        }
      }
      let rule = hostDoc.getElementById("hs-hide-src");
      if (mirrored && !rule) {
        rule = hostDoc.createElement("style"); rule.id = "hs-hide-src"; rule.textContent = ".hs-ind-src{display:none}";
        hostDoc.head.appendChild(rule);
      }
    };
    setInterval(tick, 150);
    </script>""" % json.dumps(INDICATOR_CSS_RAW), height=0)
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


BAR_FACTORS = [0.55, 0.85, 1.0, 0.8, 0.6]


def indicator(kind: str, text: str, level: float = 0.0) -> str:
    """Animasi kecil di samping tombol START: batang suara + keterangan apakah audio tertangkap."""
    loud = min(level / 0.08, 1.0)                     # 0.08 RMS ~ bicara normal
    heights = [6 + int(30 * loud * f) if kind == "hearing" else 6 for f in BAR_FACTORS]
    bars = "".join(f'<i style="height:{h}px"></i>' for h in heights)
    return _h(f'<div class="hs-ind-src"><div class="hs-ind {kind}"><div class="bars">{bars}</div><span>{text}</span></div></div>')


st.markdown(f"<style>{INDICATOR_CSS_RAW}</style>", unsafe_allow_html=True)
if ctx is not None:
    indicator_ph.markdown(indicator("idle", "Mikrofon mati. Klik START."), unsafe_allow_html=True)

# ------------------------------------------------------------------ jalankan sesi
if ctx is not None:
    waiting_since = time.perf_counter()
    while ctx.state.signalling or ctx.state.playing:
        if ctx.state.playing and not mic.active:
            mic.begin(engine.StreamingASR(model, silence_rms=silence, min_commit_sec=min_commit, max_buffer_sec=max_buf), chunk_s)
            st.session_state.pop("last", None)       # sesi baru: buang ringkasan lama
            st.session_state["meta"] = dict(chunk=chunk_s, model=model_label, device=f"{dev_used} · {compute}")
            waiting_since = time.perf_counter()
        if not ctx.state.playing:                    # masih menyambung ke browser
            slow = time.perf_counter() - waiting_since > 8
            indicator_ph.markdown(indicator("problem" if slow else "connecting",
                                            "Koneksi lambat. Cek izin mikrofon, firewall, atau aktifkan STUN di Pengaturan." if slow
                                            else "Menghubungkan ke mikrofon…"), unsafe_allow_html=True)
            time.sleep(0.25)
            continue
        snap = mic.snapshot()
        if not snap["receiving"]:
            slow = time.perf_counter() - waiting_since > 5
            indicator_ph.markdown(indicator("problem" if slow else "connecting",
                                            "Belum ada audio masuk. Cek mikrofon yang dipilih di Select Device." if slow
                                            else "Menunggu audio dari mikrofon…"), unsafe_allow_html=True)
        elif snap["level"] >= silence:
            indicator_ph.markdown(indicator("hearing", "Suara tertangkap", snap["level"]), unsafe_allow_html=True)
        else:
            indicator_ph.markdown(indicator("quiet", "Mikrofon aktif, belum ada suara"), unsafe_allow_html=True)
        show_live(snap, "Mendengarkan")
        time.sleep(0.25)
    if ctx is not None:
        indicator_ph.markdown(indicator("idle", "Mikrofon mati. Klik START."), unsafe_allow_html=True)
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
    if res.rtf > 1.0 or lag > 20:
        st.markdown(callout(f"<b>Pemrosesan tidak mengejar audio</b> (RTF {res.rtf:.2f}, lag {lag:.0f}%). "
                            "Pakai chunk 2 detik atau model/perangkat yang lebih cepat. Pada eksperimen, chunk 2 detik "
                            "menurunkan lag ke 0,5% dengan WER yang hampir sama.", "amber"), unsafe_allow_html=True)
    st.download_button("Unduh transkrip (.txt)", res.text, "hearsight_transkrip.txt", "text/plain")
