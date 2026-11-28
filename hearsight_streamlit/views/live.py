import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from hearsight import data, engine, text
from hearsight.mic import MicSession
from hearsight.theme import (C, callout, caption_html, diff_legend, footer, kpi, kpi_row, section, show,
                             stretch, style, tags, _h)

st.markdown(_h('<div class="hs-eyebrow">Live demo</div><h1 class="hs-title" style="font-size:44px">Caption real-time</h1>'
               '<div class="hs-sub">Bicara ke mikrofon dan lihat caption muncul <b>langsung</b>, atau proses rekaman/berkas audio. '
               'Audio diumpan <b>chunk demi chunk</b> ke engine streaming yang sama dengan evaluasi di notebook.</div>'), unsafe_allow_html=True)

try:
    from streamlit_webrtc import WebRtcMode, webrtc_streamer
    HAS_WEBRTC = True
except Exception:  # noqa: BLE001
    HAS_WEBRTC = False

if not engine.has_faster_whisper():
    st.markdown(callout("<b>faster-whisper belum terpasang.</b> Jalankan <code>pip install faster-whisper</code> lalu muat ulang halaman. "
                        "Sementara itu, hasil eksperimen tetap bisa dijelajahi di halaman <b>Eksperimen</b> dan <b>Analisis Error</b>.", "amber"),
                unsafe_allow_html=True)
    st.write("")


@st.cache_resource(show_spinner=False)
def get_model(path: str, device: str):
    return engine.load_model(path, device)


# ------------------------------------------------------------------ pengaturan
ft = data.finetuned_dir()
options = {"Pretrained · Whisper small": "small"}
if ft:
    options[f"Fine-tuned · {ft.name}"] = str(ft)
options["Path kustom…"] = "custom"

with st.container(border=True):
    c1, c2, c3 = st.columns([1.4, 1, 1])
    model_label = c1.selectbox("Model", list(options), index=len(options) - 2 if ft else 0)
    chunk_s = c2.select_slider("Ukuran chunk (detik)", options=[0.5, 1.0, 2.0], value=1.0)
    device = c3.selectbox("Perangkat", ["auto", "cuda", "cpu"], help="auto = GPU bila tersedia, otomatis jatuh ke CPU.")
    model_path = options[model_label]
    if model_path == "custom":
        model_path = st.text_input("Folder model CTranslate2 / nama model", value="models/ct2-small-id")
    elif not ft:
        st.caption("💡 Salin folder model hasil fine-tuning (mis. `ct2-small-id`) ke folder `models/` agar muncul sebagai pilihan.")
    with st.expander("Pengaturan lanjutan engine"):
        a, b, d, e = st.columns(4)
        silence = a.number_input("Ambang hening (RMS)", 0.001, 0.1, engine.SILENCE_RMS, 0.001, format="%.3f")
        min_commit = b.number_input("Min. commit (detik)", 1.0, 20.0, engine.MIN_COMMIT_SEC, 0.5)
        max_buf = d.number_input("Maks. buffer (detik)", 5.0, 40.0, engine.MAX_BUFFER_SEC, 1.0)
        pacing = e.radio("Kecepatan simulasi", ["Secepat mungkin", "Waktu nyata"],
                         help="Hanya untuk tab rekaman/unggah. 'Waktu nyata' menunggu sepanjang durasi chunk.")
        use_stun = st.checkbox("Pakai server STUN (hanya jika mikrofon diakses dari perangkat/jaringan lain)", value=False,
                               help="Di komputer yang sama dengan server, biarkan mati: koneksi WebRTC tetap lokal.")

# ------------------------------------------------------------------ model
model = dev_used = compute = None
if engine.has_faster_whisper():
    try:
        with st.spinner("Memuat model… (pertama kali bisa beberapa saat)"):
            model, dev_used, compute = get_model(model_path, device)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Tidak bisa memuat model: {exc}")

if "mic" not in st.session_state:
    st.session_state["mic"] = MicSession()
mic: MicSession = st.session_state["mic"]

# ------------------------------------------------------------------ input audio
section("1 · Sumber audio")
tab_live, tab_rec, tab_up = st.tabs(["🔴  Mikrofon langsung", "🎙️  Rekam lalu proses", "⬆️  Unggah berkas"])
audio_bytes, source_name = None, ""
ctx = None
with tab_live:
    if not HAS_WEBRTC:
        st.info("Streaming mikrofon langsung butuh paket `streamlit-webrtc`. Jalankan `pip install streamlit-webrtc`, "
                "lalu muat ulang. Tab lain tetap bisa dipakai.")
    elif model is None:
        st.info("Model belum siap, jadi mikrofon belum bisa dipakai. Periksa pesan di atas.")
    else:
        st.caption("Klik **START**, izinkan akses mikrofon di browser, lalu mulai berbicara. Klik **STOP** untuk mengakhiri sesi. "
                   "Mikrofon hanya bisa dipakai lewat `localhost` atau HTTPS.")

        async def on_audio(frames):
            mic.push(frames)          # hanya meneruskan audio; inferensi berjalan di thread terpisah
            return frames

        ctx = webrtc_streamer(
            key=f"hearsight-mic-{'stun' if use_stun else 'local'}",
            mode=WebRtcMode.SENDONLY,
            queued_audio_frames_callback=on_audio,
            media_stream_constraints={"video": False, "audio": True},
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}] if use_stun else []},
            audio_receiver_size=1024,
            async_processing=True,
        )
with tab_rec:
    if hasattr(st, "audio_input"):
        rec = st.audio_input("Klik untuk merekam, klik lagi untuk berhenti", label_visibility="collapsed")
        if rec is not None:
            audio_bytes, source_name = rec.getvalue(), "rekaman mikrofon"
    else:
        st.info("Versi Streamlit ini belum punya perekam bawaan (`st.audio_input`). Perbarui Streamlit atau gunakan tab Unggah.")
with tab_up:
    up = st.file_uploader("Berkas audio", type=["wav", "mp3", "flac", "ogg", "m4a", "mp4"], label_visibility="collapsed")
    if up is not None:
        audio_bytes, source_name = up.getvalue(), up.name
        st.audio(audio_bytes)

# ------------------------------------------------------------------ jalankan
section("2 · Caption")
run = st.button("▶  Proses rekaman/berkas (tab 2 atau 3)", disabled=audio_bytes is None or model is None)
if audio_bytes is None and ctx is None:
    st.caption("Pilih atau rekam audio terlebih dahulu.")

caption_ph, status_ph, prog_ph, wave_ph = st.empty(), st.empty(), st.empty(), st.empty()


def envelope(audio, bins=900):
    n = max(len(audio) // bins, 1)
    trimmed = audio[: n * bins] if len(audio) >= n * bins else np.pad(audio, (0, n * bins - len(audio)))
    blocks = trimmed.reshape(bins, n)
    t = np.linspace(0, len(audio) / engine.SAMPLE_RATE, bins)
    return t, blocks.max(axis=1), blocks.min(axis=1)


def wave_fig(env, upto=0.0, height=170):
    t, hi, lo = env
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=hi, mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=t, y=lo, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(129,140,248,.55)", hoverinfo="skip", showlegend=False))
    if upto > 0:
        fig.add_vrect(x0=0, x1=upto, fillcolor="rgba(56,189,248,.28)", line=dict(color="#38bdf8", width=2))
    fig.update_xaxes(title="detik", range=[0, t[-1]])
    fig.update_yaxes(visible=False)
    return style(fig, height).update_layout(margin=dict(l=0, r=0, t=6, b=0))


if run and audio_bytes:
    try:
        audio = engine.load_audio(audio_bytes)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Tidak bisa memulai: {exc}")
        st.stop()

    asr = engine.StreamingASR(model, silence_rms=silence, min_commit_sec=min_commit, max_buffer_sec=max_buf)
    res = engine.StreamResult(audio_sec=len(audio) / engine.SAMPLE_RATE, onset=engine.speech_onset(audio, silence))
    env, total = envelope(audio), len(audio) / engine.SAMPLE_RATE
    prog = prog_ph.progress(0.0)
    commits = []
    prev_len = 0
    for s in engine.stream(asr, audio, chunk_s, realtime=pacing == "Waktu nyata"):
        res.steps.append(s)
        if len(s["committed"]) != prev_len:
            commits.append(s["t"])
            prev_len = len(s["committed"])
        caption_ph.markdown(caption_html(s["committed"], s["partial"], "Mendengarkan…"), unsafe_allow_html=True)
        status_ph.markdown(tags(f"Status: {'Mendengarkan' if s['t'] < total else 'Selesai'}",
                                f"Latensi: {s['infer']:.2f} s", f"Audio: {s['t']:.1f}/{total:.1f} s",
                                f"Buffer: {s['buffer']:.1f} s"), unsafe_allow_html=True)
        prog.progress(min(s["t"] / total, 1.0))
        wave_ph.plotly_chart(wave_fig(env, s["t"]), key=f"wf{s['i']}", config={"displayModeBar": False}, **stretch())
    prog_ph.empty()
    res.text = asr.full_text()
    st.session_state["live"] = dict(res=res, commits=commits, chunk=chunk_s, source=source_name,
                                    model=model_label, device=f"{dev_used} · {compute}")
    status_ph.empty()
    wave_ph.empty()

# ------------------------------------------------------------------ mikrofon langsung
def live_view(snap, status):
    caption_ph.markdown(caption_html(snap["committed"], snap["partial"], status), unsafe_allow_html=True)
    last = snap["steps"][-1] if snap["steps"] else None
    status_ph.markdown(tags(f"Status: {status}",
                            "Latensi: " + ("-" if last is None else f"{last['latency']:.2f} s"),
                            f"Audio: {snap['audio_sec']:.1f} s",
                            f"Antrean: {snap['backlog_sec']:.1f} s"), unsafe_allow_html=True)


if ctx is not None:
    if ctx.state.playing and not mic.active:
        mic.begin(engine.StreamingASR(model, silence_rms=silence, min_commit_sec=min_commit, max_buffer_sec=max_buf), chunk_s)
        st.session_state.pop("live", None)           # sesi baru: buang ringkasan lama
        st.session_state["live_meta"] = dict(chunk=chunk_s, model=model_label, device=f"{dev_used} · {compute}")
    while ctx.state.playing and mic.active:
        live_view(mic.snapshot(), "Mendengarkan")
        time.sleep(0.25)
    if mic.active:                                    # STOP ditekan: selesaikan sisa audio, simpan hasil
        snap = mic.end()
        if snap["steps"]:
            meta = st.session_state.get("live_meta", {})
            res = engine.StreamResult(steps=snap["steps"], text=snap["text"], audio_sec=snap["audio_sec"], onset=snap["onset"])
            commits = [cur["t"] for prev, cur in zip([dict(committed="")] + snap["steps"], snap["steps"])
                       if len(cur["committed"]) != len(prev["committed"])]
            st.session_state["live"] = dict(res=res, commits=commits, chunk=meta.get("chunk", chunk_s), source="mikrofon (langsung)",
                                            model=meta.get("model", model_label), device=meta.get("device", ""))
            status_ph.empty()

# ------------------------------------------------------------------ hasil
live = st.session_state.get("live")
if live:
    res: engine.StreamResult = live["res"]
    caption_ph.markdown(caption_html(res.text, "", "—"), unsafe_allow_html=True)
    steps = pd.DataFrame(res.steps)
    lag_pct = 100 * steps["lag"].mean() if len(steps) else 0.0
    fw = res.first_word_latency

    section("3 · Ringkasan sesi", f"{live['source'] or 'audio'} · {live['model']} · {live['device']} · chunk {live['chunk']} s")
    kpi_row([
        kpi("Durasi audio", f"{res.audio_sec:.1f}", "detik", tone="neutral", sub=f"{len(steps)} pembaruan caption"),
        kpi("Real-Time Factor", f"{res.rtf:.2f}", "×", "real-time ✓" if res.rtf < 1 else "terlalu lambat", tone="good" if res.rtf < 1 else "bad",
            sub="Total inferensi ÷ durasi audio"),
        kpi("Latensi per update", f"{steps['infer'].mean():.2f}", "detik", f"p95 {steps['infer'].quantile(.95):.2f} s", tone="neutral"),
        kpi("Latensi kata pertama", "—" if fw is None else f"{fw:.2f}", "detik", f"lag {lag_pct:.0f}%", tone="good" if lag_pct < 5 else "bad",
            sub="Lag = update yang lebih lama dari chunk"),
    ])

    fig = go.Figure(go.Bar(x=steps["t"], y=steps["infer"], marker_color=[C["rose"] if l else C["fine"] for l in steps["lag"]],
                           hovertemplate="audio %{x:.1f}s<br>inferensi %{y:.3f}s<extra></extra>"))
    fig.add_hline(y=live["chunk"], line=dict(color=C["amber"], dash="dash"), annotation_text=f"batas chunk {live['chunk']} s",
                  annotation_font_color=C["amber"])
    for c in live["commits"]:
        fig.add_vline(x=c, line=dict(color=C["green"], width=1, dash="dot"))
    fig.update_xaxes(title="posisi audio (detik) · garis hijau = teks dikunci (commit)")
    fig.update_yaxes(title="waktu inferensi (s)")
    show(style(fig, 300, "Latensi setiap pembaruan caption"), key="lat")

    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("##### Transkrip")
        final = st.text_area("Hasil (bisa disunting)", res.text, height=140, label_visibility="collapsed")
        d1, d2 = st.columns(2)
        d1.download_button("⬇  Unduh transkrip (.txt)", final, "hearsight_transkrip.txt", "text/plain")
        d2.download_button("⬇  Unduh log latensi (.csv)", steps.to_csv(index=False), "hearsight_langkah.csv", "text/csv")
    with right:
        st.markdown("##### Cek akurasi (opsional)")
        ref = st.text_area("Transkrip referensi", placeholder="Tempel teks yang seharusnya diucapkan…", height=140, label_visibility="collapsed")
    if ref.strip():
        w, c_ = text.wer(ref, final), text.cer(ref, final)
        k1, k2 = st.columns(2)
        k1.markdown(kpi("WER", f"{w:.1f}", "%", tone="good" if w < 25 else "bad"), unsafe_allow_html=True)
        k2.markdown(kpi("CER", f"{c_:.1f}", "%", tone="good" if c_ < 15 else "bad"), unsafe_allow_html=True)
        st.markdown(text.diff_html(ref, final) + diff_legend(), unsafe_allow_html=True)
footer()
