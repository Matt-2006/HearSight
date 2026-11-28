import streamlit as st

from hearsight import data
from hearsight.theme import C, callout, footer, hero, kpi, kpi_row, section, show, stage_html, style, _h
import plotly.graph_objects as go

df = data.summary()
pre, fine = df[df.model == "pretrained"].set_index("condition"), df[df.model == "finetuned"].set_index("condition")
off_pre, off_fine = data.offline_wer()

hero(
    "HearSight",
    "Caption <b>real-time</b> untuk Bahasa Indonesia. Whisper-small yang di-fine-tune pada FLEURS, "
    "dijalankan lokal lewat faster-whisper — tanpa API eksternal.",
    ["• Real-time", "Whisper-small", "faster-whisper · CTranslate2", "FLEURS id_id", "DEMAND noise"],
    "Speech recognition · Bahasa Indonesia",
    stage_html("orang-orang sekarang menulis pesan di layar komputer tidak pernah harus menggunakan rautan"),
)

mean_pre, mean_fine = pre["WER_%"].mean(), fine["WER_%"].mean()
rtf = df["RTF"].mean()
fw = df[df.model == "finetuned"]["first_word_latency_s"].mean()
st.write("")
kpi_row([
    kpi("WER offline (test)", f"{off_fine:.2f}", "%", f"↓ {off_pre - off_fine:.2f} poin  ·  −{(off_pre - off_fine) / off_pre * 100:.0f}% relatif",
        sub=f"Pretrained {off_pre:.2f}% → fine-tuned {off_fine:.2f}%"),
    kpi("WER streaming (rata-rata)", f"{mean_fine:.1f}", "%", f"↓ {mean_pre - mean_fine:.1f} poin vs pretrained",
        sub=f"Rata-rata {len(pre)} kondisi · pretrained {mean_pre:.1f}%"),
    kpi("Real-Time Factor", f"{rtf:.2f}", "×", "< 1 = real-time", tone="good", sub="Rata-rata semua eksperimen (GPU T4)"),
    kpi("Latensi kata pertama", f"{fw:.2f}", "detik", "fine-tuned", tone="neutral", sub="Dari mulai bicara sampai teks muncul"),
])

section("Bagaimana HearSight bekerja", "Pipeline streaming: audio masuk potongan demi potongan, transkrip diperbarui terus-menerus.")
steps = [
    ("Audio masuk", "Mikrofon / berkas dipotong menjadi <i>chunk</i> (0,5 – 2 detik), 16 kHz mono."),
    ("Buffer", "Chunk baru ditambahkan ke buffer audio yang belum final."),
    ("Whisper", "Seluruh buffer ditranskripsi ulang (greedy) → caption <span style='color:#7dd3fc'>sementara</span>."),
    ("Deteksi jeda", "Energi RMS &lt; ambang selama 0,5 detik menandai jeda bicara."),
    ("Commit", "Buffer ≥ 6 detik + jeda (atau &gt; 15 detik) → teks dikunci jadi <b>final</b>."),
]
cards = "".join(f'<div class="hs-card hs-step"><div class="n">{i + 1}</div><h4>{t}</h4><p>{d}</p></div>' for i, (t, d) in enumerate(steps))
st.markdown(_h(f'<div class="hs-flow">{cards}</div>'), unsafe_allow_html=True)

section("Fine-tuning vs pretrained di setiap kondisi", "WER (%) pada 50 ujaran test — makin ke kiri makin baik.")
order = data.COND_ORDER[::-1]
labels = [data.COND_LABEL[c] for c in order]
fig = go.Figure()
for c, l in zip(order, labels):
    fig.add_trace(go.Scatter(x=[fine.loc[c, "WER_%"], pre.loc[c, "WER_%"]], y=[l, l], mode="lines",
                             line=dict(color="rgba(148,163,184,.35)", width=4), showlegend=False, hoverinfo="skip"))
fig.add_trace(go.Scatter(x=pre.loc[order, "WER_%"], y=labels, mode="markers", name="Pretrained",
                         marker=dict(size=14, color=C["pre"], line=dict(color="#0a1020", width=2))))
fig.add_trace(go.Scatter(x=fine.loc[order, "WER_%"], y=labels, mode="markers", name="Fine-tuned",
                         marker=dict(size=14, color=C["fine"], line=dict(color="#0a1020", width=2))))
fig.update_xaxes(title="WER (%)", rangemode="tozero")
show(style(fig, 440))

gain = (pre["WER_%"] - fine["WER_%"]).sort_values(ascending=False)
best, worst = gain.index[0], fine["WER_%"].idxmax()
best_fine = fine["WER_%"].idxmin()
c1, c2, c3 = st.columns(3)
c1.markdown(callout(f"<b>Keuntungan terbesar</b><br>{data.COND_LABEL[best]}: WER turun <b>{gain.iloc[0]:.1f} poin</b> "
                    f"({pre.loc[best, 'WER_%']:.1f}% → {fine.loc[best, 'WER_%']:.1f}%). Fine-tuning paling menolong di audio yang sulit.", "green"), unsafe_allow_html=True)
c2.markdown(callout(f"<b>Hasil terbaik</b><br>{data.COND_LABEL[best_fine]} dengan WER <b>{fine.loc[best_fine, 'WER_%']:.1f}%</b>. "
                    f"Fine-tuned lebih baik di {(gain > 0).sum()} dari {len(gain)} kondisi."), unsafe_allow_html=True)
c3.markdown(callout(f"<b>Kondisi tersulit</b><br>{data.COND_LABEL[worst]} masih menyisakan WER <b>{fine.loc[worst, 'WER_%']:.1f}%</b> "
                    + (" — ucapan cepat (simulasi) menjadi tantangan utama." if data.COND_GROUP[worst] == "Kecepatan" else "."), "amber"), unsafe_allow_html=True)

section("Jelajahi")
cols = st.columns(4)
for col, (path, label, icon, desc) in zip(cols, [
    ("views/live.py", "Live Demo", ":material/mic:", "Rekam atau unggah audio, lihat caption tersusun real-time."),
    ("views/experiments.py", "Eksperimen", ":material/query_stats:", "Kecepatan, noise, ukuran chunk: WER, latensi, RTF."),
    ("views/errors.py", "Analisis Error", ":material/spellcheck:", "Bandingkan kata per kata, pretrained vs fine-tuned."),
    ("views/dataset.py", "Data & Training", ":material/dataset:", "EDA FLEURS, kurva training, contoh perbaikan."),
]):
    with col:
        with st.container(border=True):
            st.page_link(path, label=label, icon=icon)
            st.caption(desc)
footer()
