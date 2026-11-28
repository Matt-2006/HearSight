import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from hearsight import data, text
from hearsight.theme import C, MODEL_COLOR, callout, footer, image, kpi, kpi_row, section, show, style, _h

st.markdown(_h('<div class="hs-eyebrow">Data & training</div><h1 class="hs-title" style="font-size:44px">Dari FLEURS ke model lokal</h1>'
               '<div class="hs-sub">Fine-tuning <b>openai/whisper-small</b> pada Google FLEURS (id_id), dievaluasi dengan noise DEMAND, '
               'lalu dikonversi ke CTranslate2 agar berjalan cepat di faster-whisper.</div>'), unsafe_allow_html=True)

eda = data.eda_summary().set_index("split")
off_pre, off_fine = data.offline_wer()

section("Dataset")
kpi_row([
    kpi("Data latih", f"{eda.loc['train', 'hours']:.1f}", "jam", tone="neutral", sub=f"{int(eda.loc['train', 'utterances']):,} ujaran · kosakata {int(eda.loc['train', 'vocab_size']):,}"),
    kpi("Data dev", f"{eda.loc['dev', 'hours']:.2f}", "jam", tone="neutral", sub=f"{int(eda.loc['dev', 'utterances'])} ujaran · OOV {eda.loc['dev', 'oov_vs_train_%']:.1f}%"),
    kpi("Data test", f"{eda.loc['test', 'hours']:.2f}", "jam", tone="neutral", sub=f"{int(eda.loc['test', 'utterances'])} ujaran · OOV {eda.loc['test', 'oov_vs_train_%']:.1f}%"),
    kpi("Rata-rata ujaran", f"{eda.loc['train', 'mean_duration_s']:.1f}", "detik", tone="neutral", sub=f"{eda.loc['train', 'mean_words']:.1f} kata · {eda.loc['train', 'mean_words_per_sec']:.2f} kata/detik"),
])
st.write("")
fig = make_subplots(rows=1, cols=3, subplot_titles=("Jumlah ujaran", "Total durasi (jam)", "Kata test di luar kosakata latih (%)"))
splits = ["train", "dev", "test"]
colors = [C["fine"], C["indigo"], C["green"]]
for j, col in enumerate(("utterances", "hours", "oov_vs_train_%"), 1):
    fig.add_trace(go.Bar(x=splits, y=eda.loc[splits, col], marker_color=colors, marker_cornerradius=8, showlegend=False,
                         text=eda.loc[splits, col].round(2), textposition="outside"), row=1, col=j)
show(style(fig, 320), key="eda")
st.markdown(callout(f"Sekitar <b>{eda.loc['test', 'oov_vs_train_%']:.0f}%</b> kata di data test tidak pernah muncul di data latih (OOV). "
                    "Itu wajar untuk FLEURS yang kalimatnya beragam topik, dan menjelaskan mengapa nama/istilah asing tetap sering salah ditranskripsi.", "amber"), unsafe_allow_html=True)

section("Eksplorasi data (EDA)")
tabs = st.tabs(["Durasi & kecepatan", "Kata teratas", "Waveform & spektrogram", "Level energi (RMS)"])
for tab, f, cap in zip(tabs, ["eda_duration_length_speed.png", "eda_top_words.png", "eda_sample_audio.png", "eda_rms.png"],
                       ["Distribusi durasi audio, panjang kalimat, dan kecepatan bicara pada data latih.",
                        "20 kata paling sering di data latih.",
                        "Contoh satu ujaran: waveform dan spektrogram.",
                        "Level energi audio dibanding ambang hening engine (SILENCE_RMS)."]):
    with tab:
        image(data.RES / "eda" / f, cap)

section("Fine-tuning", "Konfigurasi yang dipakai di notebook (T4 16 GB).")
cfg = [("Model dasar", "whisper-small"), ("Epoch", "3"), ("Batch efektif", "8 × 2 akumulasi"), ("Learning rate", "1e-5"),
       ("Label", "transkrip asli (huruf besar + tanda baca)"), ("Konversi", "CTranslate2 · float16")]
cards = "".join(f'<div class="hs-card" style="padding:16px 18px"><div class="hs-kpi-label">{k}</div><div style="font-size:18px;font-weight:700;margin-top:6px">{v}</div></div>' for k, v in cfg)
st.markdown(_h(f'<div style="display:grid;grid-template-columns:repeat(6,1fr);gap:12px">{cards}</div>'), unsafe_allow_html=True)
st.write("")
l, r = st.columns([1.6, 1])
with l:
    image(data.RES / "training_curves.png", "Kiri: train/dev loss. Kanan: WER di data dev per epoch.")
with r:
    fig = go.Figure(go.Bar(x=["Pretrained", "Fine-tuned"], y=[off_pre, off_fine], marker_color=[MODEL_COLOR["pretrained"], MODEL_COLOR["finetuned"]],
                           marker_cornerradius=10, text=[f"{off_pre:.2f}%", f"{off_fine:.2f}%"], textposition="outside"))
    fig.update_yaxes(title="WER test offline (%)", rangemode="tozero")
    show(style(fig, 300, "WER offline sebelum vs sesudah"), key="offline")
st.markdown(callout("<b>Membaca kurvanya.</b> Train loss turun terus, sedangkan dev loss relatif datar sejak epoch pertama, dan WER dev terbaik "
                    "dicapai pada epoch 2 lalu naik tipis di epoch 3 — tanda bahwa tambahan epoch memberi keuntungan kecil dan mulai condong ke overfitting."), unsafe_allow_html=True)

section("Contoh perbaikan", "Kalimat test yang diperbaiki (atau tidak) oleh fine-tuning — evaluasi offline pada subset 200 ujaran.")
ex = data.finetune_examples().copy()
ex["w_pre"] = [text.wer(a, b) for a, b in zip(ex["reference"], ex["pretrained"])]
ex["w_fine"] = [text.wer(a, b) for a, b in zip(ex["reference"], ex["fine_tuned"])]
ex["gain"] = ex["w_pre"] - ex["w_fine"]
ex = ex.sort_values("gain", ascending=False).reset_index(drop=True)
i = st.select_slider("Contoh (urut dari perbaikan terbesar)", options=list(range(len(ex))), value=0, format_func=lambda k: f"#{k + 1}")
row = ex.loc[i]
st.markdown(f'<div class="hs-card"><div class="hs-label" style="color:{C["green"]}">Acuan</div><div class="hs-diff" style="font-size:17px">{text.normalize(row["reference"])}</div></div>', unsafe_allow_html=True)
st.write("")
a, b = st.columns(2)
for col, m, k, w in ((a, "pretrained", "pretrained", "w_pre"), (b, "finetuned", "fine_tuned", "w_fine")):
    col.markdown(f'<div class="hs-card"><div class="hs-label" style="color:{MODEL_COLOR[m]}">{"Pretrained" if m == "pretrained" else "Fine-tuned"} · WER {row[w]:.0f}%</div>'
                 f'{text.diff_html(row["reference"], row[k])}</div>', unsafe_allow_html=True)
footer()
