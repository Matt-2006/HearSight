import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from hearsight import data, text
from hearsight.theme import (C, MODEL_COLOR, MODEL_LABEL, callout, caption_html, diff_legend, footer, kpi, kpi_row,
                             section, show, style, table, _h)

st.markdown(_h('<div class="hs-eyebrow">Analisis error</div><h1 class="hs-title" style="font-size:44px">Di mana modelnya salah?</h1>'
               '<div class="hs-sub">Bedah kesalahan kata per kata untuk setiap kondisi eksperimen, lalu putar ulang caption '
               'ujaran tertentu untuk melihat bedanya pretrained vs fine-tuned.</div>'), unsafe_allow_html=True)

def fmt(v, unit=""):
    return "—" if pd.isna(v) else f"{v:.2f}{unit}"


cond = st.selectbox("Kondisi eksperimen", data.COND_ORDER, format_func=lambda c: f"{data.COND_LABEL[c]}  ·  {data.COND_GROUP[c]}")
pair = data.paired(cond)
if pair.empty:
    st.warning("Data ujaran untuk kondisi ini tidak ditemukan di folder results/.")
    st.stop()

# --------------------------------------------------------------------------- ringkasan
tot = {m: {k: int(pair[f"{k}_{s}"].sum()) for k in "SDI"} for m, s in (("pretrained", "pre"), ("finetuned", "fine"))}
n_ref = pair["reference"].str.split().str.len().sum()
w_pre, w_fine = 100 * sum(tot["pretrained"].values()) / n_ref, 100 * sum(tot["finetuned"].values()) / n_ref
empty = {m: int((pair[f"hypothesis_{s}"].str.strip() == "").sum()) for m, s in (("pretrained", "pre"), ("finetuned", "fine"))}
kpi_row([
    kpi("WER pretrained", f"{w_pre:.1f}", "%", tone="neutral", sub=f"{sum(tot['pretrained'].values())} kesalahan dari {n_ref} kata"),
    kpi("WER fine-tuned", f"{w_fine:.1f}", "%", f"{w_pre - w_fine:+.1f} poin", tone="good" if w_fine <= w_pre else "bad",
        sub=f"{sum(tot['finetuned'].values())} kesalahan dari {n_ref} kata"),
    kpi("Ujaran fine-tuned lebih baik", f"{(pair['gain'] > 0).sum()}", f"/ {len(pair)}", tone="neutral",
        sub=f"sama: {(pair['gain'] == 0).sum()} · lebih buruk: {(pair['gain'] < 0).sum()}"),
    kpi("Ujaran kosong", f"{empty['finetuned']}", "ujaran", f"pretrained: {empty['pretrained']}", tone="neutral",
        sub="Tidak ada teks sama sekali (semua kata terlewat)"),
])

# --------------------------------------------------------------------------- komposisi & distribusi
left, right = st.columns(2)
with left:
    kinds = [("S", "Substitusi (salah kata)", C["amber"]), ("D", "Deletion (terlewat)", C["pre"]), ("I", "Insertion (tambahan)", C["rose"])]
    fig = go.Figure()
    for k, label, color in kinds:
        fig.add_trace(go.Bar(y=[MODEL_LABEL[m] for m in tot], x=[tot[m][k] for m in tot], name=label, orientation="h", marker_color=color,
                             text=[tot[m][k] for m in tot], textposition="inside", marker_cornerradius=4))
    fig.update_layout(barmode="stack", legend=dict(x=0, xanchor="left", y=-0.32, yanchor="top"), margin=dict(b=90))
    fig.update_xaxes(title="jumlah kesalahan kata")
    show(style(fig, 360, "Komposisi kesalahan"), key="comp")
with right:
    fig = go.Figure()
    for m, s in (("pretrained", "pre"), ("finetuned", "fine")):
        fig.add_trace(go.Box(y=pair[f"wer_{s}"] * 100, name=MODEL_LABEL[m], marker_color=MODEL_COLOR[m], boxpoints="all", jitter=.45,
                             pointpos=0, marker=dict(size=5, opacity=.55), line=dict(width=2)))
    fig.update_yaxes(title="WER per ujaran (%)")
    show(style(fig, 360, "Sebaran WER per ujaran"), key="box")

# --------------------------------------------------------------------------- kata paling sering salah
section("Kesalahan yang paling sering", "Pasangan kata acuan → hasil model pada kondisi ini.")
cols = st.columns(2)
for col, m in zip(cols, ("pretrained", "finetuned")):
    e = data.errors(m, cond)
    sub = e[(e["error_type"] == "Substitution") & (~e["reference_words"].str.contains(" "))]
    top = (sub.assign(pair=sub["reference_words"] + "  →  " + sub["system_words"]).groupby("pair").size()
           .sort_values(ascending=False).head(8).rename("jumlah").reset_index())
    with col:
        st.markdown(f'<div class="hs-label" style="color:{MODEL_COLOR[m]}">{MODEL_LABEL[m]}</div>', unsafe_allow_html=True)
        if top.empty:
            st.caption("Tidak ada substitusi.")
        else:
            table(top, column_config={"pair": "Acuan → hasil", "jumlah": st.column_config.ProgressColumn("Jumlah", min_value=0, max_value=int(top["jumlah"].max()) + 1, format="%d")})

# --------------------------------------------------------------------------- penjelajah ujaran
section("Penjelajah ujaran", "Pilih ujaran, bandingkan kedua model, lalu putar ulang caption-nya.")
sort = st.radio("Urutkan", ["Keuntungan fine-tuning terbesar", "Paling sulit (WER fine-tuned)", "Kerugian fine-tuning terbesar"], horizontal=True)
ordered = {"Keuntungan fine-tuning terbesar": pair.sort_values("gain", ascending=False),
           "Paling sulit (WER fine-tuned)": pair.sort_values("wer_fine", ascending=False),
           "Kerugian fine-tuning terbesar": pair.sort_values("gain")}[sort]
idx = st.selectbox("Ujaran", ordered.index.tolist(), format_func=lambda i: f"#{i + 1:02d} · WER {pair.loc[i, 'wer_pre'] * 100:.0f}% → {pair.loc[i, 'wer_fine'] * 100:.0f}% · "
                                                                            f"{pair.loc[i, 'reference'][:60]}…")
row = pair.loc[idx]
st.markdown(f'<div class="hs-card"><div class="hs-label" style="color:{C["green"]}">Acuan (benar)</div>'
            f'<div class="hs-diff" style="font-size:17px">{row["reference"]}</div></div>', unsafe_allow_html=True)
st.write("")
a, b = st.columns(2)
for col, m, s in ((a, "pretrained", "pre"), (b, "finetuned", "fine")):
    with col:
        st.markdown(f'<div class="hs-card"><div class="hs-label" style="color:{MODEL_COLOR[m]}">{MODEL_LABEL[m]} · WER {row[f"wer_{s}"] * 100:.0f}%</div>'
                    f'{text.diff_html(row["reference"], row[f"hypothesis_{s}"])}'
                    f'<div class="hs-legend">S {int(row[f"S_{s}"])} · D {int(row[f"D_{s}"])} · I {int(row[f"I_{s}"])} · '
                    f'kata pertama {fmt(row[f"first_word_latency_s_{s}"], "s")} · RTF {fmt(row[f"rtf_{s}"])}</div></div>', unsafe_allow_html=True)
st.markdown(diff_legend(), unsafe_allow_html=True)

st.write("")
if st.button("▶  Putar ulang caption", type="primary"):
    pa, pb = st.columns(2)
    phs = [(pa.empty(), row["hypothesis_pre"]), (pb.empty(), row["hypothesis_fine"])]
    words = [h.split() for _, h in phs]
    for k in range(max(len(w) for w in words) + 1):
        for (ph, _), w in zip(phs, words):
            shown = w[:k]
            final, part = " ".join(shown[:-3]), " ".join(shown[-3:])
            ph.markdown(caption_html(final, part, "…"), unsafe_allow_html=True)
        time.sleep(0.11)

st.markdown(_h(f'<div class="hs-legend" style="margin-top:14px">Referensi & hipotesis sudah dinormalisasi (huruf kecil, tanpa tanda baca), sama seperti evaluasi di notebook.</div>'),
            unsafe_allow_html=True)
footer()
