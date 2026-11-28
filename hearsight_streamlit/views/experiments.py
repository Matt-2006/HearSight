import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from hearsight import data
from hearsight.theme import C, MODEL_COLOR, MODEL_LABEL, callout, footer, section, show, style, table, _h

df = data.summary()
get = lambda m, c, col: float(df[(df.model == m) & (df.condition == c)][col].iloc[0])  # noqa: E731

st.markdown(_h('<div class="hs-eyebrow">Eksperimen streaming</div><h1 class="hs-title" style="font-size:44px">Seberapa tangguh?</h1>'
               '<div class="hs-sub">10 kondisi × 2 model × 50 ujaran test: kecepatan bicara (FFmpeg <code>atempo</code>), '
               'noise DEMAND pada berbagai SNR, dan ukuran chunk. Audio diumpan per chunk seperti di aplikasi.</div>'), unsafe_allow_html=True)

# --------------------------------------------------------------------------- ringkasan metrik
section("Bandingkan satu metrik di semua kondisi")
keys = list(data.METRICS)
metric = st.radio("Metrik", keys, format_func=lambda k: data.METRICS[k][0], horizontal=True, label_visibility="collapsed")
name, unit, desc = data.METRICS[metric]
st.caption(desc)

fig = go.Figure()
for m in ("pretrained", "finetuned"):
    d = df[df.model == m]
    fig.add_trace(go.Bar(x=d["cond_label"], y=d[metric], name=MODEL_LABEL[m], marker_color=MODEL_COLOR[m],
                         marker_cornerradius=6, text=d[metric].round(2), textposition="outside", textfont=dict(size=11)))
fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06)
fig.update_yaxes(title=f"{name} ({unit})" if unit else name, rangemode="tozero")
if metric == "RTF":
    fig.add_hline(y=1, line=dict(color=C["rose"], dash="dash"), annotation_text="RTF = 1 (batas real-time)", annotation_font_color=C["rose"])
show(style(fig, 420), key="grouped")

left, right = st.columns(2)
with left:
    p = df[df.model == "pretrained"].set_index("condition")[metric]
    f = df[df.model == "finetuned"].set_index("condition")[metric]
    delta = (p - f).reindex(data.COND_ORDER)
    fig = go.Figure(go.Bar(y=[data.COND_LABEL[c] for c in delta.index], x=delta.values, orientation="h",
                           marker_color=[C["green"] if v >= 0 else C["rose"] for v in delta.values], marker_cornerradius=5,
                           text=[f"{v:+.2f}" for v in delta.values], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}<br>selisih %{x:+.3f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    lo, hi = min(delta.min(), 0), max(delta.max(), 0)
    pad = (hi - lo) * 0.18 or 1
    fig.update_xaxes(title="pretrained − fine-tuned (positif = fine-tuned lebih baik)", zeroline=True,
                     range=[lo - (pad if lo < 0 else 0), hi + pad])
    show(style(fig, 420, f"Keuntungan fine-tuning · {name}"), key="delta")
with right:
    fig = go.Figure()
    for m in ("pretrained", "finetuned"):
        d = df[df.model == m]
        fig.add_trace(go.Scatter(x=d["first_word_latency_s"], y=d["WER_%"], mode="markers", name=MODEL_LABEL[m],
                                 text=d["cond_label"], marker=dict(size=(d["RTF"] * 80 + 10), color=MODEL_COLOR[m], opacity=.8,
                                                                    line=dict(color="#0a1020", width=1.5)),
                                 hovertemplate="%{text}<br>latensi %{x:.2f}s · WER %{y:.1f}%<extra></extra>"))
    fig.update_xaxes(title="latensi kata pertama (s)")
    fig.update_yaxes(title="WER (%)")
    show(style(fig, 420, "Trade-off akurasi vs latensi (ukuran = RTF)"), key="tradeoff")

st.markdown(callout("<b>Catatan metodologi.</b> Tiap kondisi hanya memakai 50 ujaran, jadi selisih kecil (± 1–2 poin WER) belum tentu bermakna. "
                    "Kecepatan bicara hanya <i>simulasi</i> (<code>atempo</code>), bukan ucapan cepat yang alami, dan RTF/latensi diukur di GPU Colab T4 — "
                    "angka di laptop akan berbeda.", "amber"), unsafe_allow_html=True)

# --------------------------------------------------------------------------- per faktor
section("Per faktor")
t1, t2, t3 = st.tabs(["🏃  Kecepatan bicara", "🔊  Noise latar", "⏱️  Ukuran chunk"])

with t1:
    conds = ["speed_0.8", "baseline", "speed_1.3"]
    xs = ["0.8× (lambat)", "1.0× (normal)", "1.3× (cepat)"]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("WER (%)", "CER (%)"))
    for m in ("pretrained", "finetuned"):
        for j, col in enumerate(("WER_%", "CER_%"), 1):
            fig.add_trace(go.Scatter(x=xs, y=[get(m, c, col) for c in conds], mode="lines+markers+text", name=MODEL_LABEL[m],
                                     legendgroup=m, showlegend=j == 1, line=dict(color=MODEL_COLOR[m], width=3),
                                     marker=dict(size=10), text=[f"{get(m, c, col):.1f}" for c in conds], textposition="top center"), row=1, col=j)
    show(style(fig, 360, sub=True), key="speed")
    a, b = get("pretrained", "speed_0.8", "WER_%"), get("finetuned", "speed_0.8", "WER_%")
    st.markdown(callout(f"Ucapan <b>lambat (0.8×)</b> justru menjadi titik terlemah model pretrained (WER {a:.1f}%). Fine-tuning menekannya ke "
                        f"<b>{b:.1f}%</b> — penurunan {a - b:.1f} poin. Di <b>1.3×</b> keduanya memburuk "
                        f"({get('pretrained', 'speed_1.3', 'WER_%'):.1f}% vs {get('finetuned', 'speed_1.3', 'WER_%'):.1f}%).", "green"), unsafe_allow_html=True)

with t2:
    l, r = st.columns(2)
    snr = ["noise_pcafeter_5dB", "noise_pcafeter_10dB", "noise_pcafeter_20dB", "baseline"]
    fig = go.Figure()
    for m in ("pretrained", "finetuned"):
        fig.add_trace(go.Scatter(x=["5 dB", "10 dB", "20 dB", "Bersih"], y=[get(m, c, "WER_%") for c in snr], mode="lines+markers",
                                 name=MODEL_LABEL[m], line=dict(color=MODEL_COLOR[m], width=3), marker=dict(size=10)))
    fig.update_xaxes(title="SNR (makin kanan makin bersih)")
    fig.update_yaxes(title="WER (%)")
    with l:
        show(style(fig, 360, "Noise kafetaria: WER vs SNR"), key="snr")
    types = {"noise_pcafeter_10dB": "Kafetaria", "noise_omeeting_10dB": "Ruang rapat", "noise_straffic_10dB": "Lalu lintas"}
    fig = go.Figure()
    for m in ("pretrained", "finetuned"):
        fig.add_trace(go.Bar(x=list(types.values()), y=[get(m, c, "WER_%") for c in types], name=MODEL_LABEL[m],
                             marker_color=MODEL_COLOR[m], marker_cornerradius=6, text=[f"{get(m, c, 'WER_%'):.1f}" for c in types], textposition="outside"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="WER (%)", rangemode="tozero")
    with r:
        show(style(fig, 360, "Jenis noise pada 10 dB"), key="ntype")
    a, b = get("pretrained", "noise_pcafeter_5dB", "WER_%"), get("finetuned", "noise_pcafeter_5dB", "WER_%")
    st.markdown(callout(f"Pada noise berat (<b>kafetaria 5 dB</b>) WER pretrained melonjak ke {a:.1f}%, sedangkan fine-tuned bertahan di <b>{b:.1f}%</b>. "
                        "Pada SNR 10–20 dB WER kedua model tetap dekat dengan baseline audio bersih.", "green"), unsafe_allow_html=True)

with t3:
    conds, xs = ["chunk_0.5", "baseline", "chunk_2.0"], ["0.5 s", "1.0 s", "2.0 s"]
    fig = make_subplots(rows=1, cols=3, subplot_titles=("WER (%)", "Latensi kata pertama (s)", "RTF"))
    for m in ("pretrained", "finetuned"):
        for j, col in enumerate(("WER_%", "first_word_latency_s", "RTF"), 1):
            fig.add_trace(go.Scatter(x=xs, y=[get(m, c, col) for c in conds], mode="lines+markers", name=MODEL_LABEL[m], legendgroup=m,
                                     showlegend=j == 1, line=dict(color=MODEL_COLOR[m], width=3), marker=dict(size=10)), row=1, col=j)
    show(style(fig, 360, sub=True), key="chunk")
    lag = df[(df.model == "finetuned") & (df.condition == "chunk_0.5")]["lag_%"].iloc[0]
    st.markdown(callout(f"Chunk <b>kecil</b> memberi caption tercepat (kata pertama {get('finetuned', 'chunk_0.5', 'first_word_latency_s'):.2f} s) tetapi beban komputasi "
                        f"hampir dua kali lipat (RTF {get('finetuned', 'chunk_0.5', 'RTF'):.2f}, lag {lag:.1f}%). Chunk <b>besar</b> paling hemat (RTF "
                        f"{get('finetuned', 'chunk_2.0', 'RTF'):.2f}) dan akurat, tapi teks pertama baru muncul setelah ~{get('finetuned', 'chunk_2.0', 'first_word_latency_s'):.1f} s. "
                        "Chunk 1 detik adalah kompromi yang masuk akal."), unsafe_allow_html=True)

# --------------------------------------------------------------------------- tabel
section("Semua angka")
view = df[["cond_label", "group", "model", "WER_%", "CER_%", "first_word_latency_s", "step_latency_mean_s", "step_latency_p95_s", "RTF", "lag_%"]].copy()
view["model"] = view["model"].map(MODEL_LABEL)
group = st.multiselect("Filter kelompok", ["Baseline", "Kecepatan", "Noise", "Chunk"], default=["Baseline", "Kecepatan", "Noise", "Chunk"])
view = view[view["group"].isin(group)].drop(columns="group")
table(view, height=min(35 * (len(view) + 1) + 3, 740), column_config={
    "cond_label": "Kondisi", "model": "Model",
    "WER_%": st.column_config.ProgressColumn("WER %", min_value=0, max_value=45, format="%.2f"),
    "CER_%": st.column_config.ProgressColumn("CER %", min_value=0, max_value=30, format="%.2f"),
    "first_word_latency_s": st.column_config.NumberColumn("Kata pertama (s)", format="%.2f"),
    "step_latency_mean_s": st.column_config.NumberColumn("Update rata² (s)", format="%.3f"),
    "step_latency_p95_s": st.column_config.NumberColumn("Update p95 (s)", format="%.3f"),
    "RTF": st.column_config.NumberColumn("RTF", format="%.3f"),
    "lag_%": st.column_config.NumberColumn("Lag %", format="%.1f"),
})
st.download_button("⬇  Unduh ringkasan (.csv)", df.drop(columns=["order"]).to_csv(index=False), "hearsight_eksperimen.csv", "text/csv")
footer()
