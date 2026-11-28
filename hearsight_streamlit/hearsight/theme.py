"""Tema visual HearSight: CSS, template Plotly, dan komponen HTML kecil."""
from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

C = dict(
    pre="#94a3b8", fine="#38bdf8", indigo="#818cf8", green="#34d399",
    amber="#fbbf24", rose="#fb7185", text="#e2e8f0", muted="#94a3b8",
    grid="rgba(148,163,184,.13)",
)
MODEL_COLOR = {"pretrained": C["pre"], "finetuned": C["fine"]}
MODEL_LABEL = {"pretrained": "Pretrained", "finetuned": "Fine-tuned"}

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', system-ui, sans-serif; }
.stApp {
  background:
    radial-gradient(900px 500px at 8% -10%, rgba(56,189,248,.13), transparent 60%),
    radial-gradient(800px 500px at 98% 4%, rgba(129,140,248,.14), transparent 60%),
    #0a1020;
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1280px; }
h1, h2, h3 { letter-spacing: -.02em; }

/* sidebar */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0c1530 0%, #0a1020 100%);
  border-right: 1px solid rgba(148,163,184,.12);
}

/* hero */
.hs-hero {
  position: relative; overflow: hidden; border-radius: 28px; padding: 46px 44px;
  background: linear-gradient(135deg, rgba(56,189,248,.14), rgba(129,140,248,.12) 55%, rgba(52,211,153,.07));
  border: 1px solid rgba(148,163,184,.18);
  display: grid; grid-template-columns: 1.25fr 1fr; gap: 32px; align-items: center;
  box-shadow: 0 30px 80px -40px rgba(56,189,248,.45);
}
.hs-hero::before, .hs-hero::after {
  content: ""; position: absolute; border-radius: 50%; filter: blur(70px); opacity: .5; z-index: 0;
  animation: float 14s ease-in-out infinite;
}
.hs-hero::before { width: 320px; height: 320px; background: #38bdf8; top: -140px; left: -80px; opacity: .22; }
.hs-hero::after  { width: 300px; height: 300px; background: #818cf8; bottom: -150px; right: -60px; opacity: .25; animation-delay: -6s; }
.hs-hero > * { position: relative; z-index: 1; }
.hs-eyebrow { font-size: 12.5px; font-weight: 700; letter-spacing: .16em; text-transform: uppercase; color: #7dd3fc; margin-bottom: 14px; }
.hs-title {
  font-size: clamp(38px, 5.2vw, 62px); line-height: 1.02; font-weight: 800; margin: 0 0 16px 0;
  background: linear-gradient(95deg, #f8fafc 10%, #7dd3fc 55%, #a5b4fc 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.hs-sub { font-size: 17px; line-height: 1.6; color: #cbd5e1; max-width: 560px; margin-bottom: 22px; }
.hs-pills { display: flex; flex-wrap: wrap; gap: 8px; }
.hs-pill {
  display: inline-flex; align-items: center; gap: 6px; padding: 6px 13px; border-radius: 999px; font-size: 12.5px; font-weight: 600;
  background: rgba(15,25,48,.7); color: #e2e8f0; border: 1px solid rgba(148,163,184,.22); backdrop-filter: blur(6px);
}
.hs-pill.live { color: #86efac; border-color: rgba(52,211,153,.4); }
.hs-pill.live::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: #34d399; box-shadow: 0 0 0 0 rgba(52,211,153,.7); animation: ping 1.8s infinite; }

/* equalizer + mini caption */
.hs-stage { background: rgba(8,14,30,.72); border: 1px solid rgba(148,163,184,.2); border-radius: 22px; padding: 22px 22px 20px; backdrop-filter: blur(8px); }
.hs-eq { display: flex; align-items: center; justify-content: center; gap: 5px; height: 84px; margin-bottom: 14px; }
.hs-eq i { width: 6px; border-radius: 6px; background: linear-gradient(180deg, #38bdf8, #818cf8); animation: eq 1.15s ease-in-out infinite; height: 16px; }
.hs-eq i:nth-child(3n) { animation-duration: .8s; } .hs-eq i:nth-child(4n) { animation-duration: 1.4s; }
.hs-eq i:nth-child(5n) { animation-duration: .95s; }
.hs-minicap { font-size: 17px; line-height: 1.55; color: #f8fafc; min-height: 54px; }
.hs-minicap .p { color: #7dd3fc; }
.hs-caret { display: inline-block; width: 2px; height: 1.05em; background: #38bdf8; margin-left: 2px; vertical-align: -2px; animation: blink 1s steps(1) infinite; }
.hs-stage-foot { display: flex; gap: 8px; margin-top: 12px; font-size: 12px; color: #94a3b8; }

/* kartu & KPI */
.hs-card {
  background: linear-gradient(180deg, rgba(20,32,58,.78), rgba(13,22,42,.78));
  border: 1px solid rgba(148,163,184,.15); border-radius: 20px; padding: 22px 24px; height: 100%;
  transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease;
}
.hs-card:hover { transform: translateY(-3px); border-color: rgba(56,189,248,.4); box-shadow: 0 18px 40px -24px rgba(56,189,248,.5); }
.hs-kpi-label { font-size: 12.5px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: #94a3b8; }
.hs-kpi-value { font-size: 38px; font-weight: 800; line-height: 1.1; margin: 8px 0 8px; color: #f8fafc; font-variant-numeric: tabular-nums; }
.hs-kpi-value small { font-size: 16px; font-weight: 600; color: #94a3b8; margin-left: 4px; }
.hs-kpi-sub { font-size: 13px; color: #94a3b8; margin-top: 6px; }
.hs-chip { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12.5px; font-weight: 700; }
.hs-chip.good { background: rgba(52,211,153,.15); color: #6ee7b7; }
.hs-chip.bad  { background: rgba(251,113,133,.15); color: #fda4af; }
.hs-chip.neutral { background: rgba(148,163,184,.15); color: #cbd5e1; }

/* langkah pipeline */
.hs-flow { display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px; }
.hs-step { position: relative; }
.hs-step .n { width: 30px; height: 30px; border-radius: 10px; display: grid; place-items: center; font-weight: 800; font-size: 14px;
  background: linear-gradient(135deg, #38bdf8, #818cf8); color: #0a1020; margin-bottom: 12px; }
.hs-step h4 { margin: 0 0 6px; font-size: 15.5px; color: #f1f5f9; }
.hs-step p { margin: 0; font-size: 13.5px; line-height: 1.55; color: #94a3b8; }
.hs-step:not(:last-child)::after { content: "›"; position: absolute; right: -11px; top: 50%; font-size: 26px; color: rgba(148,163,184,.5); }

/* judul seksi */
.hs-section { margin: 38px 0 14px; }
.hs-section h2 { font-size: 26px; font-weight: 800; margin: 0 !important; padding: 0 !important; color: #f8fafc; }
.hs-section p { margin: 6px 0 0 !important; color: #94a3b8; font-size: 15px; }

/* callout */
.hs-callout { border-radius: 16px; padding: 16px 20px; background: rgba(56,189,248,.07); border: 1px solid rgba(56,189,248,.22); border-left: 4px solid #38bdf8; color: #dbeafe; font-size: 14.5px; line-height: 1.6; height: 100%; }
.hs-callout.green { background: rgba(52,211,153,.07); border-color: rgba(52,211,153,.22); border-left-color: #34d399; color: #d1fae5; }
.hs-callout.amber { background: rgba(251,191,36,.07); border-color: rgba(251,191,36,.25); border-left-color: #fbbf24; color: #fef3c7; }
.hs-callout b { color: #fff; }

/* kartu caption (gaya aplikasi asli) */
.hs-caption {
  background: radial-gradient(600px 220px at 20% 0%, rgba(56,189,248,.12), transparent 70%), #0e1730;
  border: 1px solid rgba(56,189,248,.28); border-radius: 22px; padding: 26px 30px; min-height: 190px; max-height: 52vh; overflow-y: auto;
  box-shadow: inset 0 0 60px rgba(56,189,248,.05), 0 24px 60px -34px rgba(56,189,248,.5);
}
.hs-caption .t { font-size: 27px; line-height: 1.55; color: #f8fafc; }
.hs-caption .p { color: #7dd3fc; }
.hs-caption .hint { color: #94a3b8; font-size: 16.5px; line-height: 1.6; }
.hs-status { display: flex; gap: 8px; flex-wrap: wrap; margin: 12px 0 4px; }
.hs-tag { background: #16213c; color: #e2e8f0; border: 1px solid rgba(148,163,184,.2); border-radius: 999px; padding: 5px 13px; font-size: 13px; font-weight: 600; }

/* diff kata */
.hs-diff { font-size: 16px; line-height: 2.05; color: #e2e8f0; }
.hs-diff span { padding: 2px 5px; border-radius: 6px; margin-right: 2px; }
.hs-diff .ok { color: #cbd5e1; }
.hs-diff .sub { background: rgba(251,191,36,.16); color: #fde68a; }
.hs-diff .sub s { color: #94a3b8; font-size: 12px; margin-right: 4px; opacity: .85; }
.hs-diff .ins { background: rgba(251,113,133,.17); color: #fecdd3; }
.hs-diff .del { background: rgba(148,163,184,.14); color: #94a3b8; text-decoration: line-through; }
.hs-legend { font-size: 12.5px; color: #94a3b8; margin-top: 6px; }
.hs-legend b { padding: 1px 7px; border-radius: 5px; margin-right: 6px; font-weight: 600; }
.hs-label { font-size: 12px; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; margin-bottom: 8px; }

/* komponen streamlit */
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid rgba(148,163,184,.14); }
[data-testid="stTabs"] [data-baseweb="tab"] { height: 44px; padding: 0 16px; border-radius: 12px 12px 0 0; font-weight: 600; }
.stButton > button, .stDownloadButton > button { border-radius: 12px; font-weight: 700; border: 1px solid rgba(148,163,184,.25); transition: all .2s ease; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color: #38bdf8; transform: translateY(-1px); }
.stButton > button[kind="primary"] { background: linear-gradient(95deg, #0ea5e9, #6366f1); border: none; color: white; box-shadow: 0 10px 28px -12px rgba(56,189,248,.8); }
[data-testid="stExpander"] { border-radius: 16px; border: 1px solid rgba(148,163,184,.16); background: rgba(15,25,48,.5); }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 20px; }
[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; }
[data-testid="stImage"] img { background: #fff; border-radius: 16px; padding: 10px; }
.hs-foot { margin-top: 56px; padding-top: 20px; border-top: 1px solid rgba(148,163,184,.14); color: #64748b; font-size: 13px; text-align: center; }

@keyframes eq { 0%,100% { height: 12px; } 50% { height: 76px; } }
@keyframes blink { 50% { opacity: 0; } }
@keyframes float { 0%,100% { transform: translate(0,0); } 50% { transform: translate(40px, 30px); } }
@keyframes ping { 0% { box-shadow: 0 0 0 0 rgba(52,211,153,.65); } 80%,100% { box-shadow: 0 0 0 9px rgba(52,211,153,0); } }
@media (max-width: 900px) {
  .hs-hero { grid-template-columns: 1fr; padding: 30px 24px; }
  .hs-flow { grid-template-columns: 1fr 1fr; } .hs-step::after { display: none; }
}
</style>
"""


def _h(s: str) -> str:
    """Rapatkan HTML supaya Markdown tidak menganggap indentasi sebagai blok kode."""
    return "".join(line.strip() for line in s.strip().splitlines())


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


# --------------------------------------------------------------- kompatibilitas versi
def _ver() -> tuple[int, int]:
    try:
        a, b = st.__version__.split(".")[:2]
        return int(a), int(b)
    except Exception:
        return (1, 40)


_NEW_WIDTH = _ver() >= (1, 50)


def stretch() -> dict:
    """Argumen lebar penuh yang cocok untuk versi Streamlit yang terpasang."""
    return {"width": "stretch"} if _NEW_WIDTH else {"use_container_width": True}


def show(fig: go.Figure, key: str | None = None) -> None:
    st.plotly_chart(fig, key=key, config={"displayModeBar": False}, **stretch())


def table(df, **kw) -> None:
    st.dataframe(df, hide_index=True, **stretch(), **kw)


def image(path, caption: str | None = None) -> None:
    st.image(str(path), caption=caption, **stretch())


# --------------------------------------------------------------- plotly
def _register_template() -> None:
    pio.templates["hearsight"] = go.layout.Template(
        layout=go.Layout(
            font=dict(family="Inter, system-ui, sans-serif", color=C["text"], size=13),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            colorway=[C["fine"], C["pre"], C["indigo"], C["green"], C["amber"], C["rose"]],
            xaxis=dict(gridcolor=C["grid"], zerolinecolor=C["grid"], linecolor="rgba(148,163,184,.25)"),
            yaxis=dict(gridcolor=C["grid"], zerolinecolor=C["grid"], linecolor="rgba(148,163,184,.25)"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
            margin=dict(l=10, r=10, t=50, b=10),
            hoverlabel=dict(bgcolor="#0f1930", bordercolor="#38bdf8", font=dict(color="#f1f5f9")),
            title=dict(font=dict(size=16, color="#f1f5f9"), x=0.0, xanchor="left"),
        )
    )
    pio.templates.default = "hearsight"


_register_template()


def style(fig: go.Figure, height: int = 380, title: str | None = None, sub: bool = False) -> go.Figure:
    """sub=True untuk figure make_subplots: legenda dinaikkan agar tidak menimpa judul subplot."""
    fig.update_layout(template="hearsight", height=height)
    if title:
        fig.update_layout(title_text=title)
    if sub:
        fig.update_layout(margin=dict(l=10, r=10, t=95, b=10), legend=dict(y=1.2))
    return fig


# --------------------------------------------------------------- komponen HTML
def hero(title: str, subtitle: str, pills: list[str], eyebrow: str, stage: str = "") -> None:
    pills_html = "".join(f'<span class="hs-pill{" live" if p.startswith("•") else ""}">{esc(p.lstrip("• "))}</span>' for p in pills)
    st.markdown(_h(f"""
    <div class="hs-hero">
      <div>
        <div class="hs-eyebrow">{esc(eyebrow)}</div>
        <h1 class="hs-title">{esc(title)}</h1>
        <div class="hs-sub">{subtitle}</div>
        <div class="hs-pills">{pills_html}</div>
      </div>
      <div>{stage}</div>
    </div>"""), unsafe_allow_html=True)


def stage_html(sentence: str) -> str:
    bars = "".join(f'<i style="animation-delay:{(i * 0.09) % 1.1:.2f}s"></i>' for i in range(26))
    words = sentence.split()
    cut = max(1, int(len(words) * 0.78))
    done, part = " ".join(words[:cut]), " ".join(words[cut:])
    return _h(f"""
    <div class="hs-stage">
      <div class="hs-eq">{bars}</div>
      <div class="hs-minicap">{esc(done)} <span class="p">{esc(part)}</span><span class="hs-caret"></span></div>
      <div class="hs-stage-foot"><span>● final</span><span style="color:#7dd3fc">● sementara (partial)</span></div>
    </div>""")


def section(title: str, sub: str = "") -> None:
    st.markdown(_h(f'<div class="hs-section"><h2>{esc(title)}</h2>{f"<p>{sub}</p>" if sub else ""}</div>'), unsafe_allow_html=True)


def kpi(label: str, value: str, unit: str = "", chip: str = "", tone: str = "good", sub: str = "") -> str:
    chip_html = f'<span class="hs-chip {tone}">{esc(chip)}</span>' if chip else ""
    unit_html = f"<small>{esc(unit)}</small>" if unit else ""
    sub_html = f'<div class="hs-kpi-sub">{sub}</div>' if sub else ""
    return _h(f"""
    <div class="hs-card"><div class="hs-kpi-label">{esc(label)}</div>
    <div class="hs-kpi-value">{esc(value)}{unit_html}</div>{chip_html}{sub_html}</div>""")


def kpi_row(items: list[str]) -> None:
    for col, item in zip(st.columns(len(items)), items):
        col.markdown(item, unsafe_allow_html=True)


def callout(text: str, tone: str = "") -> str:
    return f'<div class="hs-callout {tone}">{text}</div>'


def caption_html(committed: str, partial: str, hint: str = "") -> str:
    if not committed and not partial:
        body = f'<div class="hint">{esc(hint or "Caption akan muncul di sini.")}</div>'
    else:
        body = f'<div class="t">{esc(committed)} <span class="p">{esc(partial)}</span><span class="hs-caret"></span></div>'
    return f'<div class="hs-caption">{body}</div>'


def tags(*items: str) -> str:
    return '<div class="hs-status">' + "".join(f'<span class="hs-tag">{esc(i)}</span>' for i in items) + "</div>"


def diff_legend() -> str:
    return _h("""<div class="hs-legend"><b style="background:rgba(251,191,36,.16);color:#fde68a">salah kata</b>
    <b style="background:rgba(251,113,133,.17);color:#fecdd3">kata tambahan</b>
    <b style="background:rgba(148,163,184,.14);color:#94a3b8;text-decoration:line-through">kata terlewat</b></div>""")


def footer() -> None:
    st.markdown('<div class="hs-foot">HearSight · real-time speech captioning Bahasa Indonesia · Whisper-small + faster-whisper</div>', unsafe_allow_html=True)
