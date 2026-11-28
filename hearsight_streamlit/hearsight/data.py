"""Pemuat data hasil eksperimen (CSV dari notebook) dengan cache."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
MODELS_DIR = ROOT / "models"

# urutan & label kondisi eksperimen
CONDITIONS = [
    ("baseline", "Baseline", "Baseline"),
    ("speed_0.8", "Kecepatan 0.8×", "Kecepatan"),
    ("speed_1.3", "Kecepatan 1.3×", "Kecepatan"),
    ("noise_pcafeter_20dB", "Kafetaria · 20 dB", "Noise"),
    ("noise_pcafeter_10dB", "Kafetaria · 10 dB", "Noise"),
    ("noise_pcafeter_5dB", "Kafetaria · 5 dB", "Noise"),
    ("noise_omeeting_10dB", "Ruang rapat · 10 dB", "Noise"),
    ("noise_straffic_10dB", "Lalu lintas · 10 dB", "Noise"),
    ("chunk_0.5", "Chunk 0.5 s", "Chunk"),
    ("chunk_2.0", "Chunk 2.0 s", "Chunk"),
]
COND_LABEL = {k: v for k, v, _ in CONDITIONS}
COND_GROUP = {k: g for k, _, g in CONDITIONS}
COND_ORDER = [k for k, _, _ in CONDITIONS]

METRICS = {
    "WER_%": ("WER", "%", "Word Error Rate — makin rendah makin baik"),
    "CER_%": ("CER", "%", "Character Error Rate — makin rendah makin baik"),
    "first_word_latency_s": ("Latensi kata pertama", "s", "Dari mulai bicara sampai teks pertama muncul"),
    "step_latency_mean_s": ("Latensi per update", "s", "Waktu inferensi satu pembaruan transkripsi"),
    "RTF": ("Real-Time Factor", "", "Waktu proses ÷ durasi audio; < 1 = sanggup real-time"),
}


@st.cache_data(show_spinner=False)
def summary() -> pd.DataFrame:
    df = pd.read_csv(RES / "experiments_summary_clean.csv")
    df["cond_label"] = df["condition"].map(COND_LABEL)
    df["group"] = df["condition"].map(COND_GROUP)
    df["order"] = df["condition"].map({c: i for i, c in enumerate(COND_ORDER)})
    df["m"] = df["model"].map({"pretrained": 0, "finetuned": 1})
    return df.sort_values(["order", "m"]).drop(columns="m").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def utterances(model: str, condition: str) -> pd.DataFrame:
    p = RES / f"{model}_{condition}_utterances.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, keep_default_na=False)
    for c in ("wer", "S", "D", "I", "duration_s", "rtf", "first_word_latency_s"):
        df[c] = pd.to_numeric(df[c], errors="coerce")  # sel kosong (tanpa teks) -> NaN
    return df


@st.cache_data(show_spinner=False)
def errors(model: str, condition: str) -> pd.DataFrame:
    p = RES / f"{model}_{condition}_errors.csv"
    if not p.exists():
        return pd.DataFrame(columns=["file", "reference_words", "system_words", "error_type"])
    return pd.read_csv(p, keep_default_na=False)


@st.cache_data(show_spinner=False)
def paired(condition: str) -> pd.DataFrame:
    """Gabungkan hasil pretrained & fine-tuned per ujaran untuk satu kondisi."""
    a, b = utterances("pretrained", condition), utterances("finetuned", condition)
    if a.empty or b.empty:
        return pd.DataFrame()
    m = a.merge(b, on="file", suffixes=("_pre", "_fine"))
    m["reference"] = m["reference_pre"]
    m["gain"] = m["wer_pre"] - m["wer_fine"]
    return m.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def finetune_cmp() -> pd.DataFrame:
    return pd.read_csv(RES / "finetune_comparison.csv")


@st.cache_data(show_spinner=False)
def finetune_examples() -> pd.DataFrame:
    return pd.read_csv(RES / "finetune_examples.csv", keep_default_na=False)


@st.cache_data(show_spinner=False)
def eda_summary() -> pd.DataFrame:
    return pd.read_csv(RES / "eda" / "eda_summary.csv")


def offline_wer() -> tuple[float, float]:
    d = finetune_cmp().set_index("model")["WER_%"]
    return float(d["pretrained"]), float(d["fine-tuned"])


def finetuned_dir() -> Path | None:
    """Cari model CTranslate2 hasil fine-tuning di folder models/ (kalau sudah disalin)."""
    for p in sorted(MODELS_DIR.glob("*")):
        if p.is_dir() and (p / "model.bin").exists():
            return p
    return None
