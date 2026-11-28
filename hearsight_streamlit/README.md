# 🎧 HearSight — Streamlit App

Dashboard + demo **real-time captioning Bahasa Indonesia** (Whisper-small fine-tuned, faster-whisper).
Semua angka di aplikasi dibaca langsung dari folder `results/` hasil notebook.

## Menjalankan

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Dashboard (Beranda, Eksperimen, Analisis Error, Data & Training) langsung jalan tanpa model.
**Live Demo** butuh `faster-whisper`.

## Memakai model fine-tuned di Live Demo

Salin folder `ct2-small-id` dari Google Drive (`MyDrive/hearsight_outputs/models/ct2-small-id`) ke folder `models/`:

```
models/
└── ct2-small-id/      <- berisi model.bin, config.json, tokenizer.json, dst.
```

Muat ulang aplikasi — pilihan *Fine-tuned* muncul otomatis di Live Demo.
Tanpa folder itu, Live Demo memakai Whisper-small asli (diunduh otomatis saat pertama kali).
Perangkat `auto` mencoba GPU (float16) lebih dulu, lalu otomatis jatuh ke CPU (int8).

## Struktur

```
app.py                 entry point + navigasi
views/                 halaman: home, live, experiments, errors, dataset, about
hearsight/
  theme.py             CSS, template Plotly, komponen UI
  data.py              pemuat CSV hasil eksperimen (cache)
  engine.py            StreamingASR (dari notebook bagian 2.1) + loop streaming
  mic.py               sesi mikrofon langsung (WebRTC -> 16 kHz mono -> engine, thread pekerja)
  text.py              WER/CER, alignment & tampilan diff per kata
results/               CSV & gambar dari notebook (summary, utterances, errors, eda, ...)
models/                tempat model CTranslate2 hasil fine-tuning
.streamlit/config.toml tema gelap
```

## Catatan

- Live Demo punya tiga sumber audio. **Mikrofon langsung** (tab pertama) memakai WebRTC: klik START, izinkan mikrofon,
  caption muncul sambil berbicara; klik STOP untuk melihat ringkasan sesi (RTF, latensi, transkrip). Dua tab lain
  merekam/mengunggah audio lalu mengumpankannya per chunk (sama seperti evaluasi di notebook).
- Mikrofon browser hanya jalan lewat `http://localhost` atau HTTPS. Buka aplikasi di `localhost:8501`, bukan lewat IP jaringan.
- Inferensi berjalan di thread terpisah (`hearsight/mic.py`), jadi audio tetap diterima walau model sedang memproses.
  Kalau model lebih lambat dari chunk, "Antrean" di status bertambah dan "lag" di ringkasan naik.
- Hasil eksperimen memakai 50 ujaran test per kondisi; selisih kecil antar model belum tentu signifikan.
- Ingin memperbarui angka? Ganti isi `results/` dengan hasil notebook yang baru (nama file sama).
