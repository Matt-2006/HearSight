# HearSight: caption real-time Bahasa Indonesia

Aplikasi caption dari mikrofon. Model Whisper-small (fine-tuned) dijalankan lokal lewat faster-whisper, tanpa API eksternal.

## Menjalankan

```bash
python -m venv .venv && .venv\Scripts\activate        # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Buka `http://localhost:8501` (bukan lewat IP jaringan, karena browser memblokir mikrofon di alamat itu).
Klik **START**, izinkan mikrofon, lalu bicara. Klik **STOP** untuk melihat ringkasan sesi (RTF, latensi, transkrip).

## Model fine-tuned

Salin folder `ct2-small-id` dari Google Drive (`MyDrive/hearsight_outputs/models/ct2-small-id`) ke folder `models/`:

```
models/
└── ct2-small-id/      <- berisi model.bin, config.json, tokenizer.json, dst.
```

Muat ulang aplikasi, lalu pilih *Fine-tuned* di **Pengaturan**. Tanpa folder itu, aplikasi memakai Whisper-small asli
(diunduh otomatis sekali). Perangkat `auto` mencoba GPU (float16), lalu otomatis pindah ke CPU (int8).

## Cara kerja

1. Browser mengirim audio lewat WebRTC; `hearsight/mic.py` mengubahnya ke 16 kHz mono.
2. Tiap `chunk` (0,5 / 1 / 2 detik) audio baru masuk buffer, lalu seluruh buffer ditranskripsi ulang (hasil sementara).
3. Saat buffer >= 6 detik dan ada jeda hening (atau buffer > 15 detik), teks dikunci menjadi final.
4. Inferensi berjalan di thread terpisah, jadi audio tetap diterima walau model sedang memproses.
   Kalau model lebih lambat dari chunk, "Antrean" di status naik dan "Lag" di ringkasan bertambah.

## Struktur

```
app.py               halaman aplikasi
hearsight/engine.py  StreamingASR (dari notebook bagian 2.1)
hearsight/mic.py     sesi mikrofon langsung (WebRTC -> engine, thread pekerja)
hearsight/theme.py   tampilan
models/              tempat model CTranslate2 hasil fine-tuning
```

Hasil eksperimen, EDA, dan analisis error ada di notebook `HearSight_Colab.ipynb` dan folder `results/` di Drive.
