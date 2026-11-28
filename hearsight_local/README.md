# HearSight: caption real-time Bahasa Indonesia

Caption dari mikrofon yang berjalan **lokal di laptop**. Whisper small (fine-tuned) dijalankan lewat faster-whisper,
tanpa API eksternal. Browser menangkap suara, mengirimnya (16 kHz, tiap 100 ms) lewat WebSocket ke server FastAPI lokal,
dan server mengirim caption kembali.

## Menjalankan

Klik dua kali **`run.bat`** (Windows) atau jalankan `./run.sh` (Linux/Mac). Skrip membuat environment, memasang
dependensi (pertama kali saja), lalu membuka `http://localhost:8000`. Butuh Python 3.10 sampai 3.12.

Cara manual:

```bash
python -m venv .venv && .venv\Scripts\activate        # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python server.py                                       # opsi: --port 8001  --no-browser
```

Buka lewat `localhost` (bukan IP jaringan), karena browser memblokir mikrofon di alamat lain.
Klik **START**, izinkan mikrofon, lalu bicara. Klik **STOP** untuk melihat ringkasan sesi (RTF, latensi, transkrip).

## Model fine-tuned

Salin folder `ct2-small-id` dari Google Drive (`MyDrive/hearsight_outputs/models/ct2-small-id`) ke folder `models/`:

```
models/
└── ct2-small-id/      <- berisi model.bin, config.json, tokenizer.json, dst.
```

Mulai ulang server, lalu pilih *Fine-tuned* di **Pengaturan**. Tanpa folder itu, aplikasi memakai Whisper asli
(diunduh otomatis sekali, butuh internet saat pertama kali). Perangkat komputasi `auto` mencoba GPU (float16), lalu pindah ke CPU (int8).

## Profil

- **Sesuai eksperimen** (default): chunk 1,0 s, min commit 6 s, maks buffer 15 s. Sama dengan notebook, jadi angka di presentasi berlaku.
- **Latensi rendah**: chunk 0,5 s, min commit 3 s, maks buffer 8 s, decoding lebih ringan. Caption lebih cepat, tetapi belum dievaluasi.

Mengukur RTF di laptop: pilih model fine-tuned, perangkat `cpu`, klik START, bicara beberapa kalimat, lalu STOP.
RTF dan latensi muncul di ringkasan. Catat juga spesifikasi laptop (CPU, RAM).

## Cara kerja

1. Browser (AudioWorklet) mengubah audio mikrofon ke 16 kHz mono dan mengirimnya lewat WebSocket tiap 100 ms.
2. `hearsight/session.py` menampung audio. Tiap `chunk` (0,25 / 0,5 / 1 / 2 detik) audio baru, seluruh buffer ditranskripsi ulang (hasil sementara).
3. Saat buffer >= min commit dan ada jeda hening (atau buffer melewati maks buffer), teks dikunci menjadi final.
4. Inferensi berjalan di thread terpisah. Kalau model lebih lambat dari chunk, "Antrean" naik dan "Lag" di ringkasan bertambah.

## Struktur

```
server.py               server FastAPI + WebSocket
web/index.html          halaman aplikasi
web/worklet.js          downsample mikrofon ke 16 kHz
hearsight/engine.py     StreamingASR (dari notebook bagian 2.1)
hearsight/session.py    sesi mikrofon (audio masuk -> engine, thread pekerja)
models/                 tempat model CTranslate2 hasil fine-tuning
```
