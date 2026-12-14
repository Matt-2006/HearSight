# HearSight: caption real-time Bahasa Indonesia

Caption dari mikrofon yang berjalan **lokal di laptop**. Whisper small (fine-tuned) dijalankan lewat faster-whisper,
tanpa API eksternal. Browser menangkap suara, mengirimnya (16 kHz, tiap 100 ms) lewat WebSocket ke server FastAPI lokal,
dan server mengirim caption kembali.

## Menjalankan
```bash
python -m venv .venv && .venv\Scripts\activate        # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python server.py                                       # opsi: --port 8001  --no-browser
```

Buka lewat `localhost` (bukan IP jaringan), karena browser memblokir mikrofon di alamat lain.
Klik **START**, izinkan mikrofon, lalu bicara. Klik **STOP** untuk melihat ringkasan sesi (RTF, latensi, transkrip).

## Model fine-tuned

Salin folder `ct2-small-id` dari hasil notebook (`hearsight_outputs/models/ct2-small-id`) ke folder `models/`:

```
models/
└── ct2-small-id/      <- berisi model.bin, config.json, tokenizer.json, dst.
```

Jika `hearsight_outputs/` berada di folder yang sama dengan aplikasi, model ditemukan otomatis. Mulai ulang server, lalu pilih
*Fine-tuned* di **Pengaturan**. Tanpa model itu, aplikasi memakai Whisper small asli (diunduh otomatis sekali, butuh internet saat
pertama kali). Perangkat komputasi `auto` mencoba GPU (float16), lalu pindah ke CPU (int8).

## Pengaturan yang disarankan

Chunk bawaan **2 detik**, min commit 6 s, maks buffer 15 s, ambang hening 0,01, greedy decoding (sama dengan notebook).
Hasil eksperimen (model fine-tuned, GTX 1660 SUPER, 200 ujaran uji):

| Chunk | WER | RTF | Langkah terlambat |
|---|---|---|---|
| 0,5 s | 24,78% | 1,80 | 84,1% |
| 1,0 s | 24,02% | 0,95 | 56,0% |
| 2,0 s | 24,60% | 0,51 | 0,5% |

Mengukur RTF di laptop: pilih model fine-tuned, perangkat `cpu`, klik START, bicara beberapa kalimat, lalu STOP.
RTF dan latensi muncul di ringkasan. Catat juga spesifikasi laptop (CPU, RAM).

## Cara kerja

1. Browser (AudioWorklet) mengubah audio mikrofon ke 16 kHz mono dan mengirimnya lewat WebSocket tiap 100 ms.
2. `hearsight/session.py` menampung audio. Tiap `chunk` (0,5 / 1 / 2 detik; bawaan 2 detik) audio baru, seluruh buffer ditranskripsi ulang (hasil sementara).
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
