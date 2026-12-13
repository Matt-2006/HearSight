# HearSight

HearSight mengubah suara dari mikrofon menjadi teks (caption) Bahasa Indonesia secara real-time. Seluruh pengenalan
suara berjalan di komputer sendiri (faster-whisper), tanpa API ASR eksternal. Browser menangkap suara, server FastAPI
lokal mentranskripsinya, dan caption muncul di halaman web.

Proyek kelompok 10, mata kuliah COMP6822001 Speech Recognition, Binus University.

## Latar belakang

Pendengar yang sulit mengikuti ucapan, misalnya di kuliah atau rapat, membutuhkan caption yang **cepat dan stabil**,
bukan transkrip yang muncul terlambat. Tujuan proyek ini adalah caption streaming berbahasa Indonesia yang berjalan
secara lokal, dengan latensi rendah dan kata sementara yang jelas ditandai.

## Model dan pendekatan

| Komponen | Keterangan |
|---|---|
| Model dasar | `openai/whisper-small` (pretrained) |
| Fine-tuning | Whisper small di-fine-tune pada FLEURS bahasa Indonesia: 3 epoch, learning rate 1e-5, warmup 50 langkah, batch 1 x akumulasi 16 (batch efektif 16), fp32, gradient checkpointing. Model akhir dipilih dari WER dev terendah |
| Inferensi | Model dikonversi ke CTranslate2 (`ct2-small-id`) dan dijalankan dengan faster-whisper (GPU float16, atau CPU int8) |
| Streaming | Audio masuk per chunk ke buffer. Tiap chunk baru, seluruh buffer ditranskripsi ulang (teks sementara / *partial*, biru muda). Teks dikunci (*committed*, putih) saat ada jeda hening 0,5 detik di akhir buffer yang sudah minimal 6 detik, atau saat buffer mencapai 15 detik |
| Decoding | `beam_size=1`, `temperature=0`, tanpa kondisi teks sebelumnya; 200 karakter terakhir teks final dipakai sebagai `initial_prompt` |

### Alur sistem

```
Mikrofon -> AudioWorklet di browser (16 kHz mono, dikirim tiap 100 ms)
         -> WebSocket /ws (127.0.0.1:8000)
         -> Server FastAPI (satu thread pekerja per sesi)
         -> StreamingASR (faster-whisper)
         -> caption sementara + final -> halaman web
```

Buffer yang seluruhnya hening (RMS < 0,01) dilewati, sehingga model tidak dijalankan saat tidak ada suara.

## Data

- **Latih dan evaluasi:** FLEURS (`google/fleurs`, `id_id`).
- **Noise:** DEMAND (kafetaria `PCAFETER`, ruang rapat `OMEETING`, lalu lintas `STRAFFIC`), dicampur pada SNR tertentu.
- Cek lisensi FLEURS dan DEMAND sebelum memakai ulang data atau hasilnya.

| Split | Ujaran | Jam | Rata-rata durasi | Kata per detik | Kata di luar kosakata train |
|---|---|---|---|---|---|
| Train | 2.579 | 9,09 | 12,69 s | 1,53 | n/a |
| Dev | 350 | 1,16 | 11,92 s | 1,57 | 14,39% |
| Test | 687 | 2,37 | 12,40 s | 1,59 | 13,57% |

Tidak ada kalimat dev atau test yang sama dengan kalimat train. Data latih terdiri dari 1.498 pembicara wanita dan
1.081 pria, sedangkan dev dan test hanya berisi pembicara pria.

## Eksperimen

Repositori ini memuat dua eksperimen yang dijalankan dengan notebook dan perangkat berbeda:

| | `Full_Experiment` (hasil utama) | `Initial_Experiment` (eksperimen awal) |
|---|---|---|
| Notebook | `HearSight_Local.ipynb` | `HearSight_Experiment.ipynb` |
| Perangkat | PC lokal, NVIDIA GTX 1660 SUPER (6,4 GB), Windows, PyTorch 2.14.1+cu126 | Google Colab, GPU T4 |
| Ujaran test untuk streaming | 200 | 50 |
| Evaluasi offline | 687 ujaran (seluruh test) | 200 ujaran |
| Hasil | `Full_Experiment/hearsight_outputs/` | `Initial_Experiment/hearsight_outputs/` |

Bagian "Hasil" di bawah memakai `Full_Experiment`. Hasil `Initial_Experiment` ada di bagian terakhir hasil.

## Hasil (Full_Experiment)

### Fine-tuning

| Epoch | Dev WER |
|---|---|
| 1 | 15,72% |
| 2 | 14,60% |
| 3 | **14,28%** (terbaik) |

Loss training turun dari 9,66 (langkah 25) ke 0,87 (langkah 475). Waktu training 6.904 detik (sekitar 1,9 jam).
Kurva lengkap: `Full_Experiment/hearsight_outputs/results/training_curves.png` dan
`Full_Experiment/hearsight_outputs/models/whisper-small-id/train_log.csv`.

Evaluasi offline (non-streaming) model fine-tuned pada seluruh test (687 ujaran): **WER 13,69%**.

### Streaming

Evaluasi memakai 200 ujaran dari split test, chunk 1 detik (kecuali disebutkan lain), faster-whisper di GPU
(float16) pada GTX 1660 SUPER.

**Audio bersih (baseline)**

| Metrik | Pretrained | Fine-tuned |
|---|---|---|
| WER | 28,73% | **24,02%** |
| CER | 16,81% | **13,71%** |
| Latensi kata pertama | 2,13 s | **2,02 s** |
| RTF | 0,985 | **0,950** |
| Lag | 64,1% | 56,0% |

**WER (%) per kondisi uji**

| Kondisi | Pretrained | Fine-tuned |
|---|---|---|
| Baseline | 28,73 | 24,02 |
| Kecepatan 0,8x | 33,96 | 28,67 |
| Kecepatan 1,3x | 30,62 | 26,62 |
| Noise kafetaria 20 dB | 33,19 | 24,73 |
| Noise kafetaria 10 dB | 32,48 | 30,85 |
| Noise kafetaria 5 dB | 43,99 | 34,45 |
| Noise ruang rapat 10 dB | 48,07 | 27,15 |
| Noise lalu lintas 10 dB | 31,70 | 25,55 |
| Chunk 0,5 s | 33,96 | 24,78 |
| Chunk 2,0 s | 27,36 | 24,60 |
| **Rata-rata** | 34,41 | **27,14** |

Model fine-tuned memiliki WER lebih rendah di semua 10 kondisi.

**Ukuran chunk (fine-tuned)**

| Chunk | WER | Latensi kata pertama | Latensi per pembaruan (rata-rata) | RTF | Lag |
|---|---|---|---|---|---|
| 0,5 s | 24,78% | 1,64 s | 0,883 s | 1,801 | 84,1% |
| 1,0 s | 24,02% | 2,02 s | 0,914 s | 0,950 | 56,0% |
| 2,0 s | 24,60% | 2,55 s | 0,949 s | 0,514 | 0,5% |

*Lag* adalah persentase pembaruan yang waktu inferensinya lebih lama dari ukuran chunk. Pada perangkat ini, chunk
1 detik berada di dekat batas real-time (RTF 0,95), chunk 0,5 s tidak mengejar audio (RTF 1,80), dan chunk 2 s
sepenuhnya real-time (RTF 0,51) tetapi kata pertama muncul lebih lambat.
Rata-rata RTF di 10 kondisi sekitar 1,03 untuk model fine-tuned, sehingga pada GPU ini sistem belum konsisten
real-time di semua kondisi (misalnya noise ruang rapat 10 dB: RTF 1,047; kafetaria 5 dB: RTF 1,102).

Data lengkap: `Full_Experiment/hearsight_outputs/results/` (`summary.csv`, `experiments_overview.png`,
`finetune_comparison.csv`, `eda/`, serta CSV per ujaran dan per kesalahan).

### Hasil Initial_Experiment (Colab T4, 50 ujaran)

| Metrik (audio bersih, chunk 1 s) | Pretrained | Fine-tuned |
|---|---|---|
| WER | 27,40% | **24,80%** |
| CER | 13,64% | **13,19%** |
| Latensi kata pertama | 1,40 s | **1,21 s** |
| RTF | 0,161 | **0,154** |

WER rata-rata 10 kondisi: 29,92% menjadi 25,61%. Evaluasi offline pada 200 ujaran test: 18,08% menjadi 14,82%.
Training di T4 memakai batch 8 x akumulasi 2 dan berlangsung 1.709 detik (sekitar 28,5 menit), dengan dev WER terbaik
15,1% pada epoch 2. Pada T4, RTF jauh di bawah 1 (0,086 sampai 0,285 tergantung chunk), tetapi eksperimen ini hanya
memakai 50 ujaran (29 kalimat unik, 887 kata).

Angka kedua eksperimen tidak dibandingkan langsung: perangkat, jumlah ujaran, dan jumlah evaluasi offline berbeda.

## Menjalankan aplikasi

Butuh Python 3 dan mikrofon.

**1. Ambil model lewat Git LFS.** File `model.bin` (sekitar 484 MB) disimpan dengan Git LFS. Pasang
[Git LFS](https://git-lfs.com) sebelum clone:

```bash
git lfs install
git clone https://github.com/Matt-2006/HearSight.git
cd HearSight
git lfs pull
```

Tanpa LFS, `model.bin` hanya berupa file pointer kecil dan model fine-tuned tidak bisa dimuat.

**2. Jalankan.**

```bash
cd hearsight_local
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python server.py                 # opsi: --port 8001  --no-browser
```

Server berjalan di `http://localhost:8000`. Buka lewat `localhost` (bukan alamat IP jaringan), karena browser
memblokir mikrofon di alamat lain. Klik **START**, izinkan mikrofon, lalu bicara. Klik **STOP** untuk melihat ringkasan
sesi (RTF, latensi, persen lag, transkrip). Transkrip bisa diunduh sebagai `.txt`.

**Model di aplikasi.** Aplikasi mencari folder berisi `model.bin` di `hearsight_local/models/`. Folder
`hearsight_local/models/ct2-small-id/` yang ada di repositori berisi model hasil `Initial_Experiment` (file LFS yang
sama dengan `Initial_Experiment/hearsight_outputs/models/ct2-small-id/model.bin`). Untuk memakai model hasil
`Full_Experiment`, ganti isi folder `hearsight_local/models/ct2-small-id/` dengan isi
`Full_Experiment/hearsight_outputs/models/ct2-small-id/`, lalu mulai ulang server.

**Pengaturan di halaman:**

- **Model:** Whisper tiny, base, small (pretrained), atau model fine-tuned (muncul otomatis jika ada di `models/`).
  Model pretrained diunduh otomatis saat pertama kali dipakai (butuh internet sekali).
- **Chunk:** 0,25 / 0,5 / 1 / 2 detik.
- **Perangkat:** `auto` mencoba GPU (float16), lalu pindah ke CPU (int8). Bisa juga dipilih `cuda` atau `cpu`.
- **Ambang hening (RMS), min. commit, maks. buffer, dan pilihan mikrofon.**
- **Profil:**
  - *Sesuai eksperimen* (default): chunk 1,0 s, commit minimal 6 s, buffer maksimal 15 s. Sama dengan notebook, jadi angka di atas berlaku.
  - *Latensi rendah*: chunk 0,5 s, commit 3 s, buffer 8 s, decoding lebih ringan. Lebih cepat, tetapi belum dievaluasi.

Untuk mengukur RTF di laptop: pilih model fine-tuned, perangkat `cpu`, klik START, bicara beberapa kalimat, lalu STOP.
Catat juga spesifikasi laptop (CPU, RAM).

## Struktur repositori

```
hearsight_local/                aplikasi real-time lokal
  server.py                     server FastAPI + WebSocket
  hearsight/engine.py           mesin ASR streaming
  hearsight/session.py          sesi mikrofon (audio masuk -> engine, thread pekerja)
  web/                          halaman aplikasi (index.html, worklet.js)
  models/ct2-small-id/          model CTranslate2 (hasil Initial_Experiment)
  requirements.txt              fastapi, uvicorn, numpy, faster-whisper
Full_Experiment/                eksperimen utama (lokal, GTX 1660 SUPER)
  HearSight_Local.ipynb         notebook: data, EDA, fine-tuning, eksperimen streaming
  hearsight_outputs/
    best_model.json             model terpilih dan rata-rata metriknya
    results/                    ringkasan, grafik, CSV per ujaran, EDA
    models/                     log training, model fine-tuned (HF dan CTranslate2)
Initial_Experiment/             eksperimen awal (Google Colab, T4)
  HearSight_Experiment.ipynb
  hearsight_outputs/            struktur sama seperti di atas
```

## Alur notebook

`Full_Experiment/HearSight_Local.ipynb` dijalankan dari atas ke bawah di komputer sendiri (deteksi GPU otomatis):

1. Instal dependensi, deteksi GPU, pengaturan folder.
2. Fungsi proyek: engine streaming, pengubah kecepatan (FFmpeg `atempo`), pencampur noise, evaluasi.
3. Unduh data FLEURS dan DEMAND.
4. EDA: statistik per split, gender, cek kebocoran, kecepatan bicara, kata terbanyak, level energi.
5. Baseline: WER offline model pretrained.
6. Fine-tuning Whisper small.
7. Kurva training, WER sesudah fine-tuning, konversi ke CTranslate2.
8. Eksperimen streaming: baseline, kecepatan (0,8x dan 1,3x), noise (5 pengaturan), chunk (0,5 s dan 2,0 s).
9. Pemilihan model terbaik, disimpan di `best_model.json`.

## Batasan

- Eksperimen streaming memakai **200 dari 687 ujaran test**, jadi selisih kecil antar kondisi sebaiknya dibaca sebagai
  indikasi, bukan kepastian.
- **11 dari 200 ujaran baseline fine-tuned menghasilkan teks kosong** (214 dari 3.805 kata referensi). Tanpa 11 ujaran
  tersebut, WER baseline fine-tuned sekitar 19,5% (dihitung dari `finetuned_baseline_utterances.csv`).
- **WER offline model pretrained di `Full_Experiment` tercatat 100%** (`finetune_comparison.csv`), karena keluarannya
  berupa deretan tanda seru (`baseline_offline.csv`). Ini bukan hasil yang valid dan tidak dipakai sebagai pembanding.
  Notebook sendiri mencatat bahwa GPU ini tidak andal untuk fp16 (training dan evaluasi offline memakai fp32).
- RTF dan latensi bergantung pada perangkat. Pada GTX 1660 SUPER, rata-rata RTF fine-tuned 1,03; pada T4 Colab
  (`Initial_Experiment`) rata-rata 0,17. Belum diukur di laptop tanpa GPU.
- Split dev dan test FLEURS hanya berisi pembicara pria, sedangkan data latih campuran.
- Data berupa teks formal yang dibacakan, bukan percakapan spontan.
- Kecepatan bicara adalah **simulasi** (`atempo`), bukan bicara cepat yang alami.
- Belum ada pengujian dengan pengguna (user testing) di repositori ini.
- WER streaming dan WER offline diukur pada jumlah ujaran dan cara yang berbeda, jadi keduanya tidak dibandingkan langsung.
