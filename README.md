<h1 align="center">HearSight</h1>

<p align="center">
  <b>Caption real-time berbahasa Indonesia yang berjalan di komputer sendiri.</b><br>
  Bicara ke mikrofon, dan teks muncul di halaman web. Whisper small hasil fine-tuning dijalankan lewat faster-whisper, tanpa API ASR eksternal.
</p>

<p align="center">
  <img alt="Bahasa: Python" src="https://img.shields.io/badge/bahasa-Python-1e3a5f?style=flat-square">
  <img alt="Antarmuka: FastAPI dan WebSocket" src="https://img.shields.io/badge/antarmuka-FastAPI%20%2B%20WebSocket-009688?style=flat-square">
  <img alt="Model: Whisper small fine-tuned" src="https://img.shields.io/badge/model-Whisper%20small%20(fine--tuned)-7dd3fc?style=flat-square&labelColor=1e3a5f">
  <img alt="Dependensi: 4" src="https://img.shields.io/badge/dependensi-4-64748b?style=flat-square">
  <img alt="Berjalan lokal" src="https://img.shields.io/badge/proses-lokal-2f9e6b?style=flat-square">
</p>

<p align="center">
  <img src="docs/preview.png" alt="Tampilan HearSight: panel pengaturan, tombol Stop, dan kotak caption real-time" width="720">
</p>

---

> [!IMPORTANT]
> Proyek kelompok 10 untuk mata kuliah COMP6822001 Speech Recognition, Binus University. Angka kecepatan (RTF dan latensi) diukur di satu perangkat (GTX 1660 SUPER) dan akan berbeda di perangkat lain.

## Apa ini?

Pendengar yang sulit mengikuti ucapan, misalnya di kuliah atau rapat, membutuhkan caption yang **cepat dan stabil**, bukan transkrip yang muncul terlambat atau terus berubah. Model ASR modern seperti Whisper sudah akurat, tetapi biasanya dipakai offline atau lewat API cloud.

HearSight menjalankan seluruh proses di komputer sendiri: browser menangkap suara, server lokal mentranskripsinya dengan Whisper small yang sudah di-fine-tune pada FLEURS bahasa Indonesia, lalu caption tampil di halaman web. Teks **sementara** (*partial*, biru muda) berubah saat kamu bicara, lalu menjadi teks **final** (putih) setelah ada jeda.

## Cara memakai

**1. Ambil kode dan model.** File `model.bin` (sekitar 484 MB) disimpan dengan Git LFS, jadi pasang [Git LFS](https://git-lfs.com) sebelum clone.

```bash
git lfs install
git clone https://github.com/Matt-2006/HearSight.git
cd HearSight
git lfs pull --include="hearsight_local/models/ct2-small-id/model.bin"
```

Perintah `git lfs pull` tanpa `--include` mengunduh semua file LFS di repositori (model kedua eksperimen dan bobot Hugging Face, beberapa GB). Untuk menjalankan aplikasi, model di `hearsight_local/` sudah cukup. Tanpa LFS, `model.bin` hanya berupa file pointer kecil dan model fine-tuned tidak bisa dimuat.

**2. Jalankan.**

```bash
cd hearsight_local
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python server.py                 # opsi: --port 8001  --no-browser
```

**3. Pakai.** Buka `http://localhost:8000` lewat `localhost` (bukan alamat IP jaringan), karena browser memblokir mikrofon di alamat lain. Klik **START**, izinkan mikrofon, lalu bicara. Klik **STOP** untuk melihat ringkasan sesi (RTF, latensi, persen lag, transkrip). Transkrip bisa diunduh sebagai `.txt`.

Untuk mengukur RTF di laptop: pilih model fine-tuned, perangkat `cpu`, klik START, bicara beberapa kalimat, lalu STOP. Catat juga spesifikasi laptop (CPU, RAM).

## Pengaturan di halaman

| Pengaturan | Pilihan |
|---|---|
| **Model** | Whisper small (pretrained) atau model fine-tuned (muncul otomatis jika ada di `models/`). Model pretrained diunduh otomatis saat pertama kali dipakai, jadi butuh internet sekali |
| **Chunk** | 0,5 / 1 / 2 detik. Bawaan **2 detik** (disarankan dari hasil eksperimen) |
| **Perangkat** | `auto` mencoba GPU (float16), lalu pindah ke CPU (int8). Bisa juga `cuda` atau `cpu` |
| **Lanjutan** | Ambang hening (RMS), min. commit, maks. buffer, dan pilihan mikrofon |
| **Profil** | *Disarankan (hasil eksperimen)*: chunk 2,0 s, commit minimal 6 s, buffer maksimal 15 s, sama dengan parameter notebook |

## Fitur

- **Caption streaming** dengan teks sementara dan teks final yang dibedakan warna.
- **Lokal penuh**: tanpa API ASR eksternal. Suara tidak keluar dari komputer.
- **Indikator audio** di samping tombol START, sehingga terlihat apakah suara tertangkap.
- **Ringkasan sesi**: RTF, latensi tiap pembaruan, kata pertama, dan persen lag, plus unduhan transkrip `.txt`.
- **Fallback otomatis**: GPU (float16) bila ada, jika tidak CPU (int8).
- **Antarmuka kedua (Streamlit)** yang berbagi mesin ASR yang sama, lihat bagian "Cara kerja singkat".

## Cara kerja singkat

<details>
<summary><b>Alur sistem</b></summary>

```
Mikrofon -> AudioWorklet di browser (16 kHz mono, dikirim tiap 100 ms)
         -> WebSocket /ws (127.0.0.1:8000)
         -> Server FastAPI (satu thread pekerja per sesi)
         -> StreamingASR (faster-whisper)
         -> caption sementara + final -> halaman web
```

Inferensi berjalan di thread terpisah. Kalau model lebih lambat dari chunk, antrean naik dan "Lag" di ringkasan bertambah.
</details>

<details>
<summary><b>Algoritma streaming</b></summary>

1. Audio masuk per chunk ke buffer.
2. Buffer yang seluruhnya hening (RMS di bawah 0,01) dilewati, sehingga model tidak dijalankan saat tidak ada suara.
3. Tiap chunk baru, **seluruh buffer** ditranskripsi ulang menjadi teks sementara.
4. Teks dikunci (*committed*) jika buffer minimal 6 detik dan 0,5 detik terakhirnya hening, atau jika buffer mencapai 15 detik.
5. 200 karakter terakhir teks final dipakai sebagai `initial_prompt` untuk langkah berikutnya.

Decoding: `beam_size=1`, `temperature=0`, `condition_on_previous_text=False`. Kode ada di `hearsight_local/hearsight/engine.py`.
</details>

<details>
<summary><b>Model dan fine-tuning</b></summary>

| Komponen | Keterangan |
|---|---|
| Model dasar | `openai/whisper-small` |
| Data latih | FLEURS `id_id`, 2.579 ujaran (9,09 jam) |
| Konfigurasi | 3 epoch, learning rate 1e-5, warmup 50 langkah, batch 1 x akumulasi 16 (batch efektif 16), fp32, gradient checkpointing |
| Pemilihan model | Model terbaik dipilih dari WER data dev |
| Inferensi | Dikonversi ke CTranslate2 (`ct2-small-id`), dijalankan dengan faster-whisper |
| Model di `hearsight_local/models/` | Model hasil `Full_Experiment` (file LFS yang sama dengan `Full_Experiment/hearsight_outputs/models/ct2-small-id/model.bin`) |
</details>

<details>
<summary><b>Antarmuka alternatif: Streamlit</b></summary>

Selain `server.py`, folder `hearsight_local/` memuat antarmuka Streamlit (`app.py`, `hearsight/mic.py`, `hearsight/theme.py`) yang memakai mesin ASR yang sama. Audio dikirim lewat WebRTC (`streamlit-webrtc`).

```bash
streamlit run app.py     # buka http://localhost:8501
```

Catatan:

- `requirements.txt` baru memuat dependensi FastAPI (`fastapi`, `uvicorn`, `numpy`, `faster-whisper`). `streamlit` dan `streamlit-webrtc` perlu dipasang tersendiri.
- Pengaturannya: model (Whisper small pretrained atau fine-tuned), chunk 0,5 / 1 / 2 detik (bawaan 2), perangkat, ambang hening, min. commit, dan maks. buffer.
- Ada opsi **server STUN** (aktif secara bawaan) untuk membantu koneksi WebRTC. Menurut keterangan di aplikasi, audio tetap tidak dikirim ke luar komputer. Matikan opsi ini jika tanpa internet.
</details>

## Data

- **Latih dan evaluasi:** [FLEURS](https://huggingface.co/datasets/google/fleurs) (`google/fleurs`, `id_id`).
- **Noise:** [DEMAND](https://zenodo.org/records/1227121) (kafetaria `PCAFETER`, ruang rapat `OMEETING`, lalu lintas `STRAFFIC`), dicampur pada SNR tertentu.
- Data tidak disertakan di repositori. Notebook mengunduhnya sendiri.

| Split | Ujaran | Jam | Rata-rata durasi | Kata per detik | Kata di luar kosakata train |
|---|---|---|---|---|---|
| Train | 2.579 | 9,09 | 12,69 s | 1,53 | n/a |
| Dev | 350 | 1,16 | 11,92 s | 1,57 | 14,39% |
| Test | 687 | 2,37 | 12,40 s | 1,59 | 13,57% |

Tidak ada kalimat dev atau test yang sama dengan kalimat train. Data latih terdiri dari 1.498 pembicara wanita dan 1.081 pria, sedangkan dev dan test hanya berisi pembicara pria.

## Hasil eksperimen

Repositori ini memuat dua eksperimen:

| | `Full_Experiment` (hasil utama) | `Initial_Experiment` (eksperimen awal) |
|---|---|---|
| Notebook | `HearSight_Local.ipynb` | `HearSight_Experiment.ipynb` |
| Perangkat | PC lokal, NVIDIA GTX 1660 SUPER (6,4 GB), Windows, PyTorch 2.14.1+cu126 | Google Colab, GPU T4 |
| Ujaran test untuk streaming | 200 | 50 |
| Evaluasi offline | 687 ujaran (seluruh test) | 200 ujaran |

Angka di bawah berasal dari `Full_Experiment`. Angka kedua eksperimen tidak dibandingkan langsung karena perangkat dan jumlah ujarannya berbeda.

**Fine-tuning**

| Epoch | Dev WER |
|---|---|
| 1 | 15,72% |
| 2 | 14,60% |
| 3 | **14,28%** (terbaik) |

Loss training turun dari 9,66 (langkah 25) ke 0,87 (langkah 475). Waktu training 6.904 detik (sekitar 1,9 jam).

![Kurva loss training dan WER data dev per epoch](Full_Experiment/hearsight_outputs/results/training_curves.png)

**Evaluasi offline (non-streaming), seluruh test, 687 ujaran**

| Model | WER |
|---|---|
| Pretrained | 19,45% |
| Fine-tuned | **13,69%** |

**Streaming, audio bersih** (200 ujaran, chunk 1 s, GPU float16)

| Metrik | Pretrained | Fine-tuned |
|---|---|---|
| WER | 28,73% | **24,02%** |
| CER | 16,81% | **13,71%** |
| Latensi kata pertama | 2,13 s | **2,02 s** |
| RTF | 0,985 | **0,950** |
| Lag | 64,1% | 56,0% |

**Streaming, ukuran chunk** (fine-tuned)

| Chunk | WER | Latensi kata pertama | Latensi per pembaruan (rata-rata) | RTF | Lag |
|---|---|---|---|---|---|
| 0,5 s | 24,78% | 1,64 s | 0,883 s | 1,801 | 84,1% |
| 1,0 s | 24,02% | 2,02 s | 0,914 s | 0,950 | 56,0% |
| 2,0 s | 24,60% | 2,55 s | 0,949 s | 0,514 | 0,5% |

*RTF* adalah waktu inferensi dibagi durasi audio (di bawah 1 berarti lebih cepat dari real-time). *Lag* adalah persentase pembaruan yang waktu inferensinya lebih lama dari ukuran chunk. WER hampir sama di ketiga ukuran chunk, tetapi chunk 0,5 s tidak mengejar audio (RTF 1,80), chunk 1 s berada di dekat batas real-time, dan chunk 2 s sepenuhnya real-time dengan kata pertama yang muncul lebih lambat. Karena itu chunk 2 s menjadi pengaturan bawaan aplikasi.

<details>
<summary><b>WER per kondisi uji (10 kondisi)</b></summary>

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

Model fine-tuned memiliki WER lebih rendah di semua 10 kondisi. Rata-rata RTF di 10 kondisi sekitar 1,03 untuk model fine-tuned, jadi pada GPU ini sistem belum konsisten real-time di semua kondisi (misalnya noise ruang rapat 10 dB: RTF 1,047).

![WER, latensi kata pertama, dan RTF per kondisi uji](Full_Experiment/hearsight_outputs/results/experiments_overview.png)
</details>

<details>
<summary><b>Hasil Initial_Experiment (Colab T4, 50 ujaran)</b></summary>

| Metrik (audio bersih, chunk 1 s) | Pretrained | Fine-tuned |
|---|---|---|
| WER | 27,40% | **24,80%** |
| CER | 13,64% | **13,19%** |
| Latensi kata pertama | 1,40 s | **1,21 s** |
| RTF | 0,161 | **0,154** |

WER rata-rata 10 kondisi: 29,92% menjadi 25,61%. Evaluasi offline pada 200 ujaran test: 18,08% menjadi 14,82%. Training di T4 memakai batch 8 x akumulasi 2 dan berlangsung 1.709 detik (sekitar 28,5 menit), dengan dev WER terbaik 15,1% pada epoch 2. RTF di T4 berkisar 0,086 sampai 0,285 tergantung chunk. Eksperimen ini hanya memakai 50 ujaran (29 kalimat unik, 887 kata).
</details>

Data lengkap ada di `Full_Experiment/hearsight_outputs/results/`: `summary.csv`, `finetune_comparison.csv`, `eda/`, serta CSV per ujaran dan per kesalahan.

## Struktur proyek

```
├── hearsight_local/            # aplikasi real-time lokal
│   ├── server.py               # server FastAPI + WebSocket
│   ├── web/                    # halaman aplikasi (index.html, worklet.js)
│   ├── hearsight/
│   │   ├── engine.py           # mesin ASR streaming (StreamingASR)
│   │   ├── session.py          # sesi mikrofon untuk FastAPI (thread pekerja)
│   │   └── mic.py, theme.py    # sesi mikrofon dan tema untuk antarmuka Streamlit
│   ├── app.py                  # antarmuka alternatif (Streamlit)
│   ├── models/ct2-small-id/    # model CTranslate2 hasil Full_Experiment (Git LFS)
│   └── requirements.txt
├── Full_Experiment/            # eksperimen utama (lokal, GTX 1660 SUPER)
│   ├── HearSight_Local.ipynb   # notebook: data, EDA, fine-tuning, eksperimen streaming
│   └── hearsight_outputs/
│       ├── best_model.json     # model terpilih dan rata-rata metriknya
│       ├── results/            # ringkasan, grafik, CSV per ujaran, EDA
│       └── models/             # log training, model fine-tuned (HF dan CTranslate2)
└── Initial_Experiment/         # eksperimen awal (Google Colab, T4)
    ├── HearSight_Experiment.ipynb
    └── hearsight_outputs/      # struktur sama seperti di atas
```

## Menjalankan notebook

`Full_Experiment/HearSight_Local.ipynb` dijalankan dari atas ke bawah di komputer sendiri (jenis GPU dideteksi otomatis). Semua keluaran ditulis ke folder `hearsight_outputs/` di samping notebook.

1. Instal dependensi, deteksi GPU, pengaturan folder.
2. Fungsi proyek: engine streaming, pengubah kecepatan (FFmpeg `atempo`), pencampur noise, evaluasi.
3. Unduh data FLEURS dan DEMAND.
4. EDA: statistik per split, gender, cek kebocoran, kecepatan bicara, kata terbanyak, level energi.
5. Baseline: WER offline model pretrained.
6. Fine-tuning Whisper small.
7. Kurva training, WER sesudah fine-tuning, konversi ke CTranslate2.
8. Eksperimen streaming: baseline, kecepatan (0,8x dan 1,3x), noise (5 pengaturan), chunk (0,5 s dan 2,0 s).
9. Pemilihan model terbaik, disimpan di `best_model.json`.

Streaming 200 ujaran untuk 2 model memakan waktu sekitar 9 jam di GPU kelas GTX 1660 (menurut komentar di notebook). Pada GPU ini fp16 tidak andal, jadi training dan evaluasi offline memakai fp32, sedangkan eksperimen streaming memakai float16.

## Keterbatasan

- Eksperimen streaming memakai **200 dari 687 ujaran test**, jadi selisih kecil antar kondisi sebaiknya dibaca sebagai indikasi, bukan kepastian.
- **11 dari 200 ujaran baseline fine-tuned menghasilkan teks kosong** (214 dari 3.805 kata referensi). Tanpa 11 ujaran tersebut, WER baseline fine-tuned sekitar 19,5% (dihitung dari `finetuned_baseline_utterances.csv`).
- RTF dan latensi hanya diukur di GTX 1660 SUPER (dan T4 Colab untuk eksperimen awal). Belum diukur di laptop tanpa GPU.
- Split dev dan test FLEURS hanya berisi pembicara pria, sedangkan data latih campuran.
- Data berupa teks formal yang dibacakan, bukan percakapan spontan.
- Kecepatan bicara adalah **simulasi** (`atempo`), bukan bicara cepat yang alami.
- Belum ada pengujian dengan pengguna (user testing) di repositori ini.
- WER streaming dan WER offline diukur pada jumlah ujaran dan cara yang berbeda, jadi keduanya tidak dibandingkan langsung.

## Tim

Kelompok 10, COMP6822001 Speech Recognition:

1. Matthew Fitch Aurick
2. Jayson Prasada Siswoyo
3. Evan Chastya Pahan
4. Haposan Emmanuel Tobias
5. Christopher Li

## Lisensi

Repositori ini belum memiliki file lisensi. Data FLEURS dan DEMAND memiliki syarat penggunaan masing-masing di halaman sumbernya, jadi periksa sebelum memakai ulang data, model, atau hasilnya.
