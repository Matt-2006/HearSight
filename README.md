# HearSight

**Caption real-time Bahasa Indonesia yang berjalan lokal di laptop.**

Proyek akhir mata kuliah **COMP6822001 Speech Recognition**, Binus University, **Kelompok 10**.

HearSight mengubah suara dari mikrofon menjadi teks (caption) secara real-time. Seluruh pengenalan suara berjalan
di komputer sendiri (faster-whisper), tanpa API ASR eksternal. Browser menangkap suara, server FastAPI lokal
mentranskripsinya, dan caption muncul di halaman web.

## Latar belakang

Pendengar yang sulit mengikuti ucapan, misalnya di kuliah atau rapat, membutuhkan caption yang **cepat dan stabil**,
bukan transkrip yang muncul terlambat. Tujuan proyek ini adalah caption streaming berbahasa Indonesia yang berjalan
di laptop biasa, dengan latensi rendah dan kata sementara yang jelas ditandai.

## Model dan pendekatan

| Komponen | Keterangan |
|---|---|
| Model dasar | `openai/whisper-small` (pretrained) |
| Fine-tuning | Whisper small di-fine-tune pada FLEURS bahasa Indonesia: 3 epoch, batch 8 x akumulasi 2, learning rate 1e-5, GPU T4 (waktu training 1.709 detik, sekitar 28,5 menit) |
| Inferensi | Model dikonversi ke CTranslate2 (`ct2-small-id`) dan dijalankan dengan faster-whisper (GPU float16, atau CPU int8) |
| Streaming | Audio masuk per chunk ke buffer. Tiap chunk baru, seluruh buffer ditranskripsi ulang (teks sementara / *partial*). Teks dikunci (*committed*) saat ada jeda hening setelah buffer minimal 6 detik, atau buffer mencapai 15 detik |

Teks final ditampilkan putih, teks sementara biru muda.

## Data

- **Latih dan evaluasi:** FLEURS (`google/fleurs`, `id_id`). Train 2.579 ujaran (9,09 jam), dev 350, test 687.
  Tidak ada kalimat test atau dev yang sama persis dengan kalimat train. Kata test di luar kosakata train sekitar 13,6%.
- **Noise:** DEMAND (kafetaria, ruang rapat, lalu lintas), dicampur pada SNR tertentu.
- Cek lisensi FLEURS dan DEMAND sebelum memakai ulang data atau hasilnya.

## Hasil

Evaluasi streaming memakai 50 ujaran dari split test, chunk 1 detik (kecuali disebutkan lain), pada GPU T4 Google Colab.

**Audio bersih (baseline)**

| Metrik | Pretrained | Fine-tuned |
|---|---|---|
| WER | 27,40% | **24,80%** |
| CER | 13,64% | **13,19%** |
| Latensi kata pertama | 1,40 s | **1,21 s** |
| RTF | 0,161 | **0,154** |

Evaluasi offline (non-streaming) pada 200 ujaran test: WER 18,08% menjadi 14,82% setelah fine-tuning.

**WER (%) per kondisi uji**

| Kondisi | Pretrained | Fine-tuned |
|---|---|---|
| Baseline | 27,40 | 24,80 |
| Kecepatan 0,8x | 39,01 | 25,25 |
| Kecepatan 1,3x | 33,26 | 31,34 |
| Noise kafetaria 20 dB | 27,51 | 27,28 |
| Noise kafetaria 10 dB | 27,51 | 23,45 |
| Noise kafetaria 5 dB | 36,98 | 29,09 |
| Noise ruang rapat 10 dB | 27,62 | 24,35 |
| Noise lalu lintas 10 dB | 26,04 | 22,21 |
| Chunk 0,5 s | 27,85 | 25,25 |
| Chunk 2,0 s | 26,04 | 23,11 |
| **Rata-rata** | 29,92 | **25,61** |

**Ukuran chunk (fine-tuned)**

| Chunk | WER | Latensi kata pertama | RTF |
|---|---|---|---|
| 0,5 s | 25,25% | 0,90 s | 0,285 |
| 1,0 s | 24,80% | 1,21 s | 0,154 |
| 2,0 s | 23,11% | 1,78 s | 0,086 |

Model fine-tuned lebih baik di semua 10 kondisi (selisih rata-rata sekitar 4,3 poin WER). Chunk yang lebih pendek
menurunkan latensi tetapi menaikkan RTF. Pada chunk 0,5 s, sebagian kecil pembaruan sempat lebih lambat dari audio
yang masuk (lag 0,4%).

Grafik dan data lengkap ada di `hearsight_outputs/results/` (`summary.csv`, `experiments_overview.png`,
`training_curves.png`, dan CSV per ujaran).

## Menjalankan aplikasi

Butuh Python 3.10 sampai 3.12 dan mikrofon.

**1. Ambil model fine-tuned lewat Git LFS.** File `model.bin` disimpan dengan Git LFS (sekitar 484 MB). Pasang
[Git LFS](https://git-lfs.com) sebelum clone:

```bash
git lfs install
git clone https://github.com/Matt-2006/HearSight.git
cd HearSight
git lfs pull
```

Tanpa LFS, `model.bin` hanya berupa file pointer kecil dan model fine-tuned tidak bisa dimuat.
Model juga ada di `hearsight_local/models/ct2-small-id/`.

**2. Jalankan.**

```bash
cd hearsight_local
# Windows: klik dua kali run.bat
# Linux/Mac:
bash run.sh
```

Skrip membuat environment, memasang dependensi (pertama kali saja), lalu membuka `http://localhost:8000`.

Cara manual:

```bash
cd hearsight_local
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python server.py                 # opsi: --port 8001  --no-browser
```

Buka lewat `localhost` (bukan alamat IP jaringan), karena browser memblokir mikrofon di alamat lain.
Klik **START**, izinkan mikrofon, lalu bicara. Klik **STOP** untuk melihat ringkasan sesi (RTF, latensi, persen lag, transkrip).

**Pengaturan di halaman:**

- **Model:** Whisper tiny, base, small (pretrained), atau model fine-tuned (muncul otomatis jika ada di `models/`).
- **Perangkat:** `auto` mencoba GPU (float16), lalu pindah ke CPU (int8).
- **Profil:**
  - *Sesuai eksperimen* (default): chunk 1,0 s, commit minimal 6 s, buffer maksimal 15 s. Sama dengan notebook, jadi angka di atas berlaku.
  - *Latensi rendah*: chunk 0,5 s, commit 3 s, buffer 8 s, decoding lebih ringan. Lebih cepat, tetapi belum dievaluasi.

Untuk mengukur RTF di laptop: pilih model fine-tuned, perangkat `cpu`, klik START, bicara beberapa kalimat, lalu STOP.
Catat juga spesifikasi laptop (CPU, RAM).

## Struktur repositori

```
HearSight_Experiment.ipynb     notebook Colab: data, EDA, fine-tuning, eksperimen streaming
hearsight_local/               aplikasi real-time lokal
  server.py                    server FastAPI + WebSocket
  hearsight/engine.py          mesin ASR streaming (dari notebook bagian 2.1)
  hearsight/session.py         sesi mikrofon (audio masuk -> engine, thread pekerja)
  web/                         halaman aplikasi (index.html, worklet.js)
  models/ct2-small-id/         model CTranslate2 hasil fine-tuning
  run.bat, run.sh              skrip menjalankan
hearsight_outputs/             hasil dari notebook
  best_model.json              model terpilih dan rata-rata metriknya
  results/                     ringkasan, grafik, CSV per ujaran, EDA
  models/                      log training, model fine-tuned (HF dan CTranslate2)
```

## Alur notebook

`HearSight_Experiment.ipynb` dijalankan di Google Colab (GPU T4), dari atas ke bawah:

1. Setup dan fungsi: engine streaming, pengubah kecepatan (FFmpeg `atempo`), pencampur noise, evaluasi.
2. Unduh data FLEURS dan DEMAND.
3. EDA: statistik per split, gender, cek kebocoran, kecepatan bicara, kata terbanyak, level energi.
4. Baseline: WER offline model pretrained.
5. Fine-tuning Whisper small, kurva training, WER sesudah, konversi ke CTranslate2.
6. Eksperimen streaming: baseline, kecepatan (0,8x dan 1,3x), noise (5 pengaturan), chunk (0,5 s dan 2,0 s).
7. Pemilihan model terbaik, disimpan di `best_model.json`.
8. Demo Gradio di Colab (versi awal). Aplikasi akhir ada di `hearsight_local/`.

## Batasan

- Hasil diukur pada **50 ujaran test** (887 kata, hanya **29 kalimat unik**, artinya sebagian kalimat muncul lebih dari sekali).
  Jumlahnya kecil, jadi selisih kecil antar kondisi sebaiknya dibaca sebagai indikasi, bukan kepastian.
- Split dev dan test FLEURS hanya berisi pembicara pria, sedangkan data latih campuran.
- Data berupa teks formal yang dibacakan, bukan percakapan spontan.
- Kecepatan bicara adalah **simulasi** (`atempo`), bukan bicara cepat yang alami.
- **RTF dan latensi diukur di GPU T4 Colab**, belum di laptop. Nilainya akan berbeda tergantung perangkat.
- WER streaming (24,8%, 50 ujaran) dan WER offline (14,8%, 200 ujaran) diukur pada subset dan cara yang berbeda, jadi keduanya tidak dibandingkan langsung.
- Belum ada pengujian ke pengguna nyata.

## Anggota Kelompok 10

| NIM | Nama |
|---|---|
| 2802389922 | Matthew Fitch Aurick |
| 2802389260 | Jayson Prasada Siswoyo |
| 2802394185 | Evan Chastya Pahan |
| 2802417314 | Haposan Emmanuel Tobias |
| 2802418992 | Christopher Li |
