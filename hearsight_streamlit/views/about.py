import streamlit as st

from hearsight import data
from hearsight.theme import callout, footer, section, _h

st.markdown(_h('<div class="hs-eyebrow">Tentang</div><h1 class="hs-title" style="font-size:44px">HearSight</h1>'
               '<div class="hs-sub">Sistem speech recognition streaming untuk Bahasa Indonesia yang berjalan lokal: '
               'tanpa API eksternal, dengan caption yang diperbarui terus saat orang berbicara.</div>'), unsafe_allow_html=True)

c1, c2 = st.columns(2)
with c1:
    section("Istilah metrik")
    st.markdown("""
| Metrik | Arti |
|---|---|
| **WER** | Word Error Rate — (substitusi + deletion + insertion) ÷ jumlah kata acuan |
| **CER** | Sama seperti WER, tetapi per karakter |
| **Latensi per update** | Waktu inferensi satu pembaruan transkripsi |
| **Latensi kata pertama** | Dari mulai bicara sampai teks pertama muncul |
| **RTF** | Total waktu proses ÷ durasi audio. **< 1** berarti sanggup real-time |
| **Lag %** | Persentase update yang lebih lama dari ukuran chunk |
""")
with c2:
    section("Teknologi")
    st.markdown("""
- **Model:** OpenAI Whisper-small, fine-tuned (Hugging Face Transformers)
- **Inferensi:** faster-whisper · CTranslate2 (float16 / int8)
- **Data:** Google FLEURS `id_id`, noise DEMAND, kecepatan via FFmpeg `atempo`
- **Evaluasi:** WER, CER, latensi, RTF (audio diumpan per chunk)
- **Antarmuka:** Streamlit + Plotly · streaming mikrofon lewat streamlit-webrtc
""")

section("Menjalankan aplikasi")
st.code("""pip install -r requirements.txt
streamlit run app.py""", language="bash")
ft = data.finetuned_dir()
st.markdown(callout(
    "<b>Model fine-tuned</b> " + (f"terdeteksi di <code>models/{ft.name}</code> dan tersedia di Live Demo." if ft else
    "belum ada di folder <code>models/</code>. Salin folder <code>ct2-small-id</code> dari Google Drive (<code>hearsight_outputs/models/</code>) "
    "ke <code>models/</code>, lalu muat ulang — Live Demo otomatis menampilkannya. Tanpa itu, Live Demo memakai Whisper-small asli."),
    "green" if ft else "amber"), unsafe_allow_html=True)

section("Keterbatasan")
st.markdown("""
- Tiap kondisi eksperimen hanya 50 ujaran test, sehingga selisih kecil antarmodel belum tentu signifikan secara statistik.
- Kecepatan bicara adalah **simulasi** (`atempo`), bukan ucapan cepat yang alami.
- Latensi dan RTF dalam laporan diukur di GPU Colab T4; hasil di perangkat lain akan berbeda.
- Live Demo punya tiga sumber: **mikrofon langsung** (WebRTC, audio diproses sambil berbicara), rekaman, dan unggahan berkas. Pada ketiganya engine yang dipakai sama dengan evaluasi di notebook. Angka latensi di notebook berasal dari audio yang disimulasikan per chunk, bukan dari mikrofon sungguhan.
""")
footer()
