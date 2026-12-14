"""Streaming mikrofon langsung untuk HearSight.

Browser mengirim audio lewat WebRTC (streamlit-webrtc). Frame audio masuk ke `MicSession.push()`
(dipanggil dari thread WebRTC), diubah ke 16 kHz mono, lalu ditampung. Thread pekerja terpisah
menjalankan `StreamingASR.step()` tiap kali audio baru sudah sepanjang satu chunk, jadi proses
inferensi tidak menahan penerimaan audio. Halaman Streamlit hanya membaca `snapshot()` untuk
menampilkan caption.
"""
from __future__ import annotations

import threading
import time

import numpy as np

from .engine import SAMPLE_RATE, StreamingASR, rms


class MicSession:
    """Satu sesi mikrofon. Objek ini dibuat sekali per sesi browser dan dipakai berulang."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.active = False
        self._asr: StreamingASR | None = None
        self._reset_state()

    # ------------------------------------------------------------------ status
    def _reset_state(self) -> None:
        self._pending: list[np.ndarray] = []
        self._pending_n = 0
        self._received = 0          # total sampel yang sudah diterima
        self._processed = 0         # total sampel yang sudah diproses engine
        self._ready_at = None       # kapan audio baru cukup untuk satu chunk
        self._onset: float | None = None
        self._steps: list[dict] = []
        self._resampler = None
        self._level = 0.0           # tingkat suara terakhir (RMS, dihaluskan)
        self._last_push = 0.0       # waktu terakhir audio masuk
        self._blocks = 0            # jumlah blok audio yang sudah masuk

    def begin(self, asr: StreamingASR, chunk_s: float) -> None:
        """Mulai sesi baru dengan engine `asr`. Sesi yang masih berjalan dihentikan dulu."""
        if self.active:
            self.end()
        with self._lock:
            self._reset_state()
            self._asr = asr
            asr.reset()
            self._chunk = max(int(chunk_s * SAMPLE_RATE), 1)
            self._chunk_s = chunk_s
            self._stop.clear()
            self.active = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def end(self) -> dict:
        """Hentikan sesi, proses sisa audio, dan kembalikan hasil akhir."""
        if not self.active:
            return self.snapshot()
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=30)
        with self._lock:
            leftover = np.concatenate(self._pending) if self._pending else np.zeros(0, np.float32)
            self._pending, self._pending_n = [], 0
            ready = self._ready_at or time.perf_counter()
        if len(leftover) >= int(0.2 * SAMPLE_RATE):      # sisa audio yang cukup berarti
            self._process(leftover, ready)
        self.active = False
        return self.snapshot()

    # ------------------------------------------------------------------ audio masuk
    def push(self, frames) -> None:
        """Dipanggil dari thread WebRTC dengan daftar av.AudioFrame. Jangan memakai st.* di sini."""
        if not self.active:
            return
        import av

        if self._resampler is None:
            self._resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        blocks = []
        for frame in frames:
            for out in self._resampler.resample(frame):
                pcm = out.to_ndarray().reshape(-1)
                blocks.append(pcm.astype(np.float32) / 32768.0)
        if not blocks:
            return
        block = np.concatenate(blocks)
        with self._lock:
            self._level = max(rms(block), self._level * 0.9)    # naik cepat, turun pelan
            self._last_push = time.perf_counter()
            self._blocks += 1
            if self._onset is None and self._asr is not None and rms(block) >= self._asr.silence_rms:
                self._onset = self._received / SAMPLE_RATE
            self._received += len(block)
            self._pending.append(block)
            self._pending_n += len(block)
            if self._pending_n >= self._chunk and self._ready_at is None:
                self._ready_at = time.perf_counter()
        if self._pending_n >= self._chunk:
            self._wake.set()

    # ------------------------------------------------------------------ pekerja
    def _worker(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(0.1)
            self._wake.clear()
            with self._lock:
                if self._pending_n < self._chunk:
                    continue
                block = np.concatenate(self._pending)
                self._pending, self._pending_n = [], 0
                ready = self._ready_at or time.perf_counter()
                self._ready_at = None
            self._process(block, ready)

    def _process(self, block: np.ndarray, ready_at: float) -> None:
        asr = self._asr
        asr.add_audio(block)
        committed, partial, infer = asr.step()
        latency = time.perf_counter() - ready_at       # dari audio siap sampai caption selesai
        with self._lock:
            self._processed += len(block)
            self._steps.append(dict(
                i=len(self._steps), t=self._processed / SAMPLE_RATE, committed=committed, partial=partial,
                infer=infer, latency=latency, buffer=len(asr.buffer) / SAMPLE_RATE, lag=infer > self._chunk_s))

    # ------------------------------------------------------------------ baca hasil
    def snapshot(self) -> dict:
        with self._lock:
            last = self._steps[-1] if self._steps else None
            return dict(
                steps=list(self._steps),
                committed=last["committed"] if last else "",
                partial=last["partial"] if last else "",
                audio_sec=self._received / SAMPLE_RATE,
                onset=self._onset or 0.0,
                text=self._asr.full_text() if self._asr is not None else "",
                backlog_sec=self._pending_n / SAMPLE_RATE,
                level=self._level,
                receiving=self._blocks > 0 and time.perf_counter() - self._last_push < 1.0,
                blocks=self._blocks,
            )
