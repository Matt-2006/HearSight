"""Satu sesi mikrofon langsung untuk HearSight.

Audio 16 kHz mono (int16) masuk lewat `push_pcm16()` (dipanggil dari WebSocket), ditampung, lalu thread pekerja
menjalankan `StreamingASR.step()` tiap kali audio baru sudah sepanjang satu chunk. Inferensi berjalan di thread
terpisah, jadi penerimaan audio tidak tertahan. Server hanya membaca `snapshot()` untuk dikirim ke browser.
"""
from __future__ import annotations

import threading
import time

import numpy as np

from .engine import SAMPLE_RATE, StreamingASR, rms


class Session:
    def __init__(self, asr: StreamingASR, chunk_s: float) -> None:
        self._asr = asr
        self._chunk_s = chunk_s
        self._chunk = max(int(chunk_s * SAMPLE_RATE), 1)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.active = False
        self._pending: list[np.ndarray] = []
        self._pending_n = 0
        self._received = 0
        self._processed = 0
        self._ready_at: float | None = None
        self._onset: float | None = None
        self._steps: list[dict] = []

    # ------------------------------------------------------------------ kontrol
    def start(self) -> None:
        self._asr.reset()
        self.active = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def end(self, flush: bool = True) -> dict:
        """Hentikan sesi. Dengan flush=True sisa audio diproses dulu. Kembalikan snapshot akhir."""
        if not self.active:
            return self.snapshot()
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=30)
        if flush:
            with self._lock:
                leftover = np.concatenate(self._pending) if self._pending else np.zeros(0, np.float32)
                self._pending, self._pending_n = [], 0
                ready = self._ready_at or time.perf_counter()
            if len(leftover) >= int(0.2 * SAMPLE_RATE):
                self._process(leftover, ready)
        self.active = False
        return self.snapshot()

    # ------------------------------------------------------------------ audio masuk
    def push_pcm16(self, data: bytes) -> None:
        if not self.active or len(data) < 2:
            return
        block = np.frombuffer(data[: len(data) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
        with self._lock:
            if self._onset is None and rms(block) >= self._asr.silence_rms:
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
            self._wake.wait(0.05)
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
        latency = time.perf_counter() - ready_at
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
                latency=last["latency"] if last else None,
                audio_sec=self._received / SAMPLE_RATE,
                onset=self._onset or 0.0,
                text=self._asr.full_text(),
                backlog_sec=self._pending_n / SAMPLE_RATE,
            )
