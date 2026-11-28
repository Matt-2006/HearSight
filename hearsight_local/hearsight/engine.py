"""Engine ASR streaming HearSight (dipindahkan dari notebook, bagian 2.1).

Audio masuk per chunk ke buffer; seluruh buffer ditranskripsi ulang di tiap chunk baru
(hasil sementara = *partial*). Saat buffer cukup panjang dan ada jeda hening, atau
buffer terlalu panjang, hasilnya dikunci (*committed*) dan buffer dikosongkan.
"""
from __future__ import annotations

import importlib.util
import io
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

SAMPLE_RATE = 16000
SILENCE_RMS = 0.01
MIN_COMMIT_SEC = 6.0      # buffer minimal sebelum boleh dikunci saat ada jeda (setelan eksperimen)
MAX_BUFFER_SEC = 15.0     # batas keras, buffer dikunci paksa


def has_faster_whisper() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def rms(audio: np.ndarray) -> float:
    return 0.0 if len(audio) == 0 else float(np.sqrt(np.mean(audio ** 2)))


# ----------------------------------------------------------------------------- model
def load_model(model_path: str = "small", device: str = "auto"):
    """Muat model faster-whisper. 'auto' = coba GPU (float16), jatuh ke CPU (int8).

    Return: (model, device_dipakai, compute_type)
    """
    from faster_whisper import WhisperModel

    attempts = {"auto": [("cuda", "float16"), ("cpu", "int8")],
                "cuda": [("cuda", "float16"), ("cpu", "int8")],
                "cpu": [("cpu", "int8")]}[device]
    last_err = None
    for dev, compute in attempts:
        try:
            model = WhisperModel(model_path, device=dev, compute_type=compute,
                                 cpu_threads=min(os.cpu_count() or 4, 8))
            list(model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), language="id")[0])  # warm-up
            return model, dev, compute
        except Exception as e:  # noqa: BLE001 - error CUDA kadang baru muncul saat transcribe pertama
            last_err = e
    raise RuntimeError(f"Gagal memuat model '{model_path}': {last_err}")


# ----------------------------------------------------------------------------- audio
def load_audio(data: bytes) -> np.ndarray:
    """Bytes file audio (wav/mp3/flac/ogg/m4a) -> float32 mono 16 kHz."""
    if has_faster_whisper():
        from faster_whisper.audio import decode_audio

        return decode_audio(io.BytesIO(data), sampling_rate=SAMPLE_RATE).astype(np.float32)
    import soundfile as sf
    from scipy.signal import resample_poly

    x, sr = sf.read(io.BytesIO(data), dtype="float32")
    x = x.mean(axis=1) if x.ndim > 1 else x
    if sr != SAMPLE_RATE:
        g = math.gcd(int(sr), SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    return x


def speech_onset(audio: np.ndarray, threshold: float = SILENCE_RMS, win: float = 0.1) -> float:
    """Detik pertama ketika energi audio melewati ambang hening."""
    n = int(win * SAMPLE_RATE)
    for i in range(0, max(len(audio) - n, 1), n):
        if rms(audio[i:i + n]) >= threshold:
            return i / SAMPLE_RATE
    return 0.0


# ----------------------------------------------------------------------------- engine
class StreamingASR:
    def __init__(self, model, language: str = "id", silence_rms: float = SILENCE_RMS,
                 min_commit_sec: float = MIN_COMMIT_SEC, max_buffer_sec: float = MAX_BUFFER_SEC,
                 fast: bool = False):
        # fast=True: decoding lebih ringan (tanpa timestamp, prompt pendek) untuk latensi lebih rendah.
        # fast=False: sama persis dengan setelan eksperimen di notebook.
        self.fast = fast
        self.model, self.language = model, language
        self.silence_rms, self.min_commit_sec, self.max_buffer_sec = silence_rms, min_commit_sec, max_buffer_sec
        self.reset()

    def reset(self) -> None:
        self.buffer = np.zeros(0, dtype=np.float32)
        self.committed_text = ""
        self.current_text = ""

    def add_audio(self, chunk: np.ndarray) -> None:
        self.buffer = np.concatenate([self.buffer, chunk.astype(np.float32)])

    def _transcribe(self) -> str:
        prompt = self.committed_text[-(80 if self.fast else 200):] if self.committed_text else None
        extra = dict(without_timestamps=True, best_of=1) if self.fast else {}
        segments, _ = self.model.transcribe(
            self.buffer, language=self.language, beam_size=1, temperature=0.0,
            condition_on_previous_text=False, initial_prompt=prompt, **extra,
        )
        return "".join(seg.text for seg in segments).strip()

    def step(self) -> tuple[str, str, float]:
        """Proses buffer saat ini -> (committed, partial, waktu_inferensi_detik)."""
        start = time.perf_counter()
        buffer_sec = len(self.buffer) / SAMPLE_RATE
        if rms(self.buffer) < self.silence_rms:
            self.current_text = ""
            if buffer_sec > 3.0:
                self.buffer = self.buffer[-SAMPLE_RATE:]
        else:
            self.current_text = self._transcribe()
            tail = self.buffer[-int(0.5 * SAMPLE_RATE):]
            pause = rms(tail) < self.silence_rms
            if (buffer_sec >= self.min_commit_sec and pause) or buffer_sec >= self.max_buffer_sec:
                self._commit()
        return self.committed_text, self.current_text, time.perf_counter() - start

    def _commit(self) -> None:
        if self.current_text:
            self.committed_text = (self.committed_text + " " + self.current_text).strip()
        self.current_text = ""
        self.buffer = np.zeros(0, dtype=np.float32)

    def full_text(self) -> str:
        return (self.committed_text + " " + self.current_text).strip()


# ----------------------------------------------------------------------------- loop streaming
@dataclass
class StreamResult:
    steps: list[dict] = field(default_factory=list)
    text: str = ""
    audio_sec: float = 0.0
    onset: float = 0.0

    @property
    def infer_total(self) -> float:
        return sum(s["infer"] for s in self.steps)

    @property
    def rtf(self) -> float:
        return self.infer_total / self.audio_sec if self.audio_sec else 0.0

    @property
    def first_word_latency(self) -> float | None:
        for s in self.steps:
            if s["partial"] or s["committed"]:
                return max(s["t"] + s["infer"] - self.onset, 0.0)
        return None


def stream(engine: StreamingASR, audio: np.ndarray, chunk_s: float = 1.0, realtime: bool = False):
    """Generator: umpankan audio per chunk, yield dict untuk tiap pembaruan caption."""
    engine.reset()
    size = max(int(chunk_s * SAMPLE_RATE), 1)
    for i, start in enumerate(range(0, len(audio), size)):
        chunk = audio[start:start + size]
        engine.add_audio(chunk)
        committed, partial, infer = engine.step()
        t = (start + len(chunk)) / SAMPLE_RATE
        yield dict(i=i, t=t, committed=committed, partial=partial, infer=infer,
                   buffer=len(engine.buffer) / SAMPLE_RATE, lag=infer > chunk_s)
        if realtime and infer < chunk_s:
            time.sleep(chunk_s - infer)
