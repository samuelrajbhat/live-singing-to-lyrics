"""Short-window PortAudio capture, resampling through PyAV and local Whisper."""

import time
from pathlib import Path

import numpy as np
import soundfile as sf

from .fetch import MODEL, WEIGHTS
from .io_utils import digest

RATE = 16000


def load_audio(file):
    from faster_whisper.audio import decode_audio

    audio = decode_audio(
        str(file) if isinstance(file, Path) else file, sampling_rate=RATE
    )
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Invalid or empty audio")
    return audio


def microphone(seconds, device=None):
    import sounddevice as sd

    if not 0 < seconds <= 60:
        raise ValueError("Window must be between 0 and 60 seconds")
    sd.check_input_settings(device=device, samplerate=RATE, channels=1, dtype="float32")
    with sd.InputStream(
        device=device, channels=1, dtype="float32", samplerate=RATE
    ) as stream:
        samples, overflow = stream.read(round(seconds * RATE))
    if overflow or not np.isfinite(samples).all():
        raise RuntimeError("Audio lost during capture. Please retry.")
    return samples[:, 0].copy()


def save_audio(path, audio):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, RATE, subtype="PCM_16")


def noisy(samples, db, seed):
    """Add white noise at full-window RMS SNR, applying common peak attenuation."""
    noise = np.random.default_rng(seed).normal(size=len(samples))

    def rms(x):
        return np.sqrt(np.mean(np.square(x, dtype=np.float64)))

    if not rms(samples):
        raise ValueError("Silent source")
    mixture = samples + noise * (rms(samples) / rms(noise)) * 10 ** (-db / 20)
    scale = max(1.0, float(np.max(np.abs(mixture))) / 0.999)
    return (mixture / scale).astype(np.float32), scale


class Recognizer:
    def __init__(self, cfg):
        from faster_whisper import WhisperModel

        self.cfg = cfg
        if any(digest(MODEL / name) != value for name, value in WEIGHTS.items()):
            raise ValueError("Model mismatch, run python -m src.fetch --model-only")
        start = time.perf_counter()
        self.model = WhisperModel(
            str(MODEL),
            local_files_only=True,
            **{k: cfg[k] for k in ("device", "compute_type", "cpu_threads")},
        )
        self.load_ms = 1000 * (time.perf_counter() - start)

    def transcribe(self, samples):
        start = time.perf_counter()
        segments, _ = self.model.transcribe(samples, **self.cfg["decode"])
        transcript = "".join(segment.text for segment in segments).strip()
        return transcript, 1000 * (time.perf_counter() - start)
