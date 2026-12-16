"""One short-window transcription interface for local and authorized UMN audio."""

from pathlib import Path
from typing import Protocol

from .audio import Recognizer, load_audio
from .io_utils import digest, read_csv, read_json
from .remote import RemoteError


class TranscriptionProvider(Protocol):
    def transcribe(self, clip: dict) -> tuple[str, dict]: ...


def checked(clip):
    p = Path(clip["path"])
    if digest(p) != clip["sha256"]:
        raise ValueError("Input recording hash mismatch")
    return p


class Whisper:
    def __init__(self, settings):
        config = read_json("experiments/study.json")["asr"]
        if settings["model"] != config["model"]:
            raise ValueError("Whisper checkpoint mismatch")
        self.model = Recognizer(config)
        self.identifier = config["model"]

    def transcribe(self, clip):
        samples = load_audio(checked(clip))
        text, ms = self.model.transcribe(samples)
        return text, dict(
            model=self.identifier,
            asr_ms=ms,
            estimated_usd=0,
            attempts=0,
            usage={},
            cached=False,
        )


class Cloud:
    def __init__(self, settings, gateway, config):
        self.settings = settings
        self.gateway = gateway
        self.config = config
        self.ready = False

    def _send(self, clip, cache):
        p = checked(clip)
        if p.resolve().parent != Path("data/audio").resolve() or not clip[
            "corpus"
        ].startswith("CSD-"):
            raise ValueError(
                "This experiment is limited to the licensed CSD input directory"
            )
        return self.gateway.transcribe(
            self.settings["model"],
            self.settings["route"],
            p.read_bytes(),
            int(clip["seconds"]),
            self.config["language"],
            self.config["audio_prompt"],
            use_cache=cache,
        )

    def probe(self, discovery):
        model = self.settings["model"]
        required = (
            "audio_transcription"
            if self.settings["route"] == "transcriptions"
            else "chat"
        )
        if discovery["modes"].get(model) != required:
            raise RemoteError("Model missing or incompatible with requested endpoint")
        clip = next(
            x
            for x in read_csv("data/manifest.csv")
            if x["clip"] == self.gateway.cfg["probe_clip"] and x["split"] == "dev"
        )
        raw, meta = self._send(clip, False)
        if not raw:
            raise RemoteError("Empty transcription on development probe", meta)
        self.ready = True
        return dict(
            clip=clip["clip"], sha256=clip["sha256"], transcript=raw, metadata=meta
        )

    def transcribe(self, clip):
        if not self.ready:
            raise RemoteError("Audio probe required")
        return self._send(clip, True)


def provider(name, config, gateway=None) -> TranscriptionProvider:
    settings = config["available"][name]
    if settings["route"] == "local":
        return Whisper(settings)
    if settings["route"] in ("transcriptions", "audio_chat") and gateway is not None:
        return Cloud(settings, gateway, config)
    raise ValueError("Unknown provider or missing UMN client")
