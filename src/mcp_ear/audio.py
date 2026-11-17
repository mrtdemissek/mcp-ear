"""Loading audio from disk.

soundfile handles wav/flac/ogg (and mp3 with recent libsndfile). Anything else
(m4a, aac, opus, webm, mp4 video...) is decoded through ffmpeg if it is installed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class AudioLoadError(Exception):
    """Raised when a file cannot be found or decoded."""


@dataclass
class AudioInfo:
    path: str
    duration_s: float
    sample_rate: int
    channels: int
    format: str
    decoder: str

    def as_dict(self) -> dict:
        return {
            "path": self.path,
            "duration_s": round(self.duration_s, 3),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "format": self.format,
            "decoder": self.decoder,
        }


def resolve(path: str) -> Path:
    p = Path(path).expanduser()
    if not p.is_file():
        raise AudioLoadError(f"File not found: {p}")
    return p.resolve()


def _ffprobe(p: Path) -> AudioInfo:
    exe = shutil.which("ffprobe")
    if not exe:
        raise AudioLoadError(
            f"Cannot read {p.name}: its format needs ffmpeg/ffprobe, which is not installed. "
            "Install ffmpeg (https://ffmpeg.org/download.html) or convert the file to WAV."
        )
    out = subprocess.run(
        [exe, "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=sample_rate,channels,codec_name:format=duration,format_name",
         "-of", "json", str(p)],
        capture_output=True, text=True,
    )
    if out.returncode != 0:
        raise AudioLoadError(f"ffprobe could not read {p.name}: {out.stderr.strip()}")
    data = json.loads(out.stdout or "{}")
    streams = data.get("streams") or []
    if not streams:
        raise AudioLoadError(f"{p.name} has no audio stream.")
    s = streams[0]
    fmt = data.get("format", {})
    return AudioInfo(
        path=str(p),
        duration_s=float(fmt.get("duration") or 0.0),
        sample_rate=int(s.get("sample_rate") or 0),
        channels=int(s.get("channels") or 0),
        format=f"{fmt.get('format_name', '?')}/{s.get('codec_name', '?')}",
        decoder="ffmpeg",
    )


def info(path: str) -> AudioInfo:
    p = resolve(path)
    try:
        import soundfile as sf

        i = sf.info(str(p))
        return AudioInfo(str(p), float(i.duration), int(i.samplerate), int(i.channels),
                         f"{i.format}/{i.subtype}", "soundfile")
    except Exception:
        return _ffprobe(p)


def _ffmpeg_decode(p: Path, sr: int, mono: bool, offset: float, duration: float | None) -> np.ndarray:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise AudioLoadError(
            f"Cannot decode {p.name}: install ffmpeg or convert the file to WAV."
        )
    cmd = [exe, "-nostdin", "-v", "error"]
    if offset > 0:
        cmd += ["-ss", f"{offset}"]
    if duration is not None:
        cmd += ["-t", f"{duration}"]
    channels = 1 if mono else 2
    cmd += ["-i", str(p), "-vn", "-f", "f32le", "-acodec", "pcm_f32le",
            "-ac", str(channels), "-ar", str(sr), "-"]
    out = subprocess.run(cmd, capture_output=True)
    if out.returncode != 0:
        raise AudioLoadError(f"ffmpeg could not decode {p.name}: {out.stderr.decode(errors='replace').strip()}")
    y = np.frombuffer(out.stdout, dtype=np.float32)
    if not mono:
        y = y.reshape(-1, 2).T
    return y.copy()


def load(path: str, sr: int = 22050, mono: bool = True, offset: float = 0.0,
         duration: float | None = None) -> tuple[np.ndarray, int]:
    """Load (a slice of) an audio file as float32, resampled to `sr`.

    Returns (samples, sr). Mono gives shape (n,), stereo gives (channels, n).
    """
    p = resolve(path)
    offset = max(0.0, float(offset or 0.0))
    y = None
    try:
        import soundfile as sf

        i = sf.info(str(p))
        start = int(offset * i.samplerate)
        stop = None if duration is None else start + int(duration * i.samplerate)
        data, file_sr = sf.read(str(p), start=start, stop=stop, dtype="float32", always_2d=True)
        y = data.T  # (channels, n)
        if mono:
            y = y.mean(axis=0)
        if file_sr != sr:
            import librosa

            y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    except AudioLoadError:
        raise
    except Exception:
        y = _ffmpeg_decode(p, sr, mono, offset, duration)

    y = np.ascontiguousarray(y, dtype=np.float32)
    if y.size == 0:
        raise AudioLoadError(
            f"No audio samples in {p.name} for the requested range (offset={offset}s)."
        )
    return y, sr
