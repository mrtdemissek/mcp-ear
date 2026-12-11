"""Live listening: record a few seconds from the default microphone to a WAV file."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path


def record(seconds: float = 10.0, path: str | None = None, sr: int = 16000) -> dict:
    try:
        import sounddevice as sd
    except ModuleNotFoundError as e:
        raise RuntimeError(
            "Live recording needs the optional 'sounddevice' package: pip install \"mcp-ear[mic]\" "
            "(or pip install sounddevice)."
        ) from e
    except OSError as e:  # installed, but the PortAudio system library is missing
        raise RuntimeError(
            f"sounddevice is installed but can't load PortAudio ({e}). On Linux install it with "
            "e.g. `sudo apt install libportaudio2`; on Windows/macOS reinstall sounddevice."
        ) from e
    import soundfile as sf

    seconds = float(min(max(seconds, 1.0), 120.0))
    if path is None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = str(Path(tempfile.gettempdir()) / f"mcp-ear-mic-{stamp}.wav")
    try:
        device = sd.query_devices(kind="input")
    except Exception as e:
        raise RuntimeError(f"No microphone available: {e}") from e
    data = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    sf.write(path, data, sr)
    peak = float(abs(data).max()) if data.size else 0.0
    return {
        "path": path,
        "seconds": seconds,
        "device": device.get("name") if isinstance(device, dict) else str(device),
        "peak_level": round(peak, 3),
        "note": "Nearly silent: is the microphone muted or blocked by OS permissions?" if peak < 0.003 else None,
    }
