"""The MCP server: exposes the ear's tools to Claude and other MCP clients."""

from __future__ import annotations

try:  # mcp >= 2
    from mcp.server.mcpserver import Image
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server
    from mcp.server.fastmcp import Image

from . import __version__

ANALYSIS_SR = 22050
MAX_ANALYZE_SECONDS = 600.0

mcp = _Server(
    "ear",
    instructions=(
        "These tools let you listen to audio files on the user's computer. "
        "Pass an absolute file path. Typical flow: `audio_info` for a quick look; "
        "`listen` to transcribe speech; `analyze` for loudness, rhythm/tempo, pitch, key, "
        "spectrum and plain-language hints; `melody` for the note sequence; `spectrogram` "
        "to SEE the sound as an image (waveform + mel spectrogram + pitch line). "
        "Heuristic hints are guesses: say so when you relay them. For long files, use "
        "`start`/`duration` to focus on a section."
    ),
)


@mcp.tool()
def audio_info(path: str) -> dict:
    """Quick facts about an audio file: duration, sample rate, channels, format.

    Args:
        path: Absolute path to an audio (or video) file.
    """
    from . import audio

    return audio.info(path).as_dict()


@mcp.tool()
def listen(path: str, language: str | None = None, model: str | None = None,
           word_timestamps: bool = False, start: float = 0.0,
           duration: float | None = None, mode: str = "auto") -> dict:
    """Transcribe the speech or sung lyrics in an audio file (local Whisper, offline after first download).

    Args:
        path: Absolute path to the audio file.
        language: ISO code like "en", "tr", "de". Omit to auto-detect.
        model: Whisper size: tiny, base, small (default), medium, large-v3, large-v3-turbo.
            Bigger = more accurate but slower; first use of a size downloads it.
        word_timestamps: Include per-word timings and confidence.
        start: Seconds to skip from the beginning.
        duration: Seconds to transcribe (omit for the rest of the file).
        mode: "speech" (recordings of people talking), "music" (singing over instruments),
            or "auto" (default: tries speech, switches to music if most audio was filtered out).
    """
    from .transcribe import transcribe

    return transcribe(path, language=language, model=model, word_timestamps=word_timestamps,
                      start=start, duration=duration, mode=mode)


@mcp.tool()
def analyze(path: str, start: float = 0.0, duration: float | None = None) -> dict:
    """Measure what a sound is like: loudness and dynamics, silences, tempo and beat,
    pitch range and common notes, musical key, frequency balance, plus plain-language hints.

    Args:
        path: Absolute path to the audio file.
        start: Seconds to skip from the beginning.
        duration: Seconds to analyze (default: up to 600 s from `start`).
    """
    from . import analysis, audio

    dur = MAX_ANALYZE_SECONDS if duration is None else min(duration, MAX_ANALYZE_SECONDS)
    y, sr = audio.load(path, sr=ANALYSIS_SR, offset=start, duration=dur)
    result = {"file": audio.info(path).as_dict(), "window": {"start_s": start, "duration_s": round(len(y) / sr, 2)}}
    result.update(analysis.analyze(y, sr))
    return result


@mcp.tool()
def melody(path: str, start: float = 0.0, duration: float = 30.0) -> dict:
    """Extract the melody as a list of notes (name, start, length, tuning in cents).
    Works best on a single voice or instrument; chords and full mixes give the dominant line.

    Args:
        path: Absolute path to the audio file.
        start: Seconds to skip from the beginning.
        duration: Seconds to process (max 120).
    """
    from . import analysis, audio

    y, sr = audio.load(path, sr=ANALYSIS_SR, offset=start, duration=min(duration, 120.0))
    out = analysis.melody(y, sr)
    for n in out["notes"]:
        n["start_s"] = round(n["start_s"] + start, 3)
    return out


@mcp.tool()
def spectrogram(path: str, start: float = 0.0, duration: float | None = 30.0,
                with_pitch: bool = True) -> list:
    """Render the sound as an image you can look at: waveform on top, mel spectrogram below
    (time left-to-right, pitch bottom-to-top, brightness = loudness), with the pitch line in cyan.

    Args:
        path: Absolute path to the audio file.
        start: Seconds to skip from the beginning.
        duration: Seconds to draw (default 30; omit/null for the whole file, max 600).
        with_pitch: Overlay the detected pitch contour (only for clips up to 120 s).
    """
    from pathlib import Path

    from . import audio, plots

    dur = MAX_ANALYZE_SECONDS if duration is None else min(duration, MAX_ANALYZE_SECONDS)
    y, sr = audio.load(path, sr=ANALYSIS_SR, offset=start, duration=dur)
    seconds = len(y) / sr
    title = f"{Path(path).name}  [{start:.1f}s - {start + seconds:.1f}s]"
    png = plots.spectrogram_png(y, sr, title=title, offset=start, with_pitch=with_pitch)
    caption = (f"Spectrogram of {Path(path).name}, {start:.1f}s to {start + seconds:.1f}s. "
               "Horizontal bands = sustained tones/harmonics; vertical streaks = clicks, drum hits "
               "or consonants; diffuse haze = noise; dark gaps = silence.")
    return [caption, Image(data=png, format="png")]


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="mcp-ear", description="An ear for AI assistants (MCP server).")
    parser.add_argument("--version", action="version", version=f"mcp-ear {__version__}")
    parser.parse_args()

    import logging
    import os

    # stdout is the MCP channel; keep stderr readable too
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    for noisy in ("httpx", "huggingface_hub", "faster_whisper", "numba"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    mcp.run()


if __name__ == "__main__":
    main()
