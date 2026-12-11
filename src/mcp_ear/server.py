"""The MCP server: exposes the ear's tools to Claude and other MCP clients."""

from __future__ import annotations

import functools

try:  # mcp >= 2
    from mcp.server.mcpserver import Image
    from mcp.server.mcpserver import MCPServer as _Server
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server
    from mcp.server.fastmcp import Image
    from mcp.server.fastmcp.exceptions import ToolError

from . import __version__

ANALYSIS_SR = 22050
MAX_ANALYZE_SECONDS = 600.0

mcp = _Server(
    "ear",
    instructions=(
        "These tools are your ears: they let you listen to audio files on the user's computer "
        "(pass an absolute path). Start with `perceive` to hear a file the way a person would: "
        "the gist, anything alarming, which sounds occur when (dog, cat, engine, car passing, wind, "
        "door, glass...), the voice (emotion, energy, hoarse/tired/ill-sounding cues) and words, "
        "music mood, background, how it feels (loud, sharp, harsh, pleasant) and where it is "
        "(room, left/right, approaching). Then go deeper: `identify_sounds` for the full sound "
        "timeline, `find_sound` to check whether/when a specific sound occurs, `hear_voice` for "
        "how someone sounds (optionally against a recording of their normal voice), `listen` for "
        "an exact transcript, `analyze`/`melody` for music and acoustics, `spectrogram` to SEE "
        "the sound. `record` captures the microphone if the user asks you to listen live. "
        "Model labels and emotion readings are uncertain: relay them as impressions, mention "
        "ambiguity ('or_maybe'), and never present voice cues as a medical diagnosis. "
        "For long files use `start`/`duration`."
    ),
)


def _tool(fn):
    """Register a tool whose expected failures (missing file, unreadable format, missing optional
    package, failed model download) reach the model as a readable message, not a bare crash."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ToolError:
            raise
        except Exception as e:
            from .audio import AudioLoadError

            if isinstance(e, (AudioLoadError, OSError, RuntimeError, ValueError, LookupError)):
                raise ToolError(str(e)) from e
            raise

    return mcp.tool()(wrapper)


@_tool
def audio_info(path: str) -> dict:
    """Quick facts about an audio file: duration, sample rate, channels, format.

    Args:
        path: Absolute path to an audio (or video) file.
    """
    from . import audio

    return audio.info(path).as_dict()


@_tool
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


@_tool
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


@_tool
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


@_tool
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


def _load16(path: str, start: float, duration: float | None):
    from . import audio

    dur = MAX_ANALYZE_SECONDS if duration is None else min(duration, MAX_ANALYZE_SECONDS)
    y, _ = audio.load(path, sr=16000, offset=start, duration=dur)
    return y


@_tool
def perceive(path: str, start: float = 0.0, duration: float | None = 60.0, words: bool = True,
             baseline_path: str | None = None, whisper_model: str | None = None) -> dict:
    """Listen like a person: the full picture of what is in a recording, in the order human
    attention works. Returns `narrative` (read this first) plus the details:
    - scene: what makes the sound (521 everyday sound classes: speech, laughter, crying, cough,
      dog, cat, birds, car, motorcycle, engine, siren, wind, rain, door, glass, music...), when,
      the acoustic space, and what demands attention (alarms, screams, breaking glass, knocks)
    - voice (if someone speaks): emotion, energy, intonation, pace, voice condition (hoarse,
      breathy, strained, tired, whispering, illness cues) and the words (Whisper)
    - music (if any): mood, style, instruments, tempo, key
    - background vs foreground, sudden startling moments
    - feel: perceived loudness, sharpness, roughness, fluctuation, tonality, pleasantness
    - space: room reverberation, left/right direction and movement (stereo), approaching /
      receding / passing by (Doppler)

    Args:
        path: Absolute path to an audio or video file.
        start: Seconds to skip from the beginning.
        duration: Seconds to listen to (default 60, max 600; null = up to 600).
        words: Also transcribe speech (slower; first use downloads the Whisper model).
        baseline_path: Optional recording of the same speaker's normal voice, so the voice is
            judged against how they usually sound.
        whisper_model: Whisper size for the words (default: MCP_EAR_WHISPER_MODEL or small).
    """
    from .listener import perceive as _perceive

    return _perceive(path, start=start, duration=duration, words=words,
                     baseline_path=baseline_path, whisper_model=whisper_model)


@_tool
def identify_sounds(path: str, start: float = 0.0, duration: float | None = None) -> dict:
    """What is making the sound? Recognizes 521 everyday sound classes (AudioSet/YAMNet):
    human (speech, laughter, crying, cough, sneeze, footsteps...), animals (dog bark, cat
    meow/purr, birds, insects...), vehicles (car, motorcycle, truck, engine idling/revving,
    car passing by, horn, siren...), nature (wind, rain, thunder, water, fire), household
    (door, sliding door, knock, doorbell, dishes, water tap, vacuum...), alarms, tools,
    glass, impacts, music genres and instruments. Returns main sounds, a timeline with
    confidence, alternatives for ambiguous sounds ('or_maybe'), category shares, the acoustic
    space (indoors/outdoors) and the sounds that demand attention.

    Args:
        path: Absolute path to the audio file.
        start: Seconds to skip from the beginning.
        duration: Seconds to analyze (default: up to 600 s).
    """
    from . import sounds, yamnet

    y = _load16(path, start, duration)
    times, scores, _ = yamnet.classify(y)
    out = {"window": {"start_s": start, "duration_s": round(len(y) / 16000, 2)}}
    out.update(sounds.summarize(times, scores, offset=start))
    out["note"] = ("Each label covers a ~1 s window. Confidence is the model's score (0-1); "
                   "0.2-0.4 is a weak hint, above 0.5 is fairly sure.")
    return out


@_tool
def find_sound(path: str, sounds: list[str], start: float = 0.0, duration: float | None = None) -> dict:
    """Check whether and when specific sounds occur, e.g. ["Dog", "Glass", "Door", "Cough"].
    Names are matched against the 521 AudioSet class names (English; partial matches work, so
    "door" finds Door and Sliding door, "dog" finds Dog, Whimper (dog)...). If a name isn't a known class (e.g. "window
    opening"), suggestions are returned: try related ones like "Sliding door", "Squeak",
    "Creak" or "Wind".

    Args:
        path: Absolute path to the audio file.
        sounds: Sound names to look for.
        start: Seconds to skip from the beginning.
        duration: Seconds to search (default: up to 600 s).
    """
    from . import sounds as snd
    from . import yamnet

    y = _load16(path, start, duration)
    times, scores, _ = yamnet.classify(y)
    return snd.find(times, scores, list(sounds), offset=start)


@_tool
def hear_voice(path: str, start: float = 0.0, duration: float | None = 120.0,
               baseline_path: str | None = None) -> dict:
    """How does the speaker sound? Emotion (angry, happy, sad, fearful, disgusted, neutral,
    plus energy/arousal and positive/negative valence), prosody (pitch, intonation, pace,
    pauses, vocal effort), voice condition (hoarse/rough, breathy, strained, tired/low energy,
    whispering, illness cues like coughing or sneezing) with the evidence for each, vocal
    sounds (laughing, crying, sighing...) and emotion over time for longer speech.
    With `baseline_path` (a recording of the same person's normal voice) changes are judged
    against their usual voice, which is far more reliable than population norms.

    Args:
        path: Absolute path to the audio file.
        start: Seconds to skip from the beginning.
        duration: Seconds to analyze (default 120, max 600).
        baseline_path: Optional recording of the same speaker sounding normal.
    """
    from . import audio, voice

    y = _load16(path, start, duration)
    base = audio.load(baseline_path, sr=16000, duration=120)[0] if baseline_path else None
    return voice.assess(y, baseline=base, offset=start)


@_tool
def record(seconds: float = 10.0, path: str | None = None) -> dict:
    """Record from the computer's default microphone and save a WAV file, so you can listen
    live: call this, then `perceive` (or another tool) on the returned path. Only use it when
    the user asks you to listen to the room / their voice right now.
    Needs the optional `sounddevice` package (pip install "mcp-ear[mic]").

    Args:
        seconds: How long to record (1-120).
        path: Where to save the WAV (default: a new file in the temp folder).
    """
    from .mic import record as _record

    return _record(seconds=seconds, path=path)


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
