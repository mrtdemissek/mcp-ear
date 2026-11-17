"""Speech-to-text with a local Whisper model (faster-whisper). Nothing leaves the machine."""

from __future__ import annotations

import os
import re
import sys
import threading

DEFAULT_MODEL = os.environ.get("MCP_EAR_WHISPER_MODEL", "small")
MODELS = ["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"]

_cache: dict[tuple[str, str], object] = {}
_lock = threading.Lock()
# Set once a GPU attempt fails (e.g. NVIDIA card present but CUDA/cuDNN libraries missing).
_force_cpu = False

_GPU_ERRORS = ("cublas", "cudnn", "cuda", "cudart", "libcu", "no cuda")


def _log(msg: str) -> None:
    print(f"[mcp-ear] {msg}", file=sys.stderr, flush=True)


def _get_model(name: str, device: str):
    with _lock:
        key = (name, device)
        if key not in _cache:
            from faster_whisper import WhisperModel

            compute = os.environ.get("MCP_EAR_COMPUTE_TYPE", "default")
            if device == "cpu" and compute == "default":
                compute = "int8"  # fast and accurate enough on CPU
            _log(f"loading Whisper '{name}' on {device} (first use downloads it)...")
            _cache[key] = WhisperModel(name, device=device, compute_type=compute)
        return _cache[key]


def _run(model, y, **kwargs):
    segments, info = model.transcribe(y, **kwargs)
    return list(segments), info  # segments are lazy: decode inside the caller's try


# Lines Whisper is known to invent over music or silence (learned from subtitle files).
_HALLUCINATIONS = re.compile(
    r"(altyaz[ıi]|(m[üu]zik|[şs]ark[ıi]) [çc]al[ıi]yor|abone ol|izledi[ğg]iniz i[çc]in te[şs]ekk|"
    r"thanks? (you )?for watching|subtitles? by|subscribe|amara\.org|"
    r"untertitel|sous-titres|\[music\]|\(music\)|♪+$)",
    re.IGNORECASE,
)


def _transcribe_array(name: str, y, **kwargs):
    global _force_cpu
    device = "cpu" if _force_cpu else os.environ.get("MCP_EAR_DEVICE", "auto")
    try:
        return (*_run(_get_model(name, device), y, **kwargs), device)
    except (RuntimeError, OSError) as e:
        if device == "cpu" or not any(k in str(e).lower() for k in _GPU_ERRORS):
            raise
        _log(f"GPU unavailable ({e}); falling back to CPU.")
        _force_cpu = True
        return (*_run(_get_model(name, "cpu"), y, **kwargs), "cpu")


def transcribe(path: str, language: str | None = None, model: str | None = None,
               word_timestamps: bool = False, start: float = 0.0,
               duration: float | None = None, mode: str = "auto") -> dict:
    """mode: "speech" (voice-activity filter on), "music" (off: singing over instruments),
    or "auto" (speech first; if the filter discards most of the audio, redo as music)."""
    from . import audio

    if mode not in ("auto", "speech", "music"):
        raise ValueError('mode must be "auto", "speech" or "music"')
    name = model or DEFAULT_MODEL
    # Decode with our own loader (soundfile/ffmpeg) instead of faster-whisper's PyAV path:
    # same format support as the other tools, and immune to PyAV API changes.
    y, _ = audio.load(path, sr=16000, mono=True, offset=start, duration=duration)
    total = len(y) / 16000
    base = dict(language=language or None, word_timestamps=word_timestamps, beam_size=5)

    used = "music" if mode == "music" else "speech"
    if used == "speech":
        segments, info, device = _transcribe_array(name, y, vad_filter=True, **base)
        kept = getattr(info, "duration_after_vad", total)
        if mode == "auto" and total > 20 and kept < 0.35 * total:
            _log(f"voice filter kept only {kept:.0f}s of {total:.0f}s; retrying in music mode.")
            used = "music"
            # Keep the language found on the voiced parts: without the filter Whisper would
            # guess it from the first 30 s, which is often an instrumental intro.
            if not base["language"] and info.language_probability >= 0.5:
                base["language"] = info.language
    if used == "music" and not base["language"]:
        m = _get_model(name, "cpu" if _force_cpu else os.environ.get("MCP_EAR_DEVICE", "auto"))
        try:
            lang, prob, _ = m.detect_language(y, vad_filter=True)
            if prob >= 0.5:
                base["language"] = lang
        except Exception as e:  # older faster-whisper, or GPU trouble: let transcribe guess
            _log(f"language pre-detection skipped ({e}).")
    if used == "music":
        # No voice filter (it drops singing over instruments); don't condition on previous
        # text, which makes Whisper loop on repeated choruses.
        segments, info, device = _transcribe_array(
            name, y, vad_filter=False, condition_on_previous_text=False, **base)

    segs, texts, dropped = [], [], 0
    for s in segments:
        if _HALLUCINATIONS.search(s.text.strip()):
            dropped += 1
            continue
        item = {
            "start_s": round(s.start + start, 2),
            "end_s": round(s.end + start, 2),
            "text": s.text.strip(),
        }
        if s.no_speech_prob > 0.6:
            item["maybe_not_speech"] = True
        if word_timestamps and s.words:
            item["words"] = [
                {"w": w.word.strip(), "s": round(w.start + start, 2), "e": round(w.end + start, 2),
                 "p": round(w.probability, 2)}
                for w in s.words
            ]
        segs.append(item)
        texts.append(item["text"])

    return {
        "text": " ".join(texts).strip(),
        "language": info.language,
        "language_probability": round(info.language_probability, 2),
        "audio_duration_s": round(info.duration, 2),
        "speech_duration_s": round(getattr(info, "duration_after_vad", info.duration), 2),
        "model": name,
        "device": device,
        "mode_used": used,
        "dropped_hallucinated_lines": dropped,
        "segments": segs,
        "note": (
            "No speech detected (music, noise, or silence?). Try `analyze`." if not segs else
            "Sung lyrics over instruments are harder than speech: expect misheard words. "
            "A bigger model (medium, large-v3) helps." if used == "music" else None
        ),
    }
