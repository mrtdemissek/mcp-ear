"""Turning samples into numbers (and plain words) an AI can reason about."""

from __future__ import annotations

import numpy as np

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Krumhansl-Kessler key profiles
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

BANDS = [
    ("sub_bass_20_60hz", 20, 60),
    ("bass_60_250hz", 60, 250),
    ("low_mid_250_500hz", 250, 500),
    ("mid_500_2khz", 500, 2000),
    ("high_mid_2_4khz", 2000, 4000),
    ("presence_4_6khz", 4000, 6000),
    ("brilliance_6khz_up", 6000, 1e9),
]

PITCH_FMIN = 65.0    # ~C2
PITCH_FMAX = 2093.0  # ~C7
MAX_PITCH_SECONDS = 120.0


def _db(x: float) -> float:
    """Amplitude to dBFS, floored at -100 (digital silence)."""
    return float(max(-100.0, 20 * np.log10(max(x, 1e-10))))


def midi_to_name(m: float) -> str:
    m = int(round(m))
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def loudness(y: np.ndarray, sr: int) -> dict:
    import librosa

    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    loud = rms[rms > 1e-4]
    return {
        "peak_dbfs": round(_db(peak), 1),
        "rms_dbfs": round(_db(float(np.sqrt(np.mean(y ** 2)))), 1),
        "loudest_moment_dbfs": round(_db(float(rms.max())) if rms.size else -200, 1),
        "dynamic_range_db": round(_db(float(np.percentile(loud, 95))) - _db(float(np.percentile(loud, 10))), 1)
        if loud.size > 10 else 0.0,
        "clipped_samples_pct": round(100 * float(np.mean(np.abs(y) >= 0.999)), 3),
        "loudness_over_time_dbfs": _envelope(rms, sr, 512),
    }


def _envelope(rms: np.ndarray, sr: int, hop: int, points: int = 24) -> list:
    """A coarse loudness curve: [time_s, dB] pairs, at most `points` long."""
    if rms.size == 0:
        return []
    chunks = np.array_split(rms, min(points, rms.size))
    out, idx = [], 0
    for c in chunks:
        t = idx * hop / sr
        out.append([round(t, 2), round(_db(float(c.max())), 1)])
        idx += c.size
    return out


def silences(y: np.ndarray, sr: int, top_db: float = 40, min_gap: float = 0.3) -> dict:
    import librosa

    intervals = librosa.effects.split(y, top_db=top_db, frame_length=2048, hop_length=512)
    total = len(y) / sr
    gaps, prev_end = [], 0
    for s, e in intervals:
        if (s - prev_end) / sr >= min_gap:
            gaps.append([round(prev_end / sr, 2), round(s / sr, 2)])
        prev_end = e
    if (len(y) - prev_end) / sr >= min_gap:
        gaps.append([round(prev_end / sr, 2), round(total, 2)])
    sound_time = float(sum(e - s for s, e in intervals)) / sr
    return {
        "sound_pct": round(100 * sound_time / total, 1) if total else 0.0,
        "silent_gaps_s": gaps[:30],
        "silent_gap_count": len(gaps),
        "sound_starts_s": round(intervals[0][0] / sr, 2) if len(intervals) else None,
        "sound_ends_s": round(intervals[-1][1] / sr, 2) if len(intervals) else None,
    }


def rhythm(y: np.ndarray, sr: int) -> dict:
    import librosa

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
    tempo = float(np.atleast_1d(tempo)[0])
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, units="time")
    dur = len(y) / sr
    beat_times = librosa.frames_to_time(beats, sr=sr)
    # How steady is the beat? low coefficient of variation of inter-beat intervals = steady
    steadiness = None
    if len(beat_times) > 4:
        ibi = np.diff(beat_times)
        steadiness = round(float(max(0.0, 1 - np.std(ibi) / max(np.mean(ibi), 1e-6))), 2)
    return {
        "tempo_bpm": round(tempo, 1),
        "beat_count": int(len(beats)),
        "beat_steadiness_0_1": steadiness,
        "onsets_per_second": round(len(onsets) / dur, 2) if dur else 0.0,
        "first_onsets_s": [round(float(t), 2) for t in onsets[:20]],
    }


def spectrum(y: np.ndarray, sr: int) -> dict:
    import librosa

    M = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))  # magnitude
    S = M ** 2  # power, for energy shares
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    total = float(S.sum()) or 1e-12
    bands = {}
    for name, lo, hi in BANDS:
        m = (freqs >= lo) & (freqs < hi)
        bands[name] = round(100 * float(S[m].sum()) / total, 1)
    # Only judge frames that contain sound: silent frames look perfectly "flat" (noise-like)
    # and would skew the averages.
    frame_energy = S.sum(axis=0)
    active = frame_energy > frame_energy.max() * 1e-4 if frame_energy.size else frame_energy
    Ma = M[:, active] if np.any(active) else M
    centroid = float(np.mean(librosa.feature.spectral_centroid(S=Ma, sr=sr)))
    flatness = float(np.median(librosa.feature.spectral_flatness(S=Ma)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))
    mean_spec = S.mean(axis=1)
    peak_bins = np.argsort(mean_spec)[::-1]
    dominant = []
    for b in peak_bins:
        f = float(freqs[b])
        if f < 20:
            continue
        if all(abs(f - d) > max(15.0, 0.03 * d) for d in dominant):
            dominant.append(f)
        if len(dominant) == 5:
            break
    return {
        "energy_by_band_pct": bands,
        "brightness_spectral_centroid_hz": round(centroid, 0),
        "noisiness_spectral_flatness_0_1": round(flatness, 3),
        "zero_crossing_rate": round(zcr, 4),
        "dominant_frequencies_hz": [
            {"hz": round(f, 1), "note": midi_to_name(librosa.hz_to_midi(f))} for f in dominant
        ],
    }


def pitch_track(y: np.ndarray, sr: int):
    """Return (times, f0, voiced_flag) using pYIN, limited to MAX_PITCH_SECONDS."""
    import librosa

    y = y[: int(MAX_PITCH_SECONDS * sr)]
    f0, voiced, _ = librosa.pyin(y, fmin=PITCH_FMIN, fmax=PITCH_FMAX, sr=sr,
                                 frame_length=2048, hop_length=512)
    times = librosa.times_like(f0, sr=sr, hop_length=512)
    return times, f0, voiced


def pitch_summary(y: np.ndarray, sr: int) -> dict:
    import librosa

    times, f0, voiced = pitch_track(y, sr)
    vf = f0[voiced & ~np.isnan(f0)]
    out = {
        "analyzed_seconds": round(min(len(y) / sr, MAX_PITCH_SECONDS), 2),
        "pitched_pct": round(100 * float(np.mean(voiced)), 1) if voiced.size else 0.0,
    }
    if vf.size < 3:
        out["note"] = "Little or no clear pitch (noise, percussion, or silence)."
        return out
    midi = librosa.hz_to_midi(vf)
    counts = np.bincount(np.round(midi).astype(int) % 12, minlength=12)
    top = np.argsort(counts)[::-1][:5]
    out.update({
        "median_hz": round(float(np.median(vf)), 1),
        "median_note": midi_to_name(float(np.median(midi))),
        "lowest_note": midi_to_name(float(np.percentile(midi, 2))),
        "highest_note": midi_to_name(float(np.percentile(midi, 98))),
        "range_semitones": round(float(np.percentile(midi, 98) - np.percentile(midi, 2)), 1),
        "pitch_variation_semitones_std": round(float(np.std(midi)), 2),
        "most_common_pitch_classes": [
            {"note": NOTE_NAMES[i], "pct": round(100 * counts[i] / counts.sum(), 1)}
            for i in top if counts[i] > 0
        ],
    })
    return out


def key_estimate(y: np.ndarray, sr: int) -> dict:
    import librosa

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    profile = chroma.mean(axis=1)
    if not np.any(profile > 0) or np.std(profile) < 1e-6:
        return {"key": None, "confidence_0_1": 0.0}
    scores = []
    for i in range(12):
        for mode, tmpl in (("major", _MAJOR), ("minor", _MINOR)):
            r = np.corrcoef(profile, np.roll(tmpl, i))[0, 1]
            scores.append((float(r), f"{NOTE_NAMES[i]} {mode}"))
    scores.sort(reverse=True)
    best, second = scores[0], scores[1]
    return {
        "key": best[1],
        "confidence_0_1": round(max(0.0, best[0]), 2),
        "runner_up": second[1],
        "chroma_profile": {NOTE_NAMES[i]: round(float(profile[i]), 2) for i in range(12)},
    }


def describe(result: dict) -> list[str]:
    """Plain-language hints. Heuristics, not classification: hedge accordingly."""
    hints = []
    ld, sp, rh = result["loudness"], result["spectrum"], result["rhythm"]
    pi, si = result.get("pitch", {}), result["silence"]

    if ld["peak_dbfs"] < -50:
        hints.append("Almost silent recording.")
    elif ld["rms_dbfs"] < -35:
        hints.append("Quiet recording overall.")
    if ld["clipped_samples_pct"] > 0.1:
        hints.append("Audible clipping/distortion is likely (samples hit full scale).")

    flat = sp["noisiness_spectral_flatness_0_1"]
    if flat > 0.3:
        hints.append("Noise-like sound (hiss, wind, rain, static, breath or similar).")
    elif pi.get("pitched_pct", 0) > 60 and pi.get("pitch_variation_semitones_std", 99) < 0.5:
        hints.append("A steady, sustained tone (single note, hum, beep or drone).")

    pitched = pi.get("pitched_pct", 0)
    gaps_per_min = si["silent_gap_count"] / max(result["duration_s"] / 60, 1e-6)
    if 20 < pitched < 75 and 2 < rh["onsets_per_second"] < 8 and gaps_per_min > 3 \
            and 100 <= (pi.get("median_hz") or 0) <= 350:
        hints.append("Looks speech-like (voiced syllables with pauses, voice-range pitch). "
                     "Use `listen` to transcribe it.")
    if (rh["beat_steadiness_0_1"] or 0) > 0.85 and rh["beat_count"] >= 8 and si["sound_pct"] > 80:
        hints.append(f"Steady pulse around {rh['tempo_bpm']} BPM: probably music with a beat.")

    b = sp["energy_by_band_pct"]
    if b["sub_bass_20_60hz"] + b["bass_60_250hz"] > 60:
        hints.append("Bass-heavy.")
    elif b["presence_4_6khz"] + b["brilliance_6khz_up"] > 35:
        hints.append("Bright / treble-heavy.")
    if si["silent_gap_count"]:
        hints.append(f"{si['silent_gap_count']} silent gap(s); sound occupies {si['sound_pct']}% of the clip.")
    return hints


def analyze(y: np.ndarray, sr: int) -> dict:
    result = {
        "duration_s": round(len(y) / sr, 3),
        "loudness": loudness(y, sr),
        "silence": silences(y, sr),
        "rhythm": rhythm(y, sr),
        "spectrum": spectrum(y, sr),
        "pitch": pitch_summary(y, sr),
        "key": key_estimate(y, sr),
    }
    result["plain_language_hints"] = describe(result)
    return result


def melody(y: np.ndarray, sr: int, min_note_s: float = 0.08, max_notes: int = 400) -> dict:
    """Segment the pitch track into discrete notes."""
    import librosa

    times, f0, voiced = pitch_track(y, sr)
    hop_s = 512 / sr
    midi = np.where(voiced & ~np.isnan(f0), np.round(librosa.hz_to_midi(np.nan_to_num(f0, nan=1.0))), -1)

    notes, start, cur = [], None, -1
    for i, m in enumerate(list(midi) + [-1]):
        if m != cur:
            if cur >= 0 and start is not None:
                dur = (i - start) * hop_s
                if dur >= min_note_s:
                    seg = f0[start:i]
                    hz = float(np.nanmedian(seg))
                    cents = float(1200 * np.log2(hz / librosa.midi_to_hz(cur)))
                    notes.append({
                        "start_s": round(float(times[start]), 3),
                        "duration_s": round(dur, 3),
                        "note": midi_to_name(cur),
                        "midi": int(cur),
                        "hz": round(hz, 1),
                        "cents_off": round(cents, 0),
                    })
            start, cur = i, m
    truncated = len(notes) > max_notes
    notes = notes[:max_notes]
    return {
        "analyzed_seconds": round(min(len(y) / sr, MAX_PITCH_SECONDS), 2),
        "note_count": len(notes),
        "truncated": truncated,
        "sequence": " ".join(n["note"] for n in notes),
        "notes": notes,
    }
