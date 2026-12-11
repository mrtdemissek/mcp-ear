"""Acoustic measurements of a human voice (the cues people use to hear mood and health).

Prosody (pitch level and movement, loudness, tempo, pauses) and voice quality (jitter,
shimmer, harmonics-to-noise ratio, cepstral peak prominence, spectral tilt), measured with
Praat (via parselmouth) and numpy. The same function feeds the emotion model at training and
at run time, so keep it deterministic.
"""

from __future__ import annotations

import numpy as np

SR = 16000
F0_FLOOR, F0_CEIL = 60.0, 600.0


def _st(hz):
    """Hz to semitones re 100 Hz."""
    return 12.0 * np.log2(np.asarray(hz, dtype=np.float64) / 100.0)


def _band_db(power: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> float:
    m = (freqs >= lo) & (freqs < hi)
    return float(10 * np.log10(power[m].sum() + 1e-12))


def _syllable_nuclei(intensity_db: np.ndarray, voiced: np.ndarray, frame_s: float) -> np.ndarray:
    """Indices of syllable nuclei: intensity peaks that are voiced, loud enough, and separated
    by a dip of >= 2 dB (after de Jong & Wempe 2009)."""
    if intensity_db.size < 3:
        return np.zeros(0, dtype=int)
    thr = max(np.percentile(intensity_db, 99) - 25.0, np.median(intensity_db))
    peaks = [i for i in range(1, len(intensity_db) - 1)
             if intensity_db[i] >= intensity_db[i - 1] and intensity_db[i] > intensity_db[i + 1]
             and intensity_db[i] > thr and voiced[i]]
    kept = []
    for p in peaks:
        if not kept:
            kept.append(p)
            continue
        dip = intensity_db[kept[-1]:p + 1].min()
        if min(intensity_db[kept[-1]], intensity_db[p]) - dip >= 2.0 and (p - kept[-1]) * frame_s >= 0.06:
            kept.append(p)
        elif intensity_db[p] > intensity_db[kept[-1]]:
            kept[-1] = p
    return np.asarray(kept, dtype=int)


def measure(y: np.ndarray, sr: int = SR, cpps_seconds: float = 20.0) -> dict:
    """Return a flat dict of voice measurements for a (mostly) single-speaker clip.

    NaN where a measure can't be computed (e.g. no voiced speech). `cpps_seconds` caps how much
    audio CPPS (the slowest measure, ~0.1 s per second of audio) looks at on long clips."""
    import parselmouth
    from parselmouth.praat import call

    y = np.asarray(y, dtype=np.float64)
    nan = float("nan")
    dur = len(y) / sr
    snd = parselmouth.Sound(y, sampling_frequency=sr)
    out: dict[str, float] = {"duration_s": dur}

    # --- pitch
    pitch = snd.to_pitch_cc(time_step=0.01, pitch_floor=F0_FLOOR, pitch_ceiling=F0_CEIL)
    f0 = pitch.selected_array["frequency"]
    voiced = f0 > 0
    out["voiced_fraction"] = float(voiced.mean()) if f0.size else 0.0
    vf = f0[voiced]
    if vf.size >= 5:
        st = _st(vf)
        t = pitch.xs()[voiced]
        out.update({
            "f0_median_hz": float(np.median(vf)),
            "f0_mean_st": float(st.mean()),
            "f0_sd_st": float(st.std()),
            "f0_range_st": float(np.percentile(st, 95) - np.percentile(st, 5)),
            "f0_slope_st_per_s": float(np.polyfit(t, st, 1)[0]) if np.ptp(t) > 0.2 else 0.0,
            # how jumpy the melody is: mean absolute semitone change per 10 ms voiced frame
            "f0_velocity_st": float(np.mean(np.abs(np.diff(st)))) if st.size > 1 else 0.0,
        })
    else:
        for k in ("f0_median_hz", "f0_mean_st", "f0_sd_st", "f0_range_st", "f0_slope_st_per_s",
                  "f0_velocity_st"):
            out[k] = nan

    # --- loudness (dBFS, frame RMS over 25 ms / 10 ms)
    hop, win = int(0.01 * sr), int(0.025 * sr)
    n = max(1, 1 + (len(y) - win) // hop)
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    yy = np.pad(y, (0, max(0, idx.max() + 1 - len(y))))
    rms = np.sqrt(np.mean(yy[idx] ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    active = db > max(db.max() - 40, -70)
    m = min(len(voiced), len(db))
    vdb = db[:m][voiced[:m]] if voiced[:m].any() else db[active]
    out.update({
        "loudness_mean_dbfs": float(vdb.mean()),
        "loudness_sd_db": float(vdb.std()),
        "loudness_range_db": float(np.percentile(db[active], 95) - np.percentile(db[active], 10))
        if active.sum() > 5 else 0.0,
        "peak_dbfs": float(20 * np.log10(np.abs(y).max() + 1e-12)),
    })

    # --- tempo: syllable nuclei and pauses
    inten = db
    v_al = np.zeros_like(inten, dtype=bool)
    v_al[:m] = voiced[:m]
    nuclei = _syllable_nuclei(inten, v_al, 0.01)
    # pauses: silent stretches >= 0.15 s inside the speaking span
    speaking = active
    if speaking.any():
        first, last = np.argmax(speaking), len(speaking) - np.argmax(speaking[::-1])
        span = speaking[first:last]
        pauses, run = [], 0
        for s in span:
            if not s:
                run += 1
            else:
                if run * 0.01 >= 0.15:
                    pauses.append(run * 0.01)
                run = 0
        speak_time = max((last - first) * 0.01, 1e-3)
        phonation = max(float(span.sum()) * 0.01, 1e-3)
    else:
        pauses, speak_time, phonation = [], dur, 1e-3
    out.update({
        "speech_span_s": float(speak_time),
        "syllables_per_s": float(len(nuclei) / speak_time),
        "articulation_rate": float(len(nuclei) / phonation),
        "pause_fraction": float(sum(pauses) / speak_time),
        "pauses_per_s": float(len(pauses) / speak_time),
        "mean_pause_s": float(np.mean(pauses)) if pauses else 0.0,
    })

    # --- voice quality (Praat, standard settings)
    try:
        pp = call(snd, "To PointProcess (periodic, cc)", F0_FLOOR, F0_CEIL)
        out["jitter_local_pct"] = 100 * call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        out["shimmer_local_pct"] = 100 * call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    except Exception:
        out["jitter_local_pct"] = out["shimmer_local_pct"] = nan
    try:
        h = snd.to_harmonicity_cc(0.01, F0_FLOOR, 0.1, 1.0)
        hv = h.values[h.values > -200]
        out["hnr_db"] = float(hv.mean()) if hv.size else nan
    except Exception:
        out["hnr_db"] = nan
    def _cpps(part):
        pc = call(part, "To PowerCepstrogram", F0_FLOOR, 0.002, 5000, 50)
        return float(call(pc, "Get CPPS", "yes", 0.02, 0.0005, F0_FLOOR, 330, 0.05,
                          "Parabolic", 0.001, 0.05, "Straight", "Robust"))

    try:
        if dur <= 6.0:
            out["cpps_db"] = _cpps(snd)
        else:  # CPPS cost grows fast with length: median over evenly spaced 4 s chunks
            n_chunks = max(1, min(int(cpps_seconds // 4), int(dur // 4)))
            starts = np.linspace(0, dur - 4.0, num=n_chunks)
            vals = [_cpps(snd.extract_part(float(t), float(t) + 4.0)) for t in starts]
            out["cpps_db"] = float(np.median(vals))
    except Exception:
        out["cpps_db"] = nan
    try:
        fm = snd.to_formant_burg(0.01, 5, 5500, 0.025, 50)
        for k in (1, 2, 3):
            out[f"f{k}_hz"] = float(call(fm, "Get mean", k, 0, 0, "hertz"))
        f1 = np.array([fm.get_value_at_time(1, tt) for tt in pitch.xs()[voiced]]) if vf.size else np.array([])
        f2 = np.array([fm.get_value_at_time(2, tt) for tt in pitch.xs()[voiced]]) if vf.size else np.array([])
        ok = ~(np.isnan(f1) | np.isnan(f2))
        # vowel-space spread: crisp articulation spreads formants, mumbling/fatigue shrinks it
        out["formant_dispersion_hz"] = float(np.sqrt(f1[ok].std() ** 2 + f2[ok].std() ** 2)) if ok.sum() > 5 else nan
    except Exception:
        out.update({"f1_hz": nan, "f2_hz": nan, "f3_hz": nan, "formant_dispersion_hz": nan})

    # --- spectral balance of the voiced parts (long-term average spectrum)
    frames = yy[idx] * np.hanning(win)
    spec = np.abs(np.fft.rfft(frames, n=1024, axis=1)) ** 2
    sel = v_al[:len(spec)] if v_al[:len(spec)].any() else active[:len(spec)]
    ltas = spec[sel].mean(axis=0) if sel.any() else spec.mean(axis=0)
    freqs = np.fft.rfftfreq(1024, 1 / sr)
    out["alpha_ratio_db"] = _band_db(ltas, freqs, 50, 1000) - _band_db(ltas, freqs, 1000, 5000)
    m02 = (freqs >= 0) & (freqs < 2000)
    m25 = (freqs >= 2000) & (freqs < 5000)
    out["hammarberg_db"] = float(10 * np.log10(ltas[m02].max() + 1e-12) - 10 * np.log10(ltas[m25].max() + 1e-12))
    out["high_freq_ratio_db"] = _band_db(ltas, freqs, 4000, 8000) - _band_db(ltas, freqs, 0, 4000)
    out["spectral_centroid_hz"] = float((ltas * freqs).sum() / (ltas.sum() + 1e-12))
    return out


FEATURE_KEYS = [
    "voiced_fraction", "f0_mean_st", "f0_sd_st", "f0_range_st", "f0_slope_st_per_s", "f0_velocity_st",
    "loudness_sd_db", "loudness_range_db", "syllables_per_s", "articulation_rate",
    "pause_fraction", "pauses_per_s", "mean_pause_s", "jitter_local_pct", "shimmer_local_pct",
    "hnr_db", "cpps_db", "f1_hz", "f2_hz", "f3_hz", "formant_dispersion_hz", "alpha_ratio_db",
    "hammarberg_db", "high_freq_ratio_db", "spectral_centroid_hz",
]
# Absolute level (loudness_mean_dbfs, peak) is left out of the model on purpose: it depends on
# microphone distance and gain more than on the speaker.


def mfcc_stats(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """Mean and std of 20 MFCCs and their deltas over the active frames (80 numbers)."""
    import librosa

    mf = librosa.feature.mfcc(y=np.asarray(y, dtype=np.float32), sr=sr, n_mfcc=20, n_fft=512,
                              hop_length=160, n_mels=40)
    rms = librosa.feature.rms(y=np.asarray(y, dtype=np.float32), frame_length=512, hop_length=160)[0]
    n = min(mf.shape[1], rms.size)
    act = rms[:n] > rms[:n].max() * 0.03 if n else np.zeros(0, bool)
    mf = mf[:, :n][:, act] if act.sum() >= 9 else mf
    d = librosa.feature.delta(mf, width=min(9, mf.shape[1] - (1 - mf.shape[1] % 2))) if mf.shape[1] >= 3 else np.zeros_like(mf)
    return np.concatenate([mf.mean(1), mf.std(1), d.mean(1), d.std(1)]).astype(np.float64)


def model_vector(feats: dict, mfcc: np.ndarray, emb_mean: np.ndarray) -> np.ndarray:
    """The emotion model's input: prosody/voice quality + MFCC stats + YAMNet embedding."""
    hand = np.array([feats.get(k, np.nan) for k in FEATURE_KEYS], dtype=np.float64)
    return np.concatenate([hand, mfcc, np.asarray(emb_mean, dtype=np.float64)])
