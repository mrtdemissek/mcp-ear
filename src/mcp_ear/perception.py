"""How a person would perceive a sound, not just what the waveform measures.

The ear doesn't hear decibels: it hears loudness (which depends on frequency), sharpness,
roughness, fluctuation, tonality; it separates a steady background from foreground events;
it startles at sudden onsets; it localizes left/right from level and time differences
between the ears; it judges distance and room size from reverberation, and motion from
growing loudness and the Doppler shift of a passing car.

The models here are simplified, uncalibrated versions of standard psychoacoustics
(ITU-R BS.1770 loudness, Zwicker loudness, DIN 45692 sharpness, Fastl & Zwicker roughness,
fluctuation strength, sensory pleasantness and annoyance). A file doesn't know how loud it
will be played, so absolute levels assume a typical listening volume (see FULL_SCALE_SPL);
comparisons within and between recordings are more trustworthy than absolute values.
"""

from __future__ import annotations

import os

import numpy as np

# Assumed playback: a full-scale RMS signal plays at this SPL. With 93 dB, speech recorded at
# -25 dBFS plays at ~68 dB SPL (conversation) and a -14 LUFS song at ~79 dB SPL.
FULL_SCALE_SPL = float(os.environ.get("MCP_EAR_FULL_SCALE_SPL", "93"))

# Zwicker critical bands (Bark) edges in Hz.
BARK_EDGES = [20, 100, 200, 300, 400, 510, 630, 770, 920, 1080, 1270, 1480, 1720, 2000, 2320,
              2700, 3150, 3700, 4400, 5300, 6400, 7700, 9500, 12000, 15500]


def _db(x):
    return 10 * np.log10(np.maximum(x, 1e-20))


# ---------------------------------------------------------------- BS.1770 loudness

def _k_weight(y: np.ndarray, sr: int) -> np.ndarray:
    """ITU-R BS.1770 K-weighting (high-shelf + high-pass), coefficients derived for any sr."""
    from scipy.signal import lfilter

    # stage 1: high shelf (+4 dB above ~1.5 kHz)
    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    K = np.tan(np.pi * f0 / sr)
    Vh, Vb = 10 ** (G / 20), (10 ** (G / 20)) ** 0.4996667741545416
    a0 = 1 + K / Q + K * K
    b = [(Vh + Vb * K / Q + K * K) / a0, 2 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0]
    a = [1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0]
    y = lfilter(b, a, y)
    # stage 2: high pass (~38 Hz)
    f0, Q = 38.13547087602444, 0.5003270373238773
    K = np.tan(np.pi * f0 / sr)
    a0 = 1 + K / Q + K * K
    b = [1, -2, 1]
    a = [1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0]
    return lfilter(b, a, y)


def lufs(y: np.ndarray, sr: int) -> dict:
    """Integrated loudness (gated), max momentary (400 ms), max short-term (3 s), loudness range."""
    chans = y if y.ndim == 2 else y[None, :]
    kw = np.stack([_k_weight(c.astype(np.float64), sr) for c in chans])

    def blocks(win_s, hop_s):
        w, h = int(win_s * sr), int(hop_s * sr)
        if kw.shape[1] < w:
            ms = (kw ** 2).mean(axis=1).sum()
            return np.array([ms])
        n = 1 + (kw.shape[1] - w) // h
        cs = np.concatenate([np.zeros((kw.shape[0], 1)), np.cumsum(kw ** 2, axis=1)], axis=1)
        starts = np.arange(n) * h
        ms = (cs[:, starts + w] - cs[:, starts]) / w
        return ms.sum(axis=0)

    def to_lufs(ms):
        return -0.691 + _db(ms)

    mom = blocks(0.4, 0.1)
    lm = to_lufs(mom)
    gated = mom[lm > -70]
    integrated = None
    if gated.size:
        rel = to_lufs(gated.mean()) - 10
        g2 = gated[to_lufs(gated) > rel]
        integrated = float(to_lufs(g2.mean())) if g2.size else None
    st = to_lufs(blocks(3.0, 1.0))
    st_g = st[st > -70]
    lra = None
    if st_g.size > 2 and integrated is not None:
        st_rel = st_g[st_g > integrated - 20]
        if st_rel.size > 2:
            lra = float(np.percentile(st_rel, 95) - np.percentile(st_rel, 10))
    return {
        "integrated_lufs": round(integrated, 1) if integrated is not None else None,
        "max_momentary_lufs": round(float(lm.max()), 1),
        "max_short_term_lufs": round(float(st.max()), 1),
        "loudness_range_lu": round(lra, 1) if lra is not None else None,
    }


# ---------------------------------------------------------------- Zwicker-style loudness

def _threshold_in_quiet(f):
    f = np.maximum(np.asarray(f, dtype=np.float64), 20.0) / 1000.0
    return 3.64 * f ** -0.8 - 6.5 * np.exp(-0.6 * (f - 3.3) ** 2) + 1e-3 * f ** 4


def _bands(sr: int):
    edges = [e for e in BARK_EDGES if e < sr / 2] + [sr / 2]
    return list(zip(edges[:-1], edges[1:]))


def _bark(f):
    f = np.asarray(f, dtype=np.float64)
    return 13.0 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500.0) ** 2)


_CAL: dict[str, float] = {}
DZ = 0.1  # Bark resolution of the excitation pattern


def _specific_loudness(y: np.ndarray, sr: int, frame_s: float = 0.05):
    """Zwicker-style specific loudness N'(z) per frame, in sone/Bark, on a 0.1-Bark grid.

    Power spectrum -> 1-Bark-wide critical-band levels at every z -> excitation pattern with
    the ear's masking slopes (27 dB/Bark downward, 24 + 230/f - 0.2 L dB/Bark upward) ->
    N' = 0.08 (E_TQ/E0)^0.23 [(0.5 + 0.5 E/E_TQ)^0.23 - 1].
    Returns (nspec (Z, frames), z grid, hop samples)."""
    n_fft = 2048 if sr > 16000 else 1024
    hop = int(frame_s * sr)
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    n = 1 + (len(y) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    win = np.hanning(n_fft)
    spec = np.abs(np.fft.rfft(y[idx] * win, axis=1)) ** 2
    # power normalization: a full-scale sine (RMS 1/sqrt2) -> FULL_SCALE_SPL - 3 dB SPL
    spec *= 2.0 / (np.sum(win) ** 2) * 10 ** (FULL_SCALE_SPL / 10)
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    keep = freqs >= 20
    zb = _bark(freqs[keep])
    spec = spec[:, keep]
    zmax = float(_bark(sr / 2))
    z = np.arange(DZ / 2, zmax, DZ)
    # critical-band level centred on each z: sum of power within +-0.5 Bark
    cs = np.concatenate([np.zeros((spec.shape[0], 1)), np.cumsum(spec, axis=1)], axis=1)
    lo = np.searchsorted(zb, z - 0.5)
    hi = np.searchsorted(zb, z + 0.5)
    band = (cs[:, hi] - cs[:, lo])  # (frames, Z)
    L = _db(band)
    fz = 1960.0 * (z + 0.53) / (26.28 - z)  # Traunmueller inverse Bark
    fz = np.clip(fz, 20, sr / 2)
    dz = z[None, :] - z[:, None]           # target - source, (Zsrc, Ztgt)
    E = np.empty_like(L)
    for a in range(0, L.shape[0], 64):
        Lc = L[a:a + 64]                    # (f, Zsrc)
        su = np.clip(24.0 + 230.0 / fz[None, :] - 0.2 * Lc, 5.0, 40.0)  # upper slope per source
        slope = np.where(dz[None] >= 0, su[:, :, None] * dz[None], -27.0 * dz[None])
        E[a:a + 64] = (Lc[:, :, None] - slope).max(axis=1)
    tq = _threshold_in_quiet(fz)[None, :]
    e = 10 ** (E / 10)
    etq = 10 ** (tq / 10)
    ns = 0.08 * etq ** 0.23 * ((0.5 + 0.5 * e / etq) ** 0.23 - 1)
    return np.maximum(ns, 0.0).T, z, hop


def _zwicker_cal(sr: int) -> float:
    """Scale so a 1 kHz tone at 40 dB SPL is 1 sone (the definition of the sone)."""
    key = f"N{sr}"
    if key not in _CAL:
        t = np.arange(sr) / sr
        amp = np.sqrt(2) * 10 ** ((40 - FULL_SCALE_SPL) / 20)
        ns, _, _ = _specific_loudness(amp * np.sin(2 * np.pi * 1000 * t), sr)
        _CAL[key] = 1.0 / float((ns.sum(axis=0) * DZ).mean())
    return _CAL[key]


def _sharpness(nspec: np.ndarray, z: np.ndarray) -> np.ndarray:
    """DIN 45692 sharpness (acum) per frame from specific loudness N'(z)."""
    g = np.where(z < 15.8, 1.0, 0.15 * np.exp(0.42 * (z - 15.8)) + 0.85)[:, None]
    tot = nspec.sum(axis=0)
    return np.where(tot > 1e-6, 0.11 * (nspec * g * z[:, None]).sum(axis=0) / np.maximum(tot, 1e-9), 0.0)


# ---------------------------------------------------------------- modulation: roughness & fluctuation

def _band_envelopes(y: np.ndarray, sr: int, env_sr: int = 1000):
    from scipy.fft import next_fast_len
    from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt

    envs, weights = [], []
    for lo, hi in _bands(sr):
        if hi - lo < 30 or lo < 100:  # skip sub-bass: envelopes there are the carrier itself
            continue
        sos = butter(3, [lo / (sr / 2), min(hi / (sr / 2), 0.999)], btype="band", output="sos")
        x = sosfiltfilt(sos, y)
        env = np.abs(hilbert(x, N=next_fast_len(len(x))))[:len(x)]
        env = resample_poly(env, env_sr, sr)
        envs.append(np.maximum(env, 0.0))
        weights.append(float(np.mean(x ** 2)))
    return np.array(envs), np.array(weights), env_sr


def _mod_index(envs, weights, env_sr, fmod_peak, octaves, win_s):
    """Loudness-weighted modulation depth, weighted by a log-Gaussian around fmod_peak."""
    if envs.size == 0:
        return 0.0, np.zeros(0)
    n = int(win_s * env_sr)
    if envs.shape[1] < n:
        n = envs.shape[1]
    hop = max(1, n // 2)
    starts = range(0, envs.shape[1] - n + 1, hop)
    f = np.fft.rfftfreq(n, 1 / env_sr)
    w = np.exp(-0.5 * (np.log2(np.maximum(f, 1e-3) / fmod_peak) / octaves) ** 2)
    w[f < 0.3] = 0.0
    out = []
    win = np.hanning(n)
    for s in starts:
        seg = envs[:, s:s + n]
        mean = seg.mean(axis=1, keepdims=True) + 1e-12
        spec = np.abs(np.fft.rfft((seg - mean) * win, axis=1)) * 2 / win.sum() / mean
        per_band = (spec * w).max(axis=1)  # depth of the strongest modulation in range
        per_band = np.minimum(per_band, 1.2)
        bw = weights / (weights.sum() + 1e-20)
        out.append(float((bw * per_band ** 1.6).sum()))
    arr = np.array(out)
    return float(np.median(arr)) if arr.size else 0.0, arr


def _mod_cal(sr: int, kind: str) -> float:
    key = f"{kind}{sr}"
    if key not in _CAL:
        fm = 70.0 if kind == "R" else 4.0
        t = np.arange(int(2.5 * sr)) / sr
        amp = np.sqrt(2) * 10 ** ((60 - FULL_SCALE_SPL) / 20)
        ref = amp * (1 + np.sin(2 * np.pi * fm * t)) / 2 * np.sin(2 * np.pi * 1000 * t)
        envs, wts, esr = _band_envelopes(ref, sr)
        val = _mod_index(envs, wts, esr, *(_R_ARGS if kind == "R" else _F_ARGS))[0]
        _CAL[key] = 1.0 / max(val, 1e-9)
    return _CAL[key]


_R_ARGS = (70.0, 1.0, 0.25)    # roughness: peak 70 Hz, ~15-300 Hz, 250 ms windows
_F_ARGS = (4.0, 1.2, 2.0)      # fluctuation: peak 4 Hz, ~0.5-20 Hz, 2 s windows


# ---------------------------------------------------------------- tonality

def tonality(y: np.ndarray, sr: int) -> float:
    """0 = noise, 1 = pure tones: share of energy in prominent spectral peaks (loud frames)."""
    from scipy.ndimage import median_filter

    n_fft, hop = 4096, 2048
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    n = 1 + (len(y) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(y[idx] * np.hanning(n_fft), axis=1)) ** 2
    energy = spec.sum(axis=1)
    loud = energy > energy.max() * 0.01
    vals = []
    for s in spec[loud]:
        sdb = _db(s)
        bg = median_filter(sdb, size=31, mode="nearest")
        tonal = sdb - bg > 12
        vals.append(float(s[tonal].sum() / (s.sum() + 1e-20)))
    return float(np.median(vals)) if vals else 0.0


# ---------------------------------------------------------------- the listener's impression

def psychoacoustics(y: np.ndarray, sr: int) -> dict:
    """Loudness (sones), sharpness, roughness, fluctuation, tonality, pleasantness, annoyance."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 2:
        y = y.mean(axis=0)
    nspec, z, hop = _specific_loudness(y, sr, frame_s=0.05 if len(y) / sr <= 120 else 0.2)
    nspec = nspec * _zwicker_cal(sr)
    n_t = nspec.sum(axis=0) * DZ                   # sones per frame
    loud = n_t > max(0.05, 0.05 * n_t.max()) if n_t.size else n_t
    N5 = float(np.percentile(n_t, 95)) if n_t.size else 0.0
    Nmean = float(n_t[loud].mean()) if np.any(loud) else 0.0
    S = float(np.median(_sharpness(nspec[:, loud], z))) if np.any(loud) else 0.0

    # roughness/fluctuation: whole clip if short, else the median over evenly spaced excerpts
    dur = len(y) / sr
    if dur <= 30:
        excerpts = [y]
    else:
        excerpts = [y[int(t * sr):int((t + 6) * sr)] for t in np.linspace(0, dur - 6, 5)]
    Rs, Fs = [], []
    for ex in excerpts:
        envs, wts, esr = _band_envelopes(ex, sr)
        Rs.append(_mod_index(envs, wts, esr, *_R_ARGS)[0] * _mod_cal(sr, "R"))
        Fs.append(_mod_index(envs, wts, esr, *_F_ARGS)[0] * _mod_cal(sr, "F") if len(ex) / sr >= 1.0 else 0.0)
    R, F = float(np.median(Rs)), float(np.median(Fs))
    T = tonality(y, sr)

    # Zwicker & Fastl psychoacoustic annoyance
    wS = (S - 1.75) * 0.25 * np.log10(N5 + 10) if S > 1.75 else 0.0
    wFR = 2.18 / max(N5, 1e-3) ** 0.4 * (0.4 * F + 0.6 * R)
    PA = N5 * (1 + np.sqrt(wS ** 2 + wFR ** 2))
    # Aures/Fastl sensory pleasantness, relative to a 60 dB 1 kHz tone (~4 sones, ~1 acum)
    P = (np.exp(-0.7 * R) * np.exp(-1.08 * max(S - 1.0, 0.0))
         * (1.24 - np.exp(-2.43 * T)) * np.exp(-(0.023 * max(Nmean - 4, 0)) ** 2))

    def word(v, cuts, words):
        for c, w in zip(cuts, words):
            if v < c:
                return w
        return words[-1]

    phon = 40 + 10 * np.log2(max(N5, 1e-3)) if N5 >= 1 else 40 * (max(N5, 1e-4) + 0.0005) ** 0.35
    return {
        "loudness_sones_n5": round(N5, 2),
        "loudness_sones_mean": round(Nmean, 2),
        "loudness_level_phon": round(float(phon), 1),
        "sharpness_acum": round(S, 2),
        "roughness_asper": round(float(R), 2),
        "fluctuation_vacil": round(float(F), 2),
        "tonality_0_1": round(T, 2),
        "sensory_pleasantness_0_1": round(float(min(max(P, 0.0), 1.0)), 2),
        "psychoacoustic_annoyance": round(float(PA), 1),
        "in_words": {
            "loudness": word(N5, [1, 4, 16, 48, 96], ["very quiet", "quiet", "moderate", "loud", "very loud", "extremely loud"]),
            "sharpness": word(S, [0.9, 1.4, 2.0, 2.8], ["dull / warm", "neutral", "a bit sharp", "sharp / shrill", "piercing"]),
            "roughness": word(R, [0.1, 0.25, 0.5], ["smooth", "slightly rough", "rough", "harsh / grating"]),
            "fluctuation": word(F, [0.15, 0.4, 1.0], ["steady", "slightly wavering", "pulsating", "strongly throbbing"]),
            "tonality": word(T, [0.1, 0.35, 0.7], ["noise-like", "mostly noisy with some tone", "mixed tone and noise", "clearly tonal"]),
            "pleasantness": word(P, [0.2, 0.4, 0.6], ["unpleasant", "somewhat unpleasant", "neutral", "pleasant"]),
        },
    }


def _mains_hum(y: np.ndarray, sr: int) -> str | None:
    """50 or 60 Hz electrical hum: narrow peaks at the mains frequency and its harmonics."""
    from scipy.signal import welch

    nper = min(len(y), 1 << 15)
    if nper < 4096:
        return None
    f, p = welch(y, fs=sr, nperseg=nper)
    df = f[1] - f[0]
    best, best_prom = None, 0.0
    for mains in (50.0, 60.0):
        proms = []
        for k in (1, 2, 3):
            b = int(round(k * mains / df))
            near = p[max(1, b - 2):b + 3].max()
            ring = np.concatenate([p[max(1, b - 40):max(1, b - 6)], p[b + 6:b + 40]])
            proms.append(float(_db(near) - _db(np.median(ring))) if ring.size else 0.0)
        score = max(proms[0], min(proms[1], proms[2]) + 4)
        if score > 15 and score > best_prom:
            best, best_prom = f"{int(mains)} Hz mains hum", score
    return best


def background_foreground(y: np.ndarray, sr: int) -> dict:
    """Separate the steady background (room tone, hum, hiss, traffic) from foreground events."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 2:
        y = y.mean(axis=0)
    n_fft, hop = 2048, 512
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    n = 1 + (len(y) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    win = np.hanning(n_fft)
    spec = np.abs(np.fft.rfft(y[idx] * win, axis=1)) ** 2 * 2 / win.sum() ** 2
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    frame_db = _db(spec.sum(axis=1))
    floor_db = float(np.percentile(frame_db, 10))
    fore_db = float(np.percentile(frame_db, 95))
    bg_spec = np.percentile(spec, 10, axis=0)

    # character of the background
    def band(lo, hi):
        m = (freqs >= lo) & (freqs < hi)
        return bg_spec[m].sum()
    tot = bg_spec.sum() + 1e-20
    low, mid, high = band(20, 250) / tot, band(250, 4000) / tot, band(4000, sr / 2) / tot
    flat = float(np.exp(np.mean(np.log(bg_spec[1:] + 1e-20))) / (np.mean(bg_spec[1:]) + 1e-20))
    hum = _mains_hum(y, sr)
    if floor_db < -75:
        character = "near-silent background (digital silence or a very quiet room)"
    elif hum:
        character = f"steady electrical hum ({hum})"
    elif low > 0.6:
        character = "low rumble (traffic, engine, air conditioning, wind on the mic)"
    elif flat > 0.3 and high > 0.2:
        character = "hiss (noise floor, fan, air, tape/mic self-noise)"
    elif flat > 0.3:
        character = "broadband noise (rain, wind, ventilation, distant crowd or traffic)"
    else:
        character = "mixed ambience"

    steady = float(np.std(frame_db[frame_db < np.percentile(frame_db, 50)]))
    return {
        "background_level_dbfs": round(floor_db, 1),
        "foreground_peak_level_dbfs": round(fore_db, 1),
        "foreground_over_background_db": round(fore_db - floor_db, 1),
        "background_character": character,
        "background_band_share": {"low_20_250hz": round(float(low), 2), "mid_250_4khz": round(float(mid), 2),
                                  "high_4khz_up": round(float(high), 2)},
        "background_steadiness_db_sd": round(steady, 1),
        "clarity": ("foreground stands out clearly" if fore_db - floor_db > 30 else
                    "foreground is clear" if fore_db - floor_db > 18 else
                    "foreground partly masked by background" if fore_db - floor_db > 8 else
                    "no clear foreground: a uniform texture"),
    }


def startles(y: np.ndarray, sr: int, jump_db: float = 15.0) -> list[dict]:
    """Moments that would make a listener flinch: sudden, large jumps in level."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 2:
        y = y.mean(axis=0)
    hop, win = int(0.01 * sr), int(0.02 * sr)
    if len(y) < win * 3:
        return []
    n = 1 + (len(y) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    p = np.mean(y[idx] ** 2, axis=1) + 1e-12
    db = _db(p)
    top = db.max()
    out, last = [], -1e9
    cs = np.concatenate([[0], np.cumsum(p)])
    # A file that starts with sound isn't a startle: need 0.3 s of real audio before a jump.
    started = np.argmax(db > -80) if np.any(db > -80) else n
    for i in range(5, n):
        if i - started < 30:
            continue
        a = max(started, i - 50)
        before = _db((cs[i - 3] - cs[a]) / max(i - 3 - a, 1)) if i - 3 > a else db[a]
        before = max(before, -70.0)  # jumps out of near-digital silence aren't 80 dB to the ear
        if db[i] - before >= jump_db and db[i] >= top - 20 and db[i] > -45:
            t = i * hop / sr
            if t - last > 0.3:
                out.append({"time_s": round(t, 2), "jump_db": round(float(db[i] - before), 1),
                            "level_dbfs": round(float(db[i]), 1)})
                last = t
            elif out and db[i] - before > out[-1]["jump_db"]:
                out[-1].update(jump_db=round(float(db[i] - before), 1), level_dbfs=round(float(db[i]), 1))
    return out[:30]


def reverberation(y: np.ndarray, sr: int) -> dict:
    """Blind reverberation-time estimate from how fast sound dies away after it stops."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 2:
        y = y.mean(axis=0)
    hop = int(0.005 * sr)
    win = int(0.02 * sr)
    if len(y) < sr // 2:
        return {"rt60_s": None, "space": "too short to judge"}
    n = 1 + (len(y) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    db = _db(np.mean(y[idx] ** 2, axis=1) + 1e-12)
    floor = np.percentile(db, 5)
    slopes = []
    i = 0
    # find decays: a local max followed by a monotone-ish fall of >= 20 dB, ending above floor+5
    while i < n - 20:
        if db[i] > floor + 30 and db[i] >= db[max(0, i - 4):i + 5].max():
            j = i
            while j + 1 < n and db[j + 1] <= db[j] + 0.5 and db[j + 1] > floor + 5:
                j += 1
            drop = db[i] - db[j]
            if drop >= 20 and (j - i) >= 6:
                seg = db[i:j + 1]
                # use the -5..-25 dB part of the decay (like T20), skipping the direct-sound drop
                m = (seg <= seg[0] - 5) & (seg >= seg[0] - 25)
                if m.sum() >= 4:
                    t = np.arange(len(seg))[m] * hop / sr
                    k = np.polyfit(t, seg[m], 1)[0]
                    if k < -1:
                        slopes.append(k)
            i = max(j, i + 1)
        else:
            i += 1
    if len(slopes) < 2:
        return {"rt60_s": None, "space": "no clean decays to measure (continuous sound or noise)"}
    rt = float(np.median([-60.0 / k for k in slopes]))
    space = ("dry: close microphone, outdoors or heavily damped room" if rt < 0.3 else
             "small or furnished room" if rt < 0.6 else
             "larger or bare room" if rt < 1.2 else
             "big reverberant space (hall, church, stairwell, tiled room)")
    return {"rt60_s": round(rt, 2), "decays_measured": len(slopes), "space": space}


def spatial(y: np.ndarray, sr: int) -> dict:
    """Direction, width and movement from a stereo recording (interaural level/time differences)."""
    if y.ndim != 2 or y.shape[0] < 2:
        return {"stereo": False, "note": "Mono recording: no direction information (like listening with one ear)."}
    L, R = np.asarray(y[0], dtype=np.float64), np.asarray(y[1], dtype=np.float64)
    if np.allclose(L, R, atol=1e-4):
        return {"stereo": False, "note": "Both channels are identical (dual mono): the sound is centered, no direction cues."}
    frame = int(0.1 * sr)
    n = len(L) // frame
    if n == 0:
        return {"stereo": True, "note": "too short"}
    Lf, Rf = L[:n * frame].reshape(n, frame), R[:n * frame].reshape(n, frame)
    pl, pr = (Lf ** 2).mean(1) + 1e-12, (Rf ** 2).mean(1) + 1e-12
    level = _db(pl + pr)
    active = level > level.max() - 30
    ild = _db(pr) - _db(pl)  # + = right louder

    # ITD by GCC-PHAT, |lag| <= 1 ms (head-sized microphone spacing)
    maxlag = int(0.001 * sr)
    itd = np.full(n, np.nan)
    for i in np.where(active)[0]:
        X = np.fft.rfft(Lf[i], n=2 * frame)
        Y = np.fft.rfft(Rf[i], n=2 * frame)
        G = X * np.conj(Y)
        cc = np.fft.irfft(G / (np.abs(G) + 1e-12))
        cc = np.concatenate([cc[-maxlag:], cc[:maxlag + 1]])
        if cc.max() > 0.15:
            itd[i] = (np.argmax(cc) - maxlag) / sr  # + = left channel lags = source on the right
    coh = float(np.corrcoef(L, R)[0, 1]) if np.std(L) > 0 and np.std(R) > 0 else 1.0

    # combine: 1 ms ITD or 12 dB ILD ~ fully to one side
    pos = np.clip(ild / 12.0, -1, 1)
    have_itd = ~np.isnan(itd)
    pos = np.where(have_itd & (np.abs(np.nan_to_num(itd)) > 5e-5), np.clip(0.5 * pos + 0.5 * np.nan_to_num(itd) / 6e-4, -1, 1), pos)
    pa = pos[active]
    t = (np.arange(n) * frame / sr)[active]

    def where(p):
        a = abs(p)
        side = "right" if p > 0 else "left"
        return "center" if a < 0.15 else (f"slightly {side}" if a < 0.4 else (side if a < 0.75 else f"far {side}"))

    overall = float(np.median(pa)) if pa.size else 0.0
    movement = None
    if pa.size >= 10:
        k = max(2, pa.size // 5)
        start, end = float(np.median(pa[:k])), float(np.median(pa[-k:]))
        if abs(end - start) > 0.35:
            movement = f"moves from {where(start)} to {where(end)}"
    timeline = []
    if pa.size:
        step = max(1, pa.size // 12)
        timeline = [[round(float(t[i]), 1), where(float(np.median(pa[i:i + step])))] for i in range(0, pa.size, step)]
    return {
        "stereo": True,
        "overall_direction": where(overall),
        "lateral_position_-1_left_+1_right": round(overall, 2),
        "level_difference_db_right_minus_left": round(float(np.median(ild[active])), 1) if active.any() else 0.0,
        "time_difference_ms": round(float(np.nanmedian(itd[active]) * 1000), 3) if np.any(have_itd & active) else None,
        "width": ("narrow / point-like source" if coh > 0.9 else "moderately wide" if coh > 0.5
                  else "wide, enveloping (diffuse sound or room ambience)" if coh > 0.1 else "very wide / out of phase"),
        "channel_correlation": round(coh, 2),
        "movement": movement,
        "direction_over_time": timeline,
    }


def source_direction(ys: np.ndarray, sr: int, spans: list[list[float]]) -> dict | None:
    """Where one sound source sits, like turning toward it in a mix: within each of its
    occurrences, keep only the time-frequency cells it adds (>= 6 dB above that frequency's
    level in the surrounding seconds), and compare left vs right energy in those cells."""
    if ys.ndim != 2 or ys.shape[0] < 2:
        return None
    n_fft, hop = 1024, 256
    total = ys.shape[1] / sr
    pos, wts = [], []

    def stft(x):
        if len(x) < n_fft:
            x = np.pad(x, (0, n_fft - len(x)))
        n = 1 + (len(x) - n_fft) // hop
        idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
        return np.abs(np.fft.rfft(x[idx] * np.hanning(n_fft), axis=1)) ** 2

    for a, b in spans:
        a, b = max(0.0, a), min(total, b)
        ca, cb = max(0.0, a - 2.0), min(total, b + 2.0)
        ctx = [stft(ys[0, int(ca * sr):int(a * sr)] + ys[1, int(ca * sr):int(a * sr)]) if a - ca > 0.1 else None,
               stft(ys[0, int(b * sr):int(cb * sr)] + ys[1, int(b * sr):int(cb * sr)]) if cb - b > 0.1 else None]
        ctx = [c for c in ctx if c is not None and len(c)]
        Lw, Rw = stft(ys[0, int(a * sr):int(b * sr)]), stft(ys[1, int(a * sr):int(b * sr)])
        if not len(Lw):
            continue
        ref = np.median(np.vstack(ctx), axis=0) if ctx else np.median(Lw + Rw, axis=0)
        mine = (Lw + Rw) > 4.0 * (ref[None, :] + 1e-12)  # +6 dB over context
        mine[:, :4] = False  # ignore DC / sub-bass
        for i in np.where(mine.sum(axis=1) >= 3)[0]:
            el, er = Lw[i, mine[i]].sum(), Rw[i, mine[i]].sum()
            pos.append(float(np.clip((_db(er) - _db(el)) / 12.0, -1, 1)))
            wts.append(float(el + er))
    if len(pos) < 3:
        return None
    pos, wts = np.array(pos), np.array(wts)

    def where(p):
        a = abs(p)
        side = "right" if p > 0 else "left"
        return "center" if a < 0.15 else (f"slightly {side}" if a < 0.4 else (side if a < 0.75 else f"far {side}"))

    order = np.argsort(pos)
    cdf = np.cumsum(wts[order]) / wts.sum()
    med = float(pos[order][np.searchsorted(cdf, 0.5)])  # energy-weighted median
    out = {"direction": where(med), "lateral_-1_1": round(med, 2)}
    if len(pos) >= 12:
        k = max(3, len(pos) // 4)
        s0, s1 = float(np.median(pos[:k])), float(np.median(pos[-k:]))
        if abs(s1 - s0) > 0.4:
            out["movement"] = f"moves from {where(s0)} to {where(s1)}"
    return out


def motion(y: np.ndarray, sr: int) -> dict:
    """Approaching / receding / passing by, from loudness and pitch (Doppler) trends."""
    import librosa

    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 2:
        y = y.mean(axis=0)
    dur = len(y) / sr
    if dur < 2.0:
        return {"motion": "too short to judge"}
    hop = int(0.05 * sr)
    rms = librosa.feature.rms(y=y.astype(np.float32), frame_length=hop * 2, hop_length=hop)[0]
    db = _db(rms ** 2 + 1e-12)
    k = max(1, len(db) // 10)
    sm = np.convolve(db, np.ones(k) / k, mode="same")
    # judging approach/retreat only makes sense for a sound that keeps going
    from scipy.signal import find_peaks

    # Motion is judged only for one continuous sound: separate events (meows, words, knocks)
    # rise and fall on their own and would read as "coming and going".
    peaks, _ = find_peaks(db, prominence=10, distance=max(1, int(0.3 * sr / hop)))
    continuous = float(np.mean(db > db.max() - 30))
    if continuous < 0.6 or len(peaks) >= 2:
        return {"motion": "no clear approach or retreat",
                "note": "separate sound events, not one continuous source: motion not judged"}
    edge = max(1, len(sm) // 6)
    first, last = float(np.median(sm[:edge])), float(np.median(sm[-edge:]))
    imax = int(np.argmax(sm[edge:-edge])) + edge if len(sm) > 2 * edge else int(np.argmax(sm))
    peak = float(sm[imax])
    # Doppler: dominant spectral line before vs after the loudness peak
    S = np.abs(librosa.stft(y.astype(np.float32), n_fft=4096, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=4096)
    band = (freqs > 60) & (freqs < 2000)
    dom = freqs[band][np.argmax(S[band], axis=0)]
    doppler = None
    if 0.2 * len(sm) < imax < 0.8 * len(sm):
        a = dom[max(0, imax - 3 * k):max(1, imax - k)]
        b = dom[imax + k:imax + 3 * k]
        if a.size and b.size:
            shift = 12 * np.log2(np.median(b) / np.median(a))
            if -4 < shift < -0.4:
                doppler = round(float(shift), 2)
    if doppler is not None and peak - max(first, last) > 6:
        verdict = "passes by: approaches, goes past (pitch drops: Doppler), then recedes"
    elif peak - first > 8 and peak - last > 8 and 0.2 * len(sm) < imax < 0.8 * len(sm):
        verdict = "comes closer then moves away (or swells and fades)"
    elif last - first > 8 and np.corrcoef(np.arange(len(sm)), sm)[0, 1] > 0.6:
        verdict = "approaching / getting louder"
    elif first - last > 8 and np.corrcoef(np.arange(len(sm)), sm)[0, 1] < -0.6:
        verdict = "moving away / fading out"
    else:
        verdict = "no clear approach or retreat"
    return {"motion": verdict, "level_start_end_peak_db": [round(first, 1), round(last, 1), round(peak, 1)],
            "loudest_at_s": round(imax * hop / sr, 2), "doppler_shift_semitones": doppler}
