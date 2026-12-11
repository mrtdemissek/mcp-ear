"""Tests for the 'human ear' layer: sound events, psychoacoustics, space, voice.

Signals are synthesized so the right answer is known. The YAMNet tests download the
weights (~15 MB) once into MCP_EAR_CACHE / the user cache.
"""

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import fftconvolve, lfilter

from mcp_ear import perception as P
from mcp_ear import sounds, voice, voicefeat, yamnet

SR = 22050


def spl(level_db):
    """Sine amplitude that plays at `level_db` SPL under the assumed playback calibration."""
    return np.sqrt(2) * 10 ** ((level_db - P.FULL_SCALE_SPL) / 20)


def vowel_voice(seconds=3.0, f0=120.0, jitter=0.0, shimmer=0.0, noise=0.0, sr=16000, seed=0):
    """A crude synthetic voice: glottal pulse train with intonation and syllable rhythm,
    shaped by three vowel formants."""
    rng = np.random.default_rng(seed)
    out = np.zeros(int(seconds * sr))
    t = 0.0
    while t < seconds - 0.02:
        f = f0 * (1 + 0.08 * np.sin(2 * np.pi * 0.5 * t)) * (1 + jitter * rng.standard_normal())
        a = (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t) ** 2) * (1 + shimmer * rng.standard_normal())
        i = int(t * sr)
        if i < len(out):
            out[i] += a
        t += 1.0 / f
    y = lfilter([1], [1, -0.95], out)
    for F, B in [(700, 80), (1220, 90), (2600, 120)]:
        r, th = np.exp(-np.pi * B / sr), 2 * np.pi * F / sr
        y = lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], y)
    y = y / np.abs(y).max() * 0.5
    y = y + noise * rng.standard_normal(len(y)) * np.abs(y).mean()
    return y.astype(np.float32)


# ------------------------------------------------------------ YAMNet front end (no weights)

def test_yamnet_patches_shape():
    y = np.zeros(16000 * 3, dtype=np.float32)
    p = yamnet.patches(y)
    # 3 s -> patches every 0.48 s, each 96 frames x 64 mel bands
    assert p.shape[1:] == (96, 64)
    assert p.shape[0] == 6


def test_yamnet_class_map():
    names = yamnet.class_names()
    assert len(names) == 521
    for must in ("Dog", "Cat", "Meow", "Car", "Motorcycle", "Wind", "Glass", "Sliding door", "Cough"):
        assert must in names


def test_query_resolution():
    idx, _ = sounds.resolve_query("door")
    names = [yamnet.class_names()[i] for i in idx]
    assert names[0] == "Door" and "Sliding door" in names and "Doorbell" not in names
    cat = [yamnet.class_names()[i] for i in sounds.resolve_query("cat")[0]]
    assert "Cat" in cat and "Cattle, bovinae" not in cat
    assert "Scary music" not in [yamnet.class_names()[i] for i in sounds.resolve_query("car")[0]]
    idx, sugg = sounds.resolve_query("window opening")
    assert not idx and sugg  # not a class: suggestions instead


# ------------------------------------------------------------ YAMNet network (downloads weights)

@pytest.fixture(scope="module")
def net():
    try:
        return yamnet.get()
    except RuntimeError as e:  # offline CI
        pytest.skip(f"YAMNet weights unavailable: {e}")


def test_yamnet_hears_noise_and_tone(net):
    rng = np.random.default_rng(0)
    names = yamnet.class_names()
    _, s, emb = yamnet.classify((rng.standard_normal(16000 * 3) * 0.3).astype(np.float32))
    assert emb.shape[1] == 1024
    top = {names[i] for i in np.argsort(s.mean(0))[::-1][:8]}
    assert top & {"White noise", "Static", "Noise", "Pink noise", "Environmental noise"}

    t = np.arange(16000 * 3) / 16000
    beep = (0.4 * np.sin(2 * np.pi * 1000 * t) * (np.sin(2 * np.pi * 2 * t) > 0)).astype(np.float32)
    _, s, _ = yamnet.classify(beep)
    top = {names[i] for i in np.argsort(s.max(0))[::-1][:8]}
    assert top & {"Beep, bleep", "Sine wave", "Alarm", "Buzzer", "Busy signal", "Dial tone", "Telephone dialing, DTMF"}


def test_find_sound_returns_curve(net):
    rng = np.random.default_rng(1)
    times, s, _ = yamnet.classify((rng.standard_normal(16000 * 2) * 0.2).astype(np.float32))
    res = sounds.find(times, s, ["Dog", "window opening"])
    assert "score_over_time" in res["Dog"]
    assert res["window opening"]["try_instead"]


# ------------------------------------------------------------ psychoacoustics

def test_loudness_sone_scale():
    t = np.arange(2 * SR) / SR
    n40 = P.psychoacoustics(spl(40) * np.sin(2 * np.pi * 1000 * t), SR)["loudness_sones_n5"]
    n60 = P.psychoacoustics(spl(60) * np.sin(2 * np.pi * 1000 * t), SR)["loudness_sones_n5"]
    n80 = P.psychoacoustics(spl(80) * np.sin(2 * np.pi * 1000 * t), SR)["loudness_sones_n5"]
    assert abs(n40 - 1.0) < 0.05          # 1 kHz @ 40 dB = 1 sone by definition
    assert 3.3 < n60 < 5.0                # ~4 sones
    assert 12 < n80 < 21                  # ~16 sones: +10 phon doubles loudness


def test_sharpness_and_harshness():
    rng = np.random.default_rng(0)
    n = 2 * SR
    f = np.fft.rfftfreq(n, 1 / SR)

    def band_noise(lo, hi, level=60):
        x = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * ((f > lo) & (f < hi)), n=n)
        return x * 10 ** ((level - P.FULL_SCALE_SPL) / 20) / x.std()

    ref = P.psychoacoustics(band_noise(920, 1080), SR)
    assert 0.85 < ref["sharpness_acum"] < 1.15  # 1 acum by definition
    hiss = P.psychoacoustics(band_noise(4000, 11000), SR)
    assert hiss["sharpness_acum"] > 3 and hiss["in_words"]["sharpness"] in ("sharp / shrill", "piercing")
    assert hiss["sensory_pleasantness_0_1"] < ref["sensory_pleasantness_0_1"]

    t = np.arange(n) / SR
    rough = P.psychoacoustics(spl(60) * (1 + np.sin(2 * np.pi * 70 * t)) / 2 * np.sin(2 * np.pi * 1000 * t), SR)
    assert 0.8 < rough["roughness_asper"] < 1.2
    wobble = P.psychoacoustics(spl(60) * (1 + np.sin(2 * np.pi * 4 * t)) / 2 * np.sin(2 * np.pi * 1000 * t), SR)
    assert 0.8 < wobble["fluctuation_vacil"] < 1.2 and wobble["roughness_asper"] < 0.2


def test_lufs_of_full_scale_sine():
    t = np.arange(3 * 48000) / 48000
    # BS.1770: a 0 dBFS 1 kHz sine in one channel reads about -3.01 LUFS
    assert abs(P.lufs(np.sin(2 * np.pi * 1000 * t), 48000)["integrated_lufs"] + 3.0) < 0.2


def test_reverb_estimate():
    rng = np.random.default_rng(1)
    y = np.zeros(6 * SR)
    for s0 in (0.5, 2.5, 4.5):
        a = int(s0 * SR)
        y[a:a + int(0.2 * SR)] = rng.standard_normal(int(0.2 * SR)) * 0.3
    for rt in (0.3, 1.0):
        n = int(1.5 * rt * SR)
        ir = rng.standard_normal(n) * np.exp(-6.91 * np.arange(n) / SR / rt)
        ir[0] = 1
        wet = fftconvolve(y, ir)[:len(y)]
        est = P.reverberation(wet / np.abs(wet).max() / 2, SR)["rt60_s"]
        assert est is not None and abs(est - rt) / rt < 0.25


def test_direction_and_movement():
    rng = np.random.default_rng(2)
    src = rng.standard_normal(4 * SR) * 0.1
    d = int(0.0005 * SR)  # right ear 0.5 ms late -> source on the left
    left = P.spatial(np.stack([src, np.concatenate([np.zeros(d), src[:-d]])]), SR)
    assert "left" in left["overall_direction"]
    pos = np.linspace(-0.9, 0.9, len(src))
    moving = P.spatial(np.stack([src * np.sqrt((1 - pos) / 2), src * np.sqrt((1 + pos) / 2)]), SR)
    assert moving["movement"] and moving["movement"].endswith("right")
    assert P.spatial(src, SR)["stereo"] is False


def test_passing_car_doppler():
    t = np.arange(6 * SR) / SR
    v, c, f0 = 20.0, 343.0, 120.0
    x = v * (t - 3)
    r = np.sqrt(x ** 2 + 100)
    ph = 2 * np.pi * np.cumsum(f0 * c / (c + v * x / r)) / SR
    car = sum(np.sin(k * ph) / k for k in (1, 2, 3)) / r * 3
    m = P.motion(car, SR)
    assert m["motion"].startswith("passes by") and m["doppler_shift_semitones"] < -0.5


def test_startle_and_hum():
    rng = np.random.default_rng(3)
    t = np.arange(6 * SR) / SR
    y = rng.standard_normal(len(t)) * 0.003 + 0.01 * np.sin(2 * np.pi * 50 * t)
    y[3 * SR:int(3.05 * SR)] += rng.standard_normal(int(0.05 * SR)) * 0.5
    jumps = P.startles(y, SR)
    assert any(abs(j["time_s"] - 3.0) < 0.1 for j in jumps)
    assert "50 Hz" in P.background_foreground(y, SR)["background_character"]


# ------------------------------------------------------------ voice

def test_voice_measures_follow_hoarseness():
    clean = voicefeat.measure(vowel_voice())
    rough = voicefeat.measure(vowel_voice(jitter=0.01, shimmer=0.1, noise=0.15))
    assert abs(clean["f0_median_hz"] - 120) < 10
    assert rough["hnr_db"] < clean["hnr_db"] - 3
    assert rough["jitter_local_pct"] > clean["jitter_local_pct"]


def test_emotion_model_is_a_distribution():
    m = voice.model()
    n = len(m["mean"])
    p = voice.emotion_probs(np.array(m["mean"]))  # the average voice
    assert set(p) == {"angry", "disgusted", "fearful", "happy", "neutral", "sad"}
    assert abs(sum(p.values()) - 1) < 1e-6
    assert len(m["coef"][0]) == n
    p = voice.emotion_probs(np.full(n, np.nan))  # unmeasurable input falls back to medians
    assert abs(sum(p.values()) - 1) < 1e-6


def test_condition_flags_hoarse_against_baseline():
    norms = voice.model()["neutral_norms"]
    base = voicefeat.measure(vowel_voice(seconds=4))
    rough = voicefeat.measure(vowel_voice(seconds=4, jitter=0.012, shimmer=0.12, noise=0.2))
    cond = voice._condition(rough, base, norms, ["coughing"])
    same = voice._condition(base, base, norms, [])
    assert cond["hoarse_or_rough"]["score"] > same["hoarse_or_rough"]["score"] + 1
    assert cond["illness_cues"]["level"] in ("possible", "likely")
    assert same["illness_cues"]["level"] == "no sign"


# ------------------------------------------------------------ end to end

def test_perceive_end_to_end(tmp_path, net):
    from mcp_ear import server

    rng = np.random.default_rng(4)
    t = np.arange(5 * SR) / SR
    pos = np.linspace(-0.8, 0.8, len(t))
    bg = rng.standard_normal(len(t)) * 0.01
    beep = 0.3 * np.sin(2 * np.pi * 1000 * t) * ((t % 1.0) < 0.2)
    stereo = np.stack([bg + beep * np.sqrt((1 - pos) / 2), bg + beep * np.sqrt((1 + pos) / 2)]).T
    p = tmp_path / "scene.wav"
    sf.write(p, stereo, SR)
    rep = server.perceive(str(p), words=False)
    assert rep["narrative"] and rep["narrative"][0].startswith("Gist")
    assert rep["space"]["direction"]["stereo"] is True
    assert rep["scene"]["timeline"]
    assert any(s.startswith("Feel:") for s in rep["narrative"])


def test_tool_errors_are_readable():
    from mcp_ear import server

    with pytest.raises(server.ToolError, match="File not found"):
        server.hear_voice("/no/such/file.wav")


def test_no_startle_from_file_start():
    rng = np.random.default_rng(5)
    y = np.concatenate([np.zeros(int(0.05 * SR)), rng.standard_normal(3 * SR) * 0.3])
    assert P.startles(y, SR) == []


def test_generic_label_counts_toward_category_share():
    names = yamnet.class_names()
    scores = np.zeros((10, len(names)))
    scores[:, names.index("Music")] = 0.99  # music, nothing more specific
    out = sounds.summarize(np.arange(10) * yamnet.PATCH_HOP_S, scores)
    assert out["categories_pct_of_time"].get("music") == 100
