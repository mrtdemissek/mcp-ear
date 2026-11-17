"""Tests with synthesized sounds whose 'right answer' we know in advance."""

import numpy as np
import pytest
import soundfile as sf

from mcp_ear import analysis, audio, server

SR = 22050


def tone(freq, seconds, sr=SR, amp=0.5):
    t = np.arange(int(seconds * sr)) / sr
    # a few harmonics so it sounds (and analyzes) like an instrument, not a pure sine
    y = sum(amp / k * np.sin(2 * np.pi * freq * k * t) for k in (1, 2, 3))
    fade = np.minimum(1, np.minimum(t, t[::-1]) / 0.01)
    return (y * fade / 1.8).astype(np.float32)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("audio")
    out = {}

    out["a4"] = d / "a4.wav"
    sf.write(out["a4"], tone(440.0, 3.0), SR)

    # C major scale, 0.4 s per note
    midis = [60, 62, 64, 65, 67, 69, 71, 72]
    scale = np.concatenate([tone(440 * 2 ** ((m - 69) / 12), 0.4) for m in midis])
    out["scale"] = d / "scale.flac"
    sf.write(out["scale"], scale, SR)

    # click track at 120 BPM with a 1 s silent gap in the middle
    y = np.zeros(int(10 * SR), dtype=np.float32)
    click = tone(1000, 0.03, amp=0.9)
    for i in range(20):
        t = i * 0.5
        if 4.0 <= t < 5.5:
            continue
        s = int(t * SR)
        y[s:s + len(click)] += click
    out["clicks"] = d / "clicks.wav"
    sf.write(out["clicks"], y, SR)

    rng = np.random.default_rng(0)
    out["noise"] = d / "noise.wav"
    sf.write(out["noise"], (rng.standard_normal(SR * 3) * 0.2).astype(np.float32), SR)
    return {k: str(v) for k, v in out.items()}


def test_info(files):
    i = audio.info(files["a4"]).as_dict()
    assert abs(i["duration_s"] - 3.0) < 0.01
    assert i["sample_rate"] == SR and i["channels"] == 1


def test_missing_file():
    with pytest.raises(audio.AudioLoadError):
        audio.load("does/not/exist.wav")


def test_pitch_of_a4(files):
    y, sr = audio.load(files["a4"])
    p = analysis.pitch_summary(y, sr)
    assert p["median_note"] == "A4"
    assert abs(p["median_hz"] - 440) < 3


def test_melody_of_scale(files):
    y, sr = audio.load(files["scale"])
    m = analysis.melody(y, sr)
    assert m["sequence"].split() == ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"]


def test_key_of_scale(files):
    y, sr = audio.load(files["scale"])
    k = analysis.key_estimate(y, sr)
    assert k["key"] in ("C major", "A minor")  # relative keys share the same notes


def test_tempo_and_silence(files):
    y, sr = audio.load(files["clicks"])
    r = analysis.rhythm(y, sr)
    assert abs(r["tempo_bpm"] - 120) < 3 or abs(r["tempo_bpm"] - 60) < 2
    s = analysis.silences(y, sr)
    assert any(g[0] <= 4.2 and g[1] >= 5.3 for g in s["silent_gaps_s"])


def test_noise_is_noisy(files):
    y, sr = audio.load(files["noise"])
    res = analysis.analyze(y, sr)
    assert res["spectrum"]["noisiness_spectral_flatness_0_1"] > 0.3
    assert any("Noise-like" in h for h in res["plain_language_hints"])


def test_tool_analyze_window(files):
    res = server.analyze(files["clicks"], start=2.0, duration=3.0)
    assert abs(res["duration_s"] - 3.0) < 0.05


@pytest.mark.parametrize("line,is_fake", [
    ("Altyazı M.K.", True),
    ("MÜZİK ÇALIYOR", True),
    ("Şarkı çalıyor", True),
    ("Thanks for watching!", True),
    ("Üstüne titrerim sonsuza kadar", False),
    ("Hello Claude. This is a test of your new ear.", False),
])
def test_hallucination_filter(line, is_fake):
    from mcp_ear.transcribe import _HALLUCINATIONS

    assert bool(_HALLUCINATIONS.search(line)) is is_fake


def test_tool_spectrogram_returns_png(files):
    caption, img = server.spectrogram(files["scale"], start=0.5, duration=2.0)
    assert "Spectrogram" in caption
    assert img.data[:8] == b"\x89PNG\r\n\x1a\n"
