"""Hearing how someone sounds: emotion, energy, and the condition of the voice.

People judge mood and health from a voice through a handful of cues: how high and how
varied the pitch is, how loud and fast they talk, how long they pause, and the quality of
the sound itself (rough, breathy, strained, weak). This module measures those cues, runs a
small emotion model trained on acted emotional speech (CREMA-D), and explains its reading
in the same terms a listener would use. If a recording of the same person's normal voice
is given, everything is judged against that baseline instead of population norms, which
is how a friend notices "you sound off today".

None of this is a diagnosis. Emotion from voice alone is uncertain even for people.
"""

from __future__ import annotations

import json
import math
from importlib import resources

import numpy as np

from . import voicefeat, yamnet

SR = 16000
_MODEL: dict | None = None

# Rough positions on Russell's circumplex: (arousal, valence) in -1..1
CIRCUMPLEX = {"angry": (0.8, -0.6), "happy": (0.5, 0.8), "fearful": (0.6, -0.6),
              "sad": (-0.6, -0.6), "disgusted": (0.2, -0.7), "neutral": (0.0, 0.0)}

SPEECH_CLASSES = ["Speech", "Child speech, kid speaking", "Conversation", "Narration, monologue",
                  "Babbling", "Shout", "Bellow", "Yell", "Screaming", "Whispering", "Speech synthesizer",
                  "Children shouting"]
VOCAL_EVENTS = {
    "Laughter": "laughing", "Giggle": "giggling", "Chuckle, chortle": "chuckling", "Belly laugh": "laughing hard",
    "Snicker": "snickering", "Crying, sobbing": "crying / sobbing", "Whimper": "whimpering", "Wail, moan": "wailing / moaning",
    "Sigh": "sighing", "Groan": "groaning", "Gasp": "gasping", "Pant": "panting", "Breathing": "audible breathing",
    "Cough": "coughing", "Sneeze": "sneezing", "Sniff": "sniffing", "Throat clearing": "clearing throat",
    "Wheeze": "wheezing", "Snoring": "snoring", "Hiccup": "hiccups", "Shout": "shouting", "Yell": "yelling",
    "Screaming": "screaming", "Whispering": "whispering", "Singing": "singing", "Humming": "humming",
    "Whistling": "whistling",
}
ILLNESS_SOUNDS = {"Cough", "Sneeze", "Sniff", "Throat clearing", "Wheeze"}


def model() -> dict:
    global _MODEL
    if _MODEL is None:
        with resources.files("mcp_ear.data").joinpath("emotion_model.json").open(encoding="utf-8") as f:
            _MODEL = json.load(f)
    return _MODEL


def emotion_probs(vec: np.ndarray) -> dict[str, float]:
    m = model()
    x = np.array(vec, dtype=np.float64)
    bad = ~np.isfinite(x)
    x[bad] = np.asarray(m["fill"])[bad]
    scale = np.asarray(m["scale"], dtype=np.float64)
    z = (x - np.asarray(m["mean"])) / np.where(scale > 1e-9, scale, 1.0)
    z = np.clip(z, -8, 8)  # far-out values (odd recordings) shouldn't dominate
    logits = np.asarray(m["coef"]) @ z + np.asarray(m["intercept"])
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return {c: float(v) for c, v in zip(m["classes"], p)}


def _pct_position(value: float, norm: dict) -> str:
    """Where a value falls against the neutral-speech percentiles."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "unknown"
    if value < norm["5"]:
        return "very low"
    if value < norm["25"]:
        return "low"
    if value <= norm["75"]:
        return "typical"
    if value <= norm["95"]:
        return "high"
    return "very high"


def _z(value, norm):
    """Robust z-score from percentiles (IQR/1.35 as sigma)."""
    if value is None or not np.isfinite(value):
        return 0.0
    sigma = max((norm["75"] - norm["25"]) / 1.35, 1e-6)
    return float((value - norm["50"]) / sigma)


def _ref(feats_base: dict | None, key: str, norms: dict):
    """Reference distribution for a feature: the speaker's baseline if given, else population."""
    n = dict(norms[key])
    if feats_base is not None and np.isfinite(feats_base.get(key, np.nan)):
        # center on the speaker's own value, keep the population spread
        shift = feats_base[key] - n["50"]
        n = {k: v + shift for k, v in n.items()}
    return n


def speech_mask(scores: np.ndarray) -> np.ndarray:
    names = yamnet.class_names()
    idx = [names.index(c) for c in SPEECH_CLASSES]
    return scores[:, idx].max(axis=1)


def _segments(times, sp, thr=0.3, min_len_s=1.0):
    """Speech spans [(start_s, end_s)] from per-patch speech scores."""
    on = sp >= thr
    spans, s = [], None
    for i, v in enumerate(on):
        if v and s is None:
            s = i
        if (not v or i == len(on) - 1) and s is not None:
            e = i if v else i - 1
            a, b = float(times[s]), float(times[e]) + yamnet.PATCH_S
            if spans and a - spans[-1][1] < 0.6:
                spans[-1] = (spans[-1][0], b)
            else:
                spans.append((a, b))
            s = None
    return [(a, b) for a, b in spans if b - a >= min_len_s]


def _measure(y: np.ndarray, emb_mean: np.ndarray, cpps_seconds: float = 20.0):
    feats = voicefeat.measure(y, SR, cpps_seconds=cpps_seconds)
    vec = voicefeat.model_vector(feats, voicefeat.mfcc_stats(y, SR), emb_mean)
    return feats, emotion_probs(vec)


def _av(probs: dict) -> tuple[float, float]:
    a = sum(p * CIRCUMPLEX[c][0] for c, p in probs.items())
    v = sum(p * CIRCUMPLEX[c][1] for c, p in probs.items())
    return a, v


def _words_av(a: float, v: float) -> str:
    ar = "high-energy" if a > 0.35 else "low-energy" if a < -0.2 else "moderate-energy"
    va = "positive" if v > 0.25 else "negative" if v < -0.25 else "neutral-toned"
    return f"{ar}, {va}"


def speech_snr_db(y: np.ndarray) -> float:
    """Rough speech-to-background ratio: loud speech frames vs the quietest frames."""
    hop, win = 160, 400
    if len(y) < win * 4:
        return float("nan")
    n = 1 + (len(y) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    db = 10 * np.log10(np.mean(y[idx].astype(np.float64) ** 2, axis=1) + 1e-12)
    return float(np.percentile(db, 90) - np.percentile(db, 5))


def _condition(f: dict, base: dict | None, norms: dict, events: list[str], snr: float = float("inf")) -> dict:
    """Voice-condition readings with the evidence behind each."""
    def zz(k):
        return _z(f.get(k, np.nan), _ref(base, k, norms))

    out = {}
    hnr, cpps, shim, jit = zz("hnr_db"), zz("cpps_db"), zz("shimmer_local_pct"), zz("jitter_local_pct")
    hf, vf = zz("high_freq_ratio_db"), zz("voiced_fraction")
    rough = (-hnr) * 0.35 + (-cpps) * 0.35 + shim * 0.15 + jit * 0.15
    ev = []
    if hnr < -1.2:
        ev.append(f"less harmonic, more noise in the voice (HNR {f['hnr_db']:.1f} dB)")
    if cpps < -1.2:
        ev.append(f"weak voice periodicity (CPPS {f['cpps_db']:.1f} dB)")
    if shim > 1.2:
        ev.append(f"unsteady loudness cycle to cycle (shimmer {f['shimmer_local_pct']:.1f}%)")
    if jit > 1.2:
        ev.append(f"unsteady pitch cycle to cycle (jitter {f['jitter_local_pct']:.2f}%)")
    out["hoarse_or_rough"] = _lvl(rough, ev)

    breath = (-hnr) * 0.4 + hf * 0.3 + (-cpps) * 0.3
    ev = []
    if hf > 1.0:
        ev.append("extra high-frequency hiss (air escaping through the voice)")
    if hnr < -1.0:
        ev.append("noisy rather than clear tone")
    out["breathy"] = _lvl(breath, ev)

    alpha, ham, loudr = zz("alpha_ratio_db"), zz("hammarberg_db"), zz("loudness_sd_db")
    # Absolute pitch only means something against the same speaker: against a mixed population
    # norm, most women's voices would read as "raised".
    f0z = zz("f0_mean_st") if base is not None else 0.0
    tense = (-alpha) * 0.4 + (-ham) * 0.3 + f0z * 0.3
    ev = []
    if alpha < -1.0:
        ev.append("bright, pressed spectrum (strong upper harmonics)")
    if f0z > 1.0:
        ev.append("raised pitch")
    out["strained_or_tense"] = _lvl(tense, ev)

    f0sd, rate, pause, disp = zz("f0_sd_st"), zz("syllables_per_s"), zz("pause_fraction"), zz("formant_dispersion_hz")
    tired = (-f0sd) * 0.25 + (-rate) * 0.25 + pause * 0.2 + (-loudr) * 0.1 + (-disp) * 0.1 + (-f0z) * 0.1
    ev = []
    if f0sd < -1.0:
        ev.append("flat, monotone pitch")
    if rate < -1.0:
        ev.append("slow speech")
    if pause > 1.0:
        ev.append("long or frequent pauses")
    if disp < -1.0:
        ev.append("less crisp articulation")
    if f0z < -1.0:
        ev.append("lowered pitch")
    out["tired_or_low_energy"] = _lvl(tired, ev)

    if np.isfinite(snr) and snr < 25:
        # Background noise lowers HNR/CPPS exactly like a rough voice does: don't over-read it.
        for k in ("hoarse_or_rough", "breathy"):
            if out[k]["level"] == "likely":
                out[k]["level"] = "possible"
            if out[k]["level"] != "no sign":
                out[k]["evidence"].append(f"but the recording is noisy (speech only ~{snr:.0f} dB above the "
                                          "background), which mimics a rough voice")
    unvoiced = f.get("voiced_fraction", 1) < 0.12 and (not np.isfinite(snr) or snr >= 25)
    if "whispering" in events or unvoiced:
        ev = (["whispering heard"] if "whispering" in events else []) + (["almost no voiced sound"] if unvoiced else [])
        out["whisper"] = {"level": "likely" if len(ev) == 2 else "possible", "evidence": ev}
    sick = [e for e in events if e in ("coughing", "sneezing", "sniffing", "clearing throat", "wheezing")]
    hoarse_lvl = out["hoarse_or_rough"]["level"]
    if sick or hoarse_lvl == "likely":
        score = len(sick) + (1 if hoarse_lvl == "likely" else 0) + (0.5 if out["tired_or_low_energy"]["level"] != "no sign" else 0)
        out["illness_cues"] = {
            "level": "likely" if score >= 2 else "possible",
            "evidence": sick + (["hoarse voice"] if hoarse_lvl == "likely" else [])
            + (["low energy"] if out["tired_or_low_energy"]["level"] != "no sign" else []),
            "note": "Cues that often go with a cold, sore throat or fatigue; not a diagnosis.",
        }
    else:
        out["illness_cues"] = {"level": "no sign", "evidence": []}
    return out


def _lvl(score: float, evidence: list[str]) -> dict:
    level = "likely" if score > 1.4 and len(evidence) >= 2 else "possible" if score > 0.8 and evidence else "no sign"
    return {"level": level, "score": round(score, 2), "evidence": evidence if level != "no sign" else []}


def _describe_prosody(f: dict, base: dict | None, norms: dict) -> dict:
    def pos(k):
        return _pct_position(f.get(k, np.nan), _ref(base, k, norms))

    f0 = f.get("f0_median_hz", np.nan)
    register = None
    if np.isfinite(f0):
        register = ("very low" if f0 < 90 else "low" if f0 < 145 else "middle" if f0 < 190 else
                    "high" if f0 < 280 else "very high")
    tilt = _z(f.get("alpha_ratio_db", np.nan), norms["alpha_ratio_db"])
    effort = ("raised / projected (or shouting)" if tilt < -1.3 else "slightly raised" if tilt < -0.6 else
              "soft" if tilt > 1.0 else "normal")
    return {
        "pitch_hz": round(f0, 1) if np.isfinite(f0) else None,
        "voice_register": register,
        "register_note": "Typical adult male voices sit around 85-155 Hz, adult female 165-255 Hz, "
                         "children higher; pitch alone doesn't determine who is speaking.",
        "pitch_variation": {"very low": "monotone", "low": "flat", "typical": "normal", "high": "lively",
                            "very high": "very animated", "unknown": "unknown"}[pos("f0_sd_st")],
        "speaking_rate": {"very low": "very slow", "low": "slow", "typical": "normal", "high": "fast",
                          "very high": "very fast", "unknown": "unknown"}[pos("syllables_per_s")],
        "syllables_per_s": round(f.get("syllables_per_s", float("nan")), 2),
        "pauses": {"very low": "hardly any", "low": "few", "typical": "normal", "high": "many / long",
                   "very high": "very many / long", "unknown": "unknown"}[pos("pause_fraction")],
        "loudness_dynamics": {"very low": "flat", "low": "even", "typical": "normal", "high": "dynamic",
                              "very high": "very dynamic", "unknown": "unknown"}[pos("loudness_sd_db")],
        "vocal_effort": effort,
        "pitch_contour": ("falling" if f.get("f0_slope_st_per_s", 0) < -1.5 else
                          "rising" if f.get("f0_slope_st_per_s", 0) > 1.5 else "level"),
    }


def assess(y: np.ndarray, times: np.ndarray | None = None, scores: np.ndarray | None = None,
           emb: np.ndarray | None = None, baseline: np.ndarray | None = None,
           offset: float = 0.0, max_windows: int = 12) -> dict:
    """Read the voice in a 16 kHz mono clip. YAMNet outputs may be passed in to avoid recomputing."""
    m = model()
    norms = m["neutral_norms"]
    if scores is None:
        times, scores, emb = yamnet.classify(y)
    names = yamnet.class_names()
    sp = speech_mask(scores)
    spans = _segments(times, sp)
    if not spans:
        return {"speech_found": False,
                "note": "No clear speech found, so there is no voice to read. (Singing, humming or "
                        "very short utterances may be missed.)",
                "max_speech_score": round(float(sp.max()), 2) if sp.size else 0.0}

    # vocal events heard anywhere in the clip
    events, seen = [], set()
    for j, label in ((names.index(c), lab) for c, lab in VOCAL_EVENTS.items()):
        hit = np.where(scores[:, j] >= (0.15 if names[j] in ILLNESS_SOUNDS else 0.25))[0]
        if hit.size and label not in seen:
            seen.add(label)
            events.append({"sound": label, "times_s": sorted({round(float(times[i]) + offset, 1) for i in hit})[:10],
                           "confidence": round(float(scores[hit, j].max()), 2)})
    event_labels = [e["sound"] for e in events]

    # whole-speech measurement (first to last speech)
    a, b = spans[0][0], spans[-1][1]
    seg = y[int(a * SR):int(b * SR)]
    pm = (times >= a - 0.01) & (times <= b)
    feats, probs = _measure(seg, emb[pm].mean(0) if pm.any() else emb.mean(0))

    base_feats, base_probs = None, None
    if baseline is not None:
        bt, bs, be = yamnet.classify(baseline)
        bsp = _segments(bt, speech_mask(bs))
        if bsp:
            ba, bb = bsp[0][0], bsp[-1][1]
            bm = (bt >= ba - 0.01) & (bt <= bb)
            base_feats, base_probs = _measure(baseline[int(ba * SR):int(bb * SR)], be[bm].mean(0))

    ranked = sorted(probs.items(), key=lambda kv: -kv[1])
    top, second = ranked[0], ranked[1]
    margin = top[1] - second[1]
    certainty = "fairly clear" if top[1] > 0.6 and margin > 0.3 else "leaning" if margin > 0.12 else "ambiguous"
    arousal, valence = _av(probs)
    result = {
        "speech_found": True,
        "speech_spans_s": [[round(s + offset, 2), round(e + offset, 2)] for s, e in spans][:20],
        "emotion": {
            "most_likely": top[0], "runner_up": second[0], "certainty": certainty,
            "probabilities": {k: round(v, 2) for k, v in ranked},
            "arousal_-1_1": round(arousal, 2), "valence_-1_1": round(valence, 2),
            "in_words": f"{_words_av(arousal, valence)}; sounds most like '{top[0]}'"
                        + (f" (or '{second[0]}')" if certainty != "fairly clear" else ""),
            "model_accuracy_note": (
                f"The emotion model picks the right one of 6 emotions about "
                f"{round(100 * m['speaker_independent_balanced_accuracy'])}% of the time on unseen "
                f"speakers (chance: {round(100 * m['chance_level'])}%). Acted English training data: "
                "treat as a hint and weigh it with the words, the situation and the vocal sounds."),
        },
        "prosody": _describe_prosody(feats, base_feats, norms),
        "voice_condition": _condition(feats, base_feats, norms, event_labels, snr=speech_snr_db(seg)),
        "recording_snr_db": round(speech_snr_db(seg), 1),
        "vocal_sounds": events,
        "measurements": {k: (round(v, 3) if isinstance(v, float) and np.isfinite(v) else None)
                         for k, v in feats.items()},
    }

    if base_feats is not None:
        deltas = {
            "pitch_semitones": feats["f0_mean_st"] - base_feats["f0_mean_st"],
            "pitch_variation_semitones": feats["f0_sd_st"] - base_feats["f0_sd_st"],
            "speaking_rate_pct": 100 * (feats["syllables_per_s"] / max(base_feats["syllables_per_s"], 1e-3) - 1),
            "pause_fraction": feats["pause_fraction"] - base_feats["pause_fraction"],
            "loudness_db": feats["loudness_mean_dbfs"] - base_feats["loudness_mean_dbfs"],
            "hnr_db": feats["hnr_db"] - base_feats["hnr_db"],
            "cpps_db": feats["cpps_db"] - base_feats["cpps_db"],
            "jitter_pct": feats["jitter_local_pct"] - base_feats["jitter_local_pct"],
            "shimmer_pct": feats["shimmer_local_pct"] - base_feats["shimmer_local_pct"],
        }
        notes = []
        if abs(deltas["pitch_semitones"]) >= 1.5:
            notes.append(f"pitch {abs(deltas['pitch_semitones']):.1f} semitones {'higher' if deltas['pitch_semitones'] > 0 else 'lower'} than usual")
        if abs(deltas["speaking_rate_pct"]) >= 15:
            notes.append(f"speaking {abs(deltas['speaking_rate_pct']):.0f}% {'faster' if deltas['speaking_rate_pct'] > 0 else 'slower'}")
        if deltas["pitch_variation_semitones"] <= -1.0:
            notes.append("flatter, less expressive melody")
        elif deltas["pitch_variation_semitones"] >= 1.0:
            notes.append("livelier, more varied melody")
        if deltas["hnr_db"] <= -3 or deltas["cpps_db"] <= -1.5:
            notes.append("rougher / noisier voice quality (hoarser)")
        if deltas["pause_fraction"] >= 0.1:
            notes.append("more pausing")
        result["compared_to_baseline"] = {
            "baseline_emotion": max(base_probs, key=base_probs.get) if base_probs else None,
            "changes": {k: round(v, 2) for k, v in deltas.items() if np.isfinite(v)},
            "in_words": notes or ["sounds much like their usual voice"],
            "note": "Loudness differences may come from microphone distance, not the voice.",
        }

    # emotion over time for longer speech
    timeline = []
    speech_total = sum(e - s for s, e in spans)
    win = max(4.0, speech_total / max_windows)
    for s, e in spans:
        t0 = s
        while e - t0 >= 2.0 and len(timeline) < max_windows:
            t1 = min(e, t0 + win) if e - (t0 + win) >= 2.0 else e
            w = y[int(t0 * SR):int(t1 * SR)]
            wm = (times >= t0 - 0.01) & (times <= t1)
            _, p = _measure(w, emb[wm].mean(0) if wm.any() else emb.mean(0), cpps_seconds=4.0)
            best = max(p, key=p.get)
            aa, vv = _av(p)
            timeline.append({"start_s": round(t0 + offset, 1), "end_s": round(t1 + offset, 1), "emotion": best,
                             "p": round(p[best], 2), "arousal": round(aa, 2), "valence": round(vv, 2)})
            t0 = t1
    if len(timeline) > 1:
        result["emotion_over_time"] = timeline
    return result
