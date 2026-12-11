"""Listening the way a person does, and saying what was heard in that order.

A human listener doesn't report a spectrum. In the first moment they get the gist (where am
I, what's going on), anything alarming jumps out first, then they follow the foreground
sources (a voice above all: who, how they feel, what they say), notice the background
only as context, and have a sense of how the sound feels (loud, harsh, pleasant) and where
it is (left, right, near, far, coming closer). `perceive` follows that order.
"""

from __future__ import annotations

import numpy as np

from . import audio, perception, sounds, yamnet

PERCEPTION_SR = 22050
MUSIC_MOODS = ["Happy music", "Sad music", "Tender music", "Exciting music", "Angry music", "Scary music"]


def _fmt_t(t: float) -> str:
    return f"{t:.1f}s"


def _join(items: list[str]) -> str:
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _sound_phrase(e: dict) -> str:
    s = e["sound"].split(",")[0].lower()
    alt = f" (or {e['or_maybe'][0].split(',')[0].lower()})" if e.get("or_maybe") else ""
    return f"{s}{alt}"


def _music(y22: np.ndarray, scores: np.ndarray) -> dict:
    from . import analysis

    names = yamnet.class_names()
    mood = {m.replace(" music", "").lower(): round(float(scores[:, names.index(m)].mean()), 2) for m in MUSIC_MOODS}
    genres = [(names[j], float(scores[:, j].mean())) for j in range(211, 271)
              if names[j] not in MUSIC_MOODS and names[j] not in ("Song", "Background music", "Theme music",
                                                                  "Soundtrack music", "Jingle (music)")]
    genres = [g for g in sorted(genres, key=lambda g: -g[1]) if g[1] > 0.05][:3]
    instruments = [(names[j], float(scores[:, j].max())) for j in range(133, 211)]
    instruments = [i for i in sorted(instruments, key=lambda i: -i[1]) if i[1] > 0.2][:5]
    seg = y22[: PERCEPTION_SR * 60]
    rh = analysis.rhythm(seg, PERCEPTION_SR)
    key = analysis.key_estimate(seg, PERCEPTION_SR)
    top_mood = max(mood, key=mood.get)
    return {
        "mood_scores": mood,
        "mood_guess": top_mood if mood[top_mood] > 0.05 else "unclear",
        "genre_guess": [g for g, _ in genres],
        "instruments_heard": [i for i, _ in instruments],
        "tempo_bpm": rh["tempo_bpm"], "beat_steadiness_0_1": rh["beat_steadiness_0_1"],
        "key": key.get("key"), "key_confidence": key.get("confidence_0_1"),
    }


def perceive(path: str, start: float = 0.0, duration: float | None = 60.0, words: bool = True,
             baseline_path: str | None = None, whisper_model: str | None = None) -> dict:
    duration = None if duration is None else min(float(duration), 600.0)
    y16, _ = audio.load(path, sr=16000, mono=True, offset=start, duration=duration)
    try:
        ys, _ = audio.load(path, sr=PERCEPTION_SR, mono=False, offset=start, duration=duration)
        if ys.ndim == 2 and ys.shape[0] > 2:
            ys = ys[:2]
    except Exception:
        ys = None
    y22 = ys.mean(axis=0) if ys is not None and ys.ndim == 2 else (
        ys if ys is not None else audio.load(path, sr=PERCEPTION_SR, offset=start, duration=duration)[0])
    dur = len(y16) / 16000

    times, scores, emb = yamnet.classify(y16)
    scene = sounds.summarize(times, scores, offset=start)
    feel = perception.psychoacoustics(y22, PERCEPTION_SR)
    raw = ys if ys is not None else y22
    feel["clipped_pct"] = round(100 * float(np.mean(np.abs(raw) >= 0.999)), 3)
    feel["peak_over_full_scale"] = bool(np.abs(raw).max() > 1.0)  # decoded overs: hard-limited/clipped master
    loud = perception.lufs(ys if ys is not None and ys.ndim == 2 else y22, PERCEPTION_SR)
    bg = perception.background_foreground(y22, PERCEPTION_SR)
    jumps = perception.startles(y22, PERCEPTION_SR)
    for j in jumps:
        j["time_s"] = round(j["time_s"] + start, 2)
    room = perception.reverberation(y22, PERCEPTION_SR)
    space = perception.spatial(ys if ys is not None else y22, PERCEPTION_SR)
    move = perception.motion(y22, PERCEPTION_SR)

    report: dict = {
        "file": audio.info(path).as_dict(),
        "window": {"start_s": start, "duration_s": round(dur, 2)},
        "scene": scene,
        "feel": {**feel, "broadcast_loudness": loud},
        "background": bg,
        "startling_moments": jumps,
        "space": {"room": room, "direction": space, "motion": move},
    }

    # each source gets its own direction and motion, like turning toward it
    for src in scene.get("sources", []):
        if ys is not None and ys.ndim == 2:
            d = perception.source_direction(ys, PERCEPTION_SR, [[a - start, b - start] for a, b in src["occurrences"]])
            if d:
                src["direction"] = d
        longest = max(src["occurrences"], key=lambda o: o[1] - o[0])
        if longest[1] - longest[0] >= 3.0 and src["category"] not in ("speech", "music", "singing"):
            seg = y22[int((longest[0] - start) * PERCEPTION_SR):int((longest[1] - start) * PERCEPTION_SR)]
            mv = perception.motion(seg, PERCEPTION_SR)
            if mv.get("motion") not in (None, "no clear approach or retreat", "too short to judge"):
                src["motion"] = mv["motion"]

    cats = scene["categories_pct_of_time"]
    speech_share = cats.get("speech", 0) + cats.get("crowd", 0)
    voice_res = None
    if speech_share >= 10 or any(e["category"] == "speech" for e in scene["timeline"]):
        from . import voice

        base = None
        if baseline_path:
            base, _ = audio.load(baseline_path, sr=16000, mono=True, duration=120)
        voice_res = voice.assess(y16, times, scores, emb, baseline=base, offset=start)
        report["voice"] = voice_res
        if words and voice_res.get("speech_found"):
            try:
                from .transcribe import transcribe

                tr = transcribe(path, model=whisper_model, start=start, duration=duration, mode="speech")
                report["words"] = {"text": tr["text"], "language": tr["language"],
                                   "segments": tr["segments"][:40]}
            except Exception as e:  # missing model download, etc.: perception still stands
                report["words"] = {"error": f"transcription skipped: {e}"}
    if cats.get("music", 0) >= 25 or cats.get("singing", 0) >= 25:
        report["music"] = _music(y22, scores)

    report["narrative"] = _narrative(report, dur)
    report["how_to_use"] = (
        "The narrative is ordered the way a listener's attention works: gist, alarms, "
        "foreground, voice, music, background, feel, space. Labels come from models and "
        "heuristics; where 'or_maybe' alternatives exist the sound was ambiguous. Relay "
        "uncertain readings as impressions, not facts.")
    return report


def _narrative(r: dict, dur: float) -> list[str]:
    out = []
    scene, bg, feel = r["scene"], r["background"], r["feel"]
    cats = scene["categories_pct_of_time"]

    # 1. gist
    where = ""
    if scene.get("acoustic_space_guess"):
        where = next(iter(scene["acoustic_space_guess"])) + "; "
    main_cats = [f"{k} ({int(v)}%)" for k, v in cats.items() if v >= 8 and not k.startswith("silence")]
    gist = (f"Gist: {where}{dur:.1f} s of " if dur < 10 else f"Gist: {where}{dur:.0f} s of ") + (_join(main_cats) if main_cats else "mostly quiet / unclear sound")
    if cats.get("silence / nothing recognizable", 0) >= 30:
        gist += f", with silence or unrecognizable sound {int(cats['silence / nothing recognizable'])}% of the time"
    out.append(gist + ".")

    # 2. what grabs attention
    urgent = [e for e in scene["attention"] if e.get("attention") == "urgent"]
    if urgent:
        out.append("Attention: " + _join([f"{_sound_phrase(e)} at {_fmt_t(e['start_s'])} "
                                          f"(confidence {e['confidence']})" for e in urgent[:4]]) + ".")
    for j in r["startling_moments"][:3]:
        near = [e for e in scene["timeline"] if e["start_s"] - 0.5 <= j["time_s"] <= e["end_s"] + 0.2
                and e["sound"] not in sounds.GENERIC]
        what = _sound_phrase(max(near, key=lambda e: e["confidence"])) if near else "an abrupt sound"
        out.append(f"Startle: sudden jump of {j['jump_db']:.0f} dB at {_fmt_t(j['time_s'])}: {what}.")

    # 3. foreground sources, in order of appearance
    items = []
    for src in scene.get("sources", [])[:10]:
        name = src["sound"].split(",")[0].lower()
        also = [a.split(",")[0].lower() for a in src["also_heard_as"][:2]
                if a.split(",")[0].lower() not in name]
        label = name + (f" ({', '.join(also)})" if also else "")
        if src.get("or_maybe"):
            label += f", or maybe {src['or_maybe'][0].split(',')[0].lower()}"
        occ = src["occurrences"]
        when = (f"at {_fmt_t(occ[0][0])}" if len(occ) == 1 and occ[0][1] - occ[0][0] < 3
                else f"{_fmt_t(occ[0][0])}-{_fmt_t(occ[0][1])}" if len(occ) == 1
                else f"{len(occ)} times ({', '.join(_fmt_t(o[0]) for o in occ[:4])}{'...' if len(occ) > 4 else ''})")
        where = []
        if src.get("direction"):
            where.append(src["direction"].get("movement") or src["direction"]["direction"])
        if src.get("motion"):
            where.append(src["motion"])
        items.append(f"{label} {when}" + (f" [{'; '.join(where)}]" if where else "")
                     + (" (weak)" if src["confidence"] < 0.4 else ""))
    if items:
        out.append("Heard: " + "; ".join(items) + ".")

    # 4. the voice
    v = r.get("voice")
    if v and v.get("speech_found"):
        em, pr, cond = v["emotion"], v["prosody"], v["voice_condition"]
        bits = [f"{pr['voice_register']}-pitched voice (~{pr['pitch_hz']:.0f} Hz)" if pr.get("pitch_hz") else "a voice",
                f"{pr['speaking_rate']} pace", f"{pr['pitch_variation']} intonation", f"{pr['vocal_effort']} effort"]
        out.append("Voice: " + ", ".join(bits) + f". Emotion: {em['in_words']} ({em['certainty']}).")
        flags = [f"{k.replace('_', ' ')}: {c['level']}" + (f" ({'; '.join(c['evidence'][:2])})" if c.get("evidence") else "")
                 for k, c in cond.items() if c.get("level") in ("possible", "likely")]
        if flags:
            out.append("Voice condition: " + "; ".join(flags) + ".")
        if v.get("vocal_sounds"):
            out.append("Vocal sounds: " + _join([f"{s['sound']} ({', '.join(_fmt_t(t) for t in s['times_s'][:3])})"
                                                 for s in v["vocal_sounds"][:5]]) + ".")
        if v.get("compared_to_baseline"):
            out.append("Compared with their usual voice: " + "; ".join(v["compared_to_baseline"]["in_words"]) + ".")
    w = r.get("words")
    if w and w.get("text"):
        txt = w["text"]
        out.append(f"Words ({w['language']}): \"{txt[:300]}{'...' if len(txt) > 300 else ''}\"")

    # 5. music
    m = r.get("music")
    if m:
        desc = [f"mood: {m['mood_guess']}"]
        if m["genre_guess"]:
            desc.append("style: " + "/".join(g.lower() for g in m["genre_guess"]))
        if m["instruments_heard"]:
            desc.append("instruments: " + ", ".join(i.lower() for i in m["instruments_heard"][:4]))
        desc.append(f"~{m['tempo_bpm']:.0f} BPM" + (f", {m['key']}" if m.get("key") else ""))
        out.append("Music: " + "; ".join(desc) + ".")

    # 6. background
    music_share = cats.get("music", 0) + cats.get("singing", 0)
    if music_share >= 70:
        out.append("Background: the music fills the whole clip, so there is no separate background "
                   "to hear (any other sound would be masked by it).")
    else:
        out.append(f"Background: {bg['background_character']}; {bg['clarity']}.")

    # 7. feel
    iw = feel["in_words"]
    out.append(f"Feel: {iw['loudness']} (at a typical listening volume), {iw['sharpness']}, {iw['roughness']}, "
               f"{iw['fluctuation']}, {iw['tonality']}; overall {iw['pleasantness']}"
               + ("; audibly clipped / distorted in places" if feel.get("clipped_pct", 0) > 0.1 else
                  "; peaks go over full scale (a hard-limited or clipped master: may sound squashed or crunchy)"
                  if feel.get("peak_over_full_scale") else "") + ".")

    # 8. space and motion
    sp = r["space"]
    bits = []
    if sp["room"].get("rt60_s"):
        bits.append(f"{sp['room']['space']} (reverb ~{sp['room']['rt60_s']} s)")
    d = sp["direction"]
    if d.get("stereo"):
        bits.append(f"sound sits {d['overall_direction']}, {d['width']}" + (f", {d['movement']}" if d.get("movement") else ""))
    if sp["motion"].get("motion") not in (None, "no clear approach or retreat", "too short to judge"):
        bits.append(sp["motion"]["motion"])
    if bits:
        out.append("Space: " + "; ".join(bits) + ".")
    return out
