"""What is making the sound? Sound-event recognition on top of YAMNet's 521 AudioSet classes.

Raw per-patch scores are turned into what a listener would report: a timeline of events,
grouped into everyday categories, with the sounds that grab attention (alarms, screams,
breaking glass, a baby crying, a knock at the door) flagged first, and with alternatives
when the sound is ambiguous (a creaking door can sound like a cry).
"""

from __future__ import annotations

import difflib

import numpy as np

from . import yamnet

# Everyday categories by AudioSet index range (the ontology is ordered by branch).
_CATEGORY_RANGES = [
    (0, 12, "speech"), (13, 23, "human vocal (non-speech)"), (24, 32, "singing"),
    (33, 45, "human vocal (non-speech)"), (46, 62, "human activity"), (63, 66, "crowd"),
    (67, 131, "animal"), (132, 276, "music"), (277, 293, "nature & weather"),
    (294, 347, "vehicle & engine"), (348, 381, "household & indoor"),
    (382, 397, "alarm & signal"), (398, 419, "machine & tool"),
    (420, 430, "explosion & gunfire"), (431, 493, "object & material"),
    (494, 494, "silence"), (495, 499, "synthetic tone"), (500, 506, "acoustic space"),
    (507, 517, "noise & artifact"), (518, 520, "media & recording"),
]

# Parent classes that fire together with their children ("Animal" with "Dog").
GENERIC = {
    "Animal", "Domestic animals, pets", "Livestock, farm animals, working animals",
    "Wild animals", "Vehicle", "Motor vehicle (road)", "Musical instrument", "Mechanisms",
    "Tools", "Liquid", "Wood", "Music", "Inside, small room", "Inside, large room or hall",
    "Inside, public space", "Outside, urban or manmade", "Outside, rural or natural",
    "Field recording", "Sound effect", "Environmental noise", "Noise", "Speech",
}
# Speech is "generic" only in the sense that specific speech kinds (conversation, child
# speech, narration) refine it; it is never dropped when it is the only speech label.

# Sounds a person would turn their head for, most urgent first.
URGENT = [
    "Screaming", "Smoke detector, smoke alarm", "Fire alarm", "Gunshot, gunfire", "Machine gun",
    "Explosion", "Shatter", "Smash, crash", "Breaking", "Glass", "Civil defense siren",
    "Police car (siren)", "Ambulance (siren)", "Fire engine, fire truck (siren)", "Siren",
    "Emergency vehicle", "Car alarm", "Alarm", "Tire squeal", "Skidding", "Baby cry, infant cry",
    "Crying, sobbing", "Wail, moan", "Yell", "Shout", "Growling", "Hiss", "Gasp", "Wheeze",
    "Fire", "Thunder", "Boom", "Bang", "Slam",
]
SOCIAL = [  # someone/something wants attention, not an emergency
    "Doorbell", "Ding-dong", "Knock", "Telephone bell ringing", "Ringtone", "Telephone",
    "Alarm clock", "Buzzer", "Beep, bleep", "Whistle", "Vehicle horn, car horn, honking",
    "Dog", "Bark", "Meow", "Baby laughter", "Children shouting",
]
# Body sounds that point to health or state of the speaker.
HEALTH = ["Cough", "Sneeze", "Sniff", "Throat clearing", "Wheeze", "Breathing", "Gasp",
          "Pant", "Snoring", "Sigh", "Groan", "Hiccup", "Burping, eructation", "Whimper",
          "Crying, sobbing", "Wail, moan", "Laughter", "Giggle", "Chuckle, chortle",
          "Belly laugh", "Snicker", "Stomach rumble", "Gargling"]

EVENT_THRESHOLD = 0.2   # per-patch score for an event to count
SPACE = {"Inside, small room": "indoors, small room", "Inside, large room or hall": "indoors, large room or hall",
         "Inside, public space": "indoors, public space", "Outside, urban or manmade": "outdoors, urban",
         "Outside, rural or natural": "outdoors, nature"}


def category(i: int) -> str:
    for lo, hi, name in _CATEGORY_RANGES:
        if lo <= i <= hi:
            return name
    return "other"


def _runs(mask: np.ndarray, max_gap: int = 1):
    """Contiguous True runs (allowing gaps of up to max_gap patches) -> [(start, end_incl)]."""
    runs, start, gap = [], None, 0
    for i, m in enumerate(mask):
        if m:
            if start is None:
                start = i
            last, gap = i, 0
        elif start is not None:
            gap += 1
            if gap > max_gap:
                runs.append((start, last))
                start, gap = None, 0
    if start is not None:
        runs.append((start, last))
    return runs


def _ambiguous_with(scores_row: np.ndarray, i: int, names: list[str]) -> list[str]:
    """Other specific classes scoring close to class i in the same patch."""
    top = scores_row[i]
    alt = [j for j in np.argsort(scores_row)[::-1][:6]
           if j != i and names[j] not in GENERIC and scores_row[j] >= 0.6 * top
           and category(j) != category(i) and names[j] != "Silence"]
    return [names[j] for j in alt[:2]]


def events(times: np.ndarray, scores: np.ndarray, offset: float = 0.0,
           threshold: float = EVENT_THRESHOLD, max_events: int = 60) -> list[dict]:
    """Timeline of sound events. Each patch covers 0.96 s and patches start every 0.48 s."""
    names = yamnet.class_names()
    n = len(times)
    if n == 0:
        return []
    # A class counts in a patch if it is above threshold and among that patch's top 5.
    top5 = np.argsort(scores, axis=1)[:, ::-1][:, :5]
    candidates = sorted({int(j) for row in top5 for j in row})
    out = []
    for j in candidates:
        if names[j] == "Silence":
            continue
        mask = (scores[:, j] >= threshold) & np.any(top5 == j, axis=1)
        for a, b in _runs(mask):
            k = a + int(np.argmax(scores[a:b + 1, j]))
            out.append({
                "sound": names[j], "category": category(j),
                "start_s": round(float(times[a]) + offset, 2),
                "end_s": round(float(times[b]) + yamnet.PATCH_S + offset, 2),
                "confidence": round(float(scores[a:b + 1, j].max()), 2),
                "_j": j, "_peak": k,
            })
    # Drop generic parents when a more specific sound of the same category overlaps them.
    specific = [e for e in out if e["sound"] not in GENERIC]
    kept = []
    for e in out:
        if e["sound"] in GENERIC and e["sound"] != "Speech":
            if any(s["category"] == e["category"] and s["start_s"] < e["end_s"] and e["start_s"] < s["end_s"]
                   and s["confidence"] >= 0.5 * e["confidence"] for s in specific):
                continue
        if e["sound"] == "Speech" and any(
                s["category"] == "speech" and s["sound"] != "Speech" and s["start_s"] <= e["start_s"]
                and s["end_s"] >= e["end_s"] for s in specific):
            continue
        kept.append(e)
    for e in kept:
        alts = _ambiguous_with(scores[e["_peak"]], e["_j"], names)
        if alts:
            e["or_maybe"] = alts
        if e["sound"] in URGENT:
            e["attention"] = "urgent"
        elif e["sound"] in SOCIAL:
            e["attention"] = "notable"
        del e["_j"], e["_peak"]
    kept.sort(key=lambda e: (e["start_s"], -e["confidence"]))
    if len(kept) > max_events:
        strongest = sorted(kept, key=lambda e: -e["confidence"])[:max_events]
        kept = sorted(strongest, key=lambda e: (e["start_s"], -e["confidence"]))
    return kept


def sources(timeline: list[dict], min_conf: float = 0.3) -> list[dict]:
    """Group a timeline the way a listener names things: overlapping detections of the same
    category are one sound source (named by its strongest specific label, other labels kept as
    'also heard as'), and repeats of the same source are counted."""
    # the timeline already dropped generic labels that overlap a specific one, so keep the rest
    # ("Vehicle" with nothing more specific is still a vehicle)
    evs = [e for e in timeline if e["category"] not in ("acoustic space", "silence")]
    evs.sort(key=lambda e: e["start_s"])
    clusters: list[dict] = []
    for e in evs:
        for c in clusters:
            if c["category"] == e["category"] and e["start_s"] < c["end_s"] and c["start_s"] < e["end_s"]:
                c["events"].append(e)
                c["end_s"] = max(c["end_s"], e["end_s"])
                break
        else:
            clusters.append({"category": e["category"], "start_s": e["start_s"], "end_s": e["end_s"], "events": [e]})
    by_label: dict[str, dict] = {}
    for c in clusters:
        specific = [e for e in c["events"] if e["sound"] not in GENERIC or e["sound"] == "Speech"]
        best = max(c["events"], key=lambda e: e["confidence"])
        head = max(specific, key=lambda e: e["confidence"]) if specific else best
        if head["confidence"] < 0.5 * best["confidence"]:
            head = best
        if best["confidence"] < min_conf:
            continue
        src = by_label.setdefault(head["sound"], {
            "sound": head["sound"], "category": c["category"], "occurrences": [], "also_heard_as": [],
            "confidence": 0.0})
        src["occurrences"].append([c["start_s"], c["end_s"]])
        src["confidence"] = max(src["confidence"], best["confidence"])
        for e in sorted(c["events"], key=lambda e: -e["confidence"]):
            if e["sound"] != head["sound"] and e["sound"] not in src["also_heard_as"]:
                src["also_heard_as"].append(e["sound"])
        if head.get("attention"):
            src["attention"] = head["attention"]
        if head.get("or_maybe"):
            src.setdefault("or_maybe", head["or_maybe"])
    out = sorted(by_label.values(), key=lambda s: s["occurrences"][0][0])
    for s in out:
        s["also_heard_as"] = s["also_heard_as"][:4]
        s["count"] = len(s["occurrences"])
        s["confidence"] = round(s["confidence"], 2)
    return out


def summarize(times: np.ndarray, scores: np.ndarray, offset: float = 0.0, top: int = 10) -> dict:
    """Overall picture: main sounds, category shares, acoustic space, attention list."""
    names = yamnet.class_names()
    if len(times) == 0:
        return {"main_sounds": [], "categories": {}, "timeline": []}
    peak = scores.max(0)
    mean = scores.mean(0)
    # rank by a blend of peak (brief sounds count) and mean (sustained sounds count)
    rank = 0.6 * peak + 0.4 * mean
    order = [int(j) for j in np.argsort(rank)[::-1]]
    main = []
    for j in order:
        if names[j] in ("Silence",) or (names[j] in SPACE):
            continue
        if peak[j] < 0.1:
            break
        main.append({"sound": names[j], "category": category(j), "peak": round(float(peak[j]), 2),
                     "present_pct": round(100 * float(np.mean(scores[:, j] >= EVENT_THRESHOLD)), 0)})
        if len(main) == top:
            break

    # category share of time: fraction of patches whose best non-generic class is in it
    cats: dict[str, int] = {}
    silent = 0
    for row in scores:
        order = np.argsort(row)[::-1]
        best = next((int(j) for j in order if names[j] not in GENERIC or names[j] == "Speech"), None)
        if best is None or row[best] < 0.1:
            # nothing specific is clear: a confident generic label ("Music", "Vehicle") still counts
            best = next((int(j) for j in order if names[j] in GENERIC and names[j] not in SPACE
                         and category(int(j)) != "noise & artifact"), None)
        if best is None or row[best] < 0.1 or names[best] == "Silence":
            silent += 1
            continue
        cats[category(best)] = cats.get(category(best), 0) + 1
    n = len(scores)
    categories = {k: round(100 * v / n, 0) for k, v in sorted(cats.items(), key=lambda kv: -kv[1])}
    if silent:
        categories["silence / nothing recognizable"] = round(100 * silent / n, 0)

    space = {SPACE[names[j]]: round(float(mean[j]), 2) for j in range(len(names))
             if names[j] in SPACE and mean[j] >= 0.05}
    timeline = events(times, scores, offset)
    return {
        "main_sounds": main,
        "categories_pct_of_time": categories,
        "acoustic_space_guess": dict(sorted(space.items(), key=lambda kv: -kv[1])) or None,
        "reverberant": bool(mean[names.index("Reverberation")] > 0.1 or mean[names.index("Echo")] > 0.1),
        "attention": [e for e in timeline if e.get("attention") == "urgent"]
        + [e for e in timeline if e.get("attention") == "notable"],
        "health_and_mood_sounds": [e for e in timeline if e["sound"] in HEALTH],
        "sources": sources(timeline),
        "timeline": timeline,
    }


# Everyday sounds that aren't AudioSet classes -> the classes they actually sound like.
RELATED = {
    "window": ["Sliding door", "Squeak", "Creak", "Power windows, electric windows", "Wind", "Door"],
    "washing machine": ["Mechanisms", "Whir", "Rumble", "Vibration", "Water", "Pump (liquid)"],
    "dishwasher": ["Water", "Mechanisms", "Dishes, pots, and pans", "Spray"],
    "fridge": ["Hum", "Mechanical fan", "Mains hum"], "refrigerator": ["Hum", "Mechanical fan", "Mains hum"],
    "kettle": ["Boiling", "Steam", "Whistle", "Steam whistle"],
    "notification": ["Ding", "Beep, bleep", "Chime", "Ringtone", "Ping"],
    "phone vibrat": ["Vibration", "Buzzer", "Buzz"],
    "paper": ["Crumpling, crinkling", "Tearing", "Rustle"],
    "bottle": ["Burst, pop", "Pour", "Chink, clink", "Glass"], "can open": ["Burst, pop", "Hiss", "Crack"],
    "baby": ["Baby cry, infant cry", "Baby laughter", "Babbling"],
    "yawn": ["Sigh", "Breathing", "Groan"], "scream": ["Screaming", "Yell", "Shout"],
    "argument": ["Shout", "Yell", "Conversation", "Speech"], "fight": ["Shout", "Yell", "Slap, smack", "Smash, crash"],
    "traffic": ["Traffic noise, roadway noise", "Car passing by", "Vehicle"],
    "storm": ["Thunderstorm", "Thunder", "Rain", "Wind"], "footstep": ["Walk, footsteps", "Run", "Shuffle"],
    "keyboard": ["Computer keyboard", "Typing"], "mouse click": ["Clicking"],
    "chair": ["Squeak", "Creak", "Scrape"], "bed": ["Creak", "Squeak", "Rustle"],
    "lock": ["Keys jangling", "Clicking", "Door"], "key": ["Keys jangling"],
    "plane": ["Fixed-wing aircraft, airplane", "Aircraft", "Jet engine"],
    "bike": ["Bicycle", "Motorcycle", "Bicycle bell"], "scooter": ["Motorcycle", "Light engine (high frequency)"],
}


def resolve_query(query: str) -> tuple[list[int], list[str]]:
    """Match a free-text sound name to YAMNet classes by whole words (plurals allowed), exact
    names first: "door" -> Door, Sliding door; "dogs" -> Dog, Canidae..., Whimper (dog).
    Returns (indices, suggestions when nothing matched)."""
    import re

    names = yamnet.class_names()
    q = query.strip().lower()
    forms = {q} | ({q[:-1]} if q.endswith("s") and len(q) > 3 else set())
    pats = [re.compile(r"\b" + re.escape(f) + r"(e?s)?\b") for f in forms]
    exact = [i for i, n in enumerate(names) if n.lower() in forms]
    words = [i for i, n in enumerate(names) if i not in exact and any(p.search(n.lower()) for p in pats)]
    hits = exact + words
    sugg: list[str] = []
    if not hits:
        for k, rel in RELATED.items():
            if k in q:
                sugg += [r for r in rel if r not in sugg]
        parts = [w for w in re.split(r"[\s,]+", q) if len(w) > 2]
        sugg += [n for n in names if any(re.search(r"\b" + re.escape(w), n.lower()) for w in parts)
                 and n not in sugg][:6]
        sugg += [n for n in difflib.get_close_matches(query, names, n=4, cutoff=0.6) if n not in sugg]
    return hits, sugg[:10]


def find(times: np.ndarray, scores: np.ndarray, queries: list[str], offset: float = 0.0,
         threshold: float = 0.1) -> dict:
    """When does each queried sound occur? Returns per-query occurrences and a score curve."""
    names = yamnet.class_names()
    result = {}
    for q in queries:
        idx, sugg = resolve_query(q)
        if not idx:
            result[q] = {"matched_classes": [], "found": False,
                         "note": "Not one of the 521 known sound classes.",
                         "try_instead": sugg[:8]}
            continue
        s = scores[:, idx].max(axis=1)
        occ = []
        for a, b in _runs(s >= threshold):
            k = a + int(np.argmax(s[a:b + 1]))
            occ.append({"start_s": round(float(times[a]) + offset, 2),
                        "end_s": round(float(times[b]) + yamnet.PATCH_S + offset, 2),
                        "confidence": round(float(s[k]), 2),
                        "best_match": names[idx[int(np.argmax(scores[k, idx]))]]})
        step = max(1, len(s) // 40)
        result[q] = {
            "matched_classes": [names[i] for i in idx][:12],
            "found": bool(occ),
            "max_confidence": round(float(s.max()), 2) if s.size else 0.0,
            "occurrences": occ[:50],
            "score_over_time": [[round(float(times[i]) + offset, 2), round(float(s[i:i + step].max()), 2)]
                                for i in range(0, len(s), step)],
        }
    return result
