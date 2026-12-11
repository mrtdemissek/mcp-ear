"""Train the voice-emotion model shipped in src/mcp_ear/data/emotion_model.json.

Data: CREMA-D (Cao et al. 2014; 7,442 clips, 91 actors, 6 emotions; Open Database License).
Get the WAVs from https://github.com/CheyneyComputerScience/CREMA-D (AudioWAV/, git-lfs).

    pip install -e . scikit-learn
    python training/train_emotion.py extract  /path/to/AudioWAV  features.npz
    python training/train_emotion.py train    features.npz

Evaluation is speaker-independent (grouped by actor), so the numbers reflect voices the model
has never heard. The exported model is plain numbers (standardizer + logistic regression):
inference needs numpy only.
"""

from __future__ import annotations

import json
import os
import sys

# One BLAS thread per worker: several processes each spawning a thread per core slows
# extraction down many times over.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

EMOTIONS = {"ANG": "angry", "DIS": "disgusted", "FEA": "fearful", "HAP": "happy",
            "NEU": "neutral", "SAD": "sad"}


def _one(path: str):
    from mcp_ear import audio, voicefeat, yamnet

    y, _ = audio.load(path, sr=16000)
    feats = voicefeat.measure(y)
    _, scores, emb = yamnet.classify(y)
    mf = voicefeat.mfcc_stats(y)
    vec = voicefeat.model_vector(feats, mf, emb.mean(0))
    return vec, feats


def extract(wav_dir: str, out: str) -> None:
    files = sorted(Path(wav_dir).glob("*.wav"))
    X, meta, raw = [], [], []
    with ProcessPoolExecutor() as ex:
        for f, (vec, feats) in zip(files, ex.map(_one, map(str, files), chunksize=16)):
            actor, sent, emo, level = f.stem.split("_")
            X.append(vec)
            meta.append((int(actor), EMOTIONS[emo], level, sent))
            raw.append([feats.get(k, np.nan) for k in RAW_KEYS])
            if len(X) % 500 == 0:
                print(len(X), "/", len(files), flush=True)
    np.savez(out, X=np.array(X), actor=np.array([m[0] for m in meta]),
             emo=np.array([m[1] for m in meta]), level=np.array([m[2] for m in meta]),
             raw=np.array(raw), raw_keys=np.array(RAW_KEYS))


RAW_KEYS = ["f0_median_hz", "f0_sd_st", "f0_range_st", "loudness_mean_dbfs", "loudness_sd_db",
            "syllables_per_s", "articulation_rate", "pause_fraction", "jitter_local_pct",
            "shimmer_local_pct", "hnr_db", "cpps_db", "alpha_ratio_db", "hammarberg_db",
            "high_freq_ratio_db", "formant_dispersion_hz", "voiced_fraction"]


def _prep(X, mean=None, sd=None, fill=None):
    X = X.copy()
    if fill is None:
        fill = np.nanmedian(X, axis=0)
    bad = np.isnan(X) | np.isinf(X)
    X[bad] = np.take(fill, np.where(bad)[1])
    if mean is None:
        mean, sd = X.mean(0), X.std(0) + 1e-8
    return (X - mean) / sd, mean, sd, fill


def train(npz: str, out: str = "src/mcp_ear/data/emotion_model.json") -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    from sklearn.model_selection import GroupKFold

    d = np.load(npz, allow_pickle=True)
    X, y, groups = d["X"], d["emo"], d["actor"]
    classes = sorted(set(y))
    n_hand = 25 + 80  # handcrafted + MFCC stats; the rest is the YAMNet embedding

    grid = [] if os.environ.get("SKIP_GRID") else [("prosody+quality+mfcc", slice(0, n_hand)), ("yamnet embedding", slice(n_hand, None)),
                       ("all", slice(None))]
    for name, cols in grid:
        for C in (0.01, 0.05, 0.2):
            preds = np.empty_like(y)
            for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
                Xtr, m, s, fill = _prep(X[tr][:, cols])
                Xte, *_ = _prep(X[te][:, cols], m, s, fill)
                clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
                clf.fit(Xtr, y[tr])
                preds[te] = clf.predict(Xte)
            print(f"{name:24s} C={C:<5} speaker-independent balanced accuracy "
                  f"{balanced_accuracy_score(y, preds):.3f}", flush=True)

    C = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
    preds = np.empty_like(y)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        Xtr, m, s, fill = _prep(X[tr])
        Xte, *_ = _prep(X[te], m, s, fill)
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xtr, y[tr])
        preds[te] = clf.predict(Xte)
    bacc = balanced_accuracy_score(y, preds)
    cm = confusion_matrix(y, preds, labels=classes, normalize="true")
    print("final (all features) C =", C, "balanced accuracy", round(bacc, 3))
    print("confusion (rows=true):", classes)
    for c, row in zip(classes, cm):
        print(f"  {c:10s}", " ".join(f"{v:.2f}" for v in row))

    Xall, m, s, fill = _prep(X)
    clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(Xall, y)

    # Norms of a healthy voice, from the neutral clips: what "typical" looks like.
    from mcp_ear.voicefeat import FEATURE_KEYS

    hand = X[:, :len(FEATURE_KEYS)]
    extra = [i for i, k in enumerate(d["raw_keys"]) if k not in FEATURE_KEYS]
    raw = np.concatenate([hand, d["raw"][:, extra]], axis=1)
    keys = list(FEATURE_KEYS) + [str(d["raw_keys"][i]) for i in extra]
    neu = raw[y == "neutral"]
    norms = {k: {p: round(float(np.nanpercentile(neu[:, i], p)), 3) for p in (5, 25, 50, 75, 95)}
             for i, k in enumerate(keys)}
    # Per-emotion medians of a few raw cues, to explain predictions in words.
    profiles = {e: {k: round(float(np.nanmedian(raw[y == e][:, i])), 3) for i, k in enumerate(keys)}
                for e in classes}

    model = {
        "about": "Logistic regression over prosody, voice quality, MFCC statistics and the mean "
                 "YAMNet embedding. Trained on CREMA-D (acted English, 91 adult actors, ODbL).",
        "speaker_independent_balanced_accuracy": round(float(bacc), 3),
        "chance_level": round(1 / len(classes), 3),
        "classes": list(clf.classes_),
        "fill": np.round(fill, 6).tolist(),
        "mean": np.round(m, 6).tolist(),
        "scale": np.round(np.maximum(s, 1e-6), 6).tolist(),
        "coef": np.round(clf.coef_, 6).tolist(),
        "intercept": np.round(clf.intercept_, 6).tolist(),
        "neutral_norms": norms,
        "emotion_profiles": profiles,
        "confusion": {c: dict(zip(classes, np.round(row, 2).tolist())) for c, row in zip(classes, cm)},
    }
    Path(out).write_text(json.dumps(model, separators=(",", ":")))
    print("wrote", out, Path(out).stat().st_size // 1024, "KB")


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract(sys.argv[2], sys.argv[3])
    else:
        train(sys.argv[2])
