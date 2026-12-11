"""YAMNet sound-event classifier, re-implemented in plain numpy.

YAMNet (Google Research, Apache-2.0) is a MobileNet-v1 network trained on AudioSet: it hears
0.96 s patches of sound and scores 521 everyday sound classes (speech, laughter, dog bark,
car engine, wind, glass breaking, door, music genres...). The original runs on TensorFlow;
this port runs the same weights with numpy only, so it works anywhere Python does.

Front end and network follow tensorflow/models research/audioset/yamnet (features.py,
yamnet.py, params.py) exactly: 16 kHz mono, 25 ms Hann STFT with 10 ms hop, 64 HTK-mel bands
125-7500 Hz, log(mel + 0.001), 96-frame patches every 48 frames (0.48 s).
"""

from __future__ import annotations

import csv
import threading
from importlib import resources

import numpy as np

SR = 16000
WIN = 400          # 25 ms
HOP = 160          # 10 ms
NFFT = 512
MEL_BANDS = 64
MEL_MIN, MEL_MAX = 125.0, 7500.0
LOG_OFFSET = 0.001
PATCH_FRAMES = 96  # 0.96 s
PATCH_HOP = 48     # 0.48 s
PATCH_HOP_S = PATCH_HOP * HOP / SR
PATCH_S = PATCH_FRAMES * HOP / SR
BN_EPS = 1e-4

# (kind, stride, filters) for layers 1..14
_LAYERS = [("conv", 2, 32)] + [("sep", s, f) for s, f in [
    (1, 64), (2, 128), (1, 128), (2, 256), (1, 256), (2, 512),
    (1, 512), (1, 512), (1, 512), (1, 512), (1, 512), (2, 1024), (1, 1024)]]

_lock = threading.Lock()
_net: "YamNet | None" = None
_classes: list[str] | None = None


def class_names() -> list[str]:
    global _classes
    if _classes is None:
        with resources.files("mcp_ear.data").joinpath("yamnet_class_map.csv").open(encoding="utf-8") as f:
            _classes = [row["display_name"] for row in csv.DictReader(f)]
    return _classes


# ---------------------------------------------------------------- front end

def _hz_to_mel(f):
    return 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def _mel_matrix() -> np.ndarray:
    """tf.signal.linear_to_mel_weight_matrix(64, 257, 16000, 125, 7500)."""
    bins = NFFT // 2 + 1
    lin = np.linspace(0.0, SR / 2, bins)[1:]
    spec_mel = _hz_to_mel(lin)[:, None]
    edges = np.linspace(_hz_to_mel(MEL_MIN), _hz_to_mel(MEL_MAX), MEL_BANDS + 2)
    lo, ce, hi = edges[:-2], edges[1:-1], edges[2:]
    lower = (spec_mel - lo) / (ce - lo)
    upper = (hi - spec_mel) / (hi - ce)
    w = np.maximum(0.0, np.minimum(lower, upper))
    return np.vstack([np.zeros((1, MEL_BANDS)), w]).astype(np.float32)


_MEL = None
_WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / WIN)).astype(np.float32)  # periodic Hann


def pad_waveform(y: np.ndarray) -> np.ndarray:
    """Pad so every sample lands in a whole patch (same rule as yamnet.pad_waveform)."""
    min_n = int((PATCH_S + WIN / SR - HOP / SR) * SR)  # 15600
    n = len(y)
    pad = max(0, min_n - n)
    n = max(n, min_n)
    after_first = n - min_n
    hop = int(PATCH_HOP_S * SR)
    hops = int(np.ceil(after_first / hop))
    pad += hop * hops - after_first
    return np.pad(y.astype(np.float32), (0, pad))


def log_mel(y: np.ndarray) -> np.ndarray:
    """(frames, 64) log-mel spectrogram, 100 frames per second."""
    global _MEL
    if _MEL is None:
        _MEL = _mel_matrix()
    if len(y) < WIN:
        y = np.pad(y, (0, WIN - len(y)))
    n_frames = 1 + (len(y) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = y[idx] * _WINDOW
    mag = np.abs(np.fft.rfft(frames, n=NFFT, axis=1)).astype(np.float32)
    return np.log(mag @ _MEL + LOG_OFFSET)


def patches(y: np.ndarray) -> np.ndarray:
    """(n_patches, 96, 64) from a 16 kHz waveform."""
    lm = log_mel(pad_waveform(y))
    n = 1 + (len(lm) - PATCH_FRAMES) // PATCH_HOP
    idx = np.arange(PATCH_FRAMES)[None, :] + PATCH_HOP * np.arange(n)[:, None]
    return lm[idx]


# ---------------------------------------------------------------- network

def _pad_same(x: np.ndarray, stride: int, k: int = 3) -> np.ndarray:
    """TensorFlow 'same' padding on (N, H, W, C)."""
    pads = []
    for size in x.shape[1:3]:
        out = -(-size // stride)
        total = max((out - 1) * stride + k - size, 0)
        pads.append((total // 2, total - total // 2))
    return np.pad(x, ((0, 0), pads[0], pads[1], (0, 0)))


def _taps(x: np.ndarray, stride: int):
    """Yield (i, j, shifted view) for a 3x3 window with 'same' padding."""
    h, w = x.shape[1], x.shape[2]
    ho, wo = -(-h // stride), -(-w // stride)
    xp = _pad_same(x, stride)
    for i in range(3):
        for j in range(3):
            yield i, j, xp[:, i:i + stride * (ho - 1) + 1:stride, j:j + stride * (wo - 1) + 1:stride, :]


class YamNet:
    def __init__(self, weights_path):
        import h5py

        self.layers = []
        with h5py.File(weights_path, "r") as f:
            def g(name):
                return np.asarray(f[name][()], dtype=np.float32)

            def bn(prefix):
                p = f"{prefix}/bn/{prefix}/bn/"
                mean, var, beta = g(p + "moving_mean:0"), g(p + "moving_variance:0"), g(p + "beta:0")
                scale = 1.0 / np.sqrt(var + BN_EPS)
                return scale, beta - mean * scale  # y = x*scale + shift

            for n, (kind, stride, _) in enumerate(_LAYERS, start=1):
                if kind == "conv":
                    p = f"layer{n}/conv"
                    k = g(f"{p}/{p}/kernel:0")  # (3,3,1,32)
                    s, b = bn(p)
                    self.layers.append(("conv", stride, k[:, :, 0, :] * s, b))
                else:
                    d = f"layer{n}/depthwise_conv"
                    pw = f"layer{n}/pointwise_conv"
                    dk = g(f"{d}/{d}/depthwise_kernel:0")[:, :, :, 0]  # (3,3,C)
                    ds, db = bn(d)
                    pk = g(f"{pw}/{pw}/kernel:0")[0, 0]  # (Cin, Cout)
                    ps, pb = bn(pw)
                    self.layers.append(("sep", stride, dk * ds, db, pk * ps, pb))
            self.logits_w = g("logits/logits/kernel:0")
            self.logits_b = g("logits/logits/bias:0")

    def _forward(self, x: np.ndarray) -> np.ndarray:
        """(N, 96, 64) log-mel patches -> (N, 1024) embeddings."""
        x = x[..., None].astype(np.float32)
        for layer in self.layers:
            if layer[0] == "conv":
                _, stride, k, b = layer
                acc = None
                for i, j, v in _taps(x, stride):
                    t = v * k[i, j]  # (N,Ho,Wo,1) * (32,)
                    acc = t if acc is None else acc + t
                x = np.maximum(acc + b, 0.0)
            else:
                _, stride, dk, db, pk, pb = layer
                acc = None
                for i, j, v in _taps(x, stride):
                    t = v * dk[i, j]
                    acc = t if acc is None else acc + t
                x = np.maximum(acc + db, 0.0)
                x = np.maximum(x @ pk + pb, 0.0)
        return x.mean(axis=(1, 2))

    def run(self, patches: np.ndarray, batch: int = 64) -> tuple[np.ndarray, np.ndarray]:
        """Return (scores (N, 521) in 0..1, embeddings (N, 1024))."""
        embs = [self._forward(patches[i:i + batch]) for i in range(0, len(patches), batch)]
        emb = np.concatenate(embs) if embs else np.zeros((0, 1024), np.float32)
        logits = emb @ self.logits_w + self.logits_b
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -60, 60))), emb


def get() -> YamNet:
    global _net
    with _lock:
        if _net is None:
            from .models import yamnet_weights_path

            _net = YamNet(yamnet_weights_path())
        return _net


def classify(y16k: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score a 16 kHz mono waveform.

    Returns (patch_start_times_s, scores (N, 521), embeddings (N, 1024)).
    """
    p = patches(np.asarray(y16k, dtype=np.float32))
    scores, emb = get().run(p)
    times = np.arange(len(p)) * PATCH_HOP_S
    return times, scores, emb
