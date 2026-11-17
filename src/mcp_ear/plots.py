"""Draw sound as a picture, so a vision-capable model can 'see' what it sounds like."""

from __future__ import annotations

import io

import numpy as np


def spectrogram_png(y: np.ndarray, sr: int, title: str = "", offset: float = 0.0,
                    with_pitch: bool = True) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import librosa
    import librosa.display
    import matplotlib.pyplot as plt

    fig, (ax_w, ax_s) = plt.subplots(
        2, 1, figsize=(12, 7), dpi=100, sharex=True,
        gridspec_kw={"height_ratios": [1, 3]},
    )
    t = np.arange(len(y)) / sr + offset

    # waveform (downsample for drawing speed)
    step = max(1, len(y) // 20000)
    ax_w.plot(t[::step], y[::step], linewidth=0.6, color="#3a6ea5")
    ax_w.set_ylim(-1.05, 1.05)
    ax_w.set_ylabel("amplitude")
    ax_w.set_title(title or "waveform + mel spectrogram", fontsize=11)
    ax_w.grid(alpha=0.3)

    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=512, n_mels=128,
                                       fmax=min(sr / 2, 11025))
    S_db = librosa.power_to_db(S, ref=np.max)
    x_coords = librosa.times_like(S_db, sr=sr, hop_length=512) + offset
    img = librosa.display.specshow(S_db, sr=sr, hop_length=512, x_coords=x_coords,
                                   x_axis="time", y_axis="mel",
                                   fmax=min(sr / 2, 11025), ax=ax_s, cmap="magma")
    fig.colorbar(img, ax=[ax_w, ax_s], format="%+2.0f dB", pad=0.01)

    if with_pitch and len(y) / sr <= 120:
        from .analysis import pitch_track

        times, f0, voiced = pitch_track(y, sr)
        f0 = np.where(voiced, f0, np.nan)
        if np.any(~np.isnan(f0)):
            ax_s.plot(times + offset, f0, color="cyan", linewidth=1.5, label="pitch (f0)")
            ax_s.legend(loc="upper right", fontsize=8)
    ax_s.set_xlim(offset, offset + len(y) / sr)

    ax_s.set_xlabel("time (s)")
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()
