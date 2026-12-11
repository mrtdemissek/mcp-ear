"""Downloading and caching model weights (once; offline afterwards)."""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

# YAMNet (Google, Apache-2.0): MobileNet-v1 trained on AudioSet, 521 sound classes.
YAMNET_URL = "https://storage.googleapis.com/audioset/yamnet.h5"
YAMNET_SHA256 = "13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744"


def _log(msg: str) -> None:
    print(f"[mcp-ear] {msg}", file=sys.stderr, flush=True)


def cache_dir() -> Path:
    """Where downloaded weights live. Override with MCP_EAR_CACHE."""
    if os.environ.get("MCP_EAR_CACHE"):
        d = Path(os.environ["MCP_EAR_CACHE"]).expanduser()
    elif os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        d = Path(os.environ["LOCALAPPDATA"]) / "mcp-ear"
    else:
        base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
        d = Path(base) / "mcp-ear"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, sha256: str, name: str) -> Path:
    """Return the local path of a weights file, downloading and verifying it on first use."""
    target = cache_dir() / name
    if target.is_file():
        return target
    _log(f"downloading {name} ({url}), one time only...")
    fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".part")
    os.close(fd)
    tmp_path = Path(tmp)
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp_path, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        got = _sha256(tmp_path)
        if got != sha256:
            raise RuntimeError(f"checksum mismatch for {name}: expected {sha256}, got {got}")
        tmp_path.replace(target)
    except Exception as e:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download {name} from {url} ({e}). Download it manually and set "
            f"MCP_EAR_YAMNET_WEIGHTS to its path, or place it at {target}."
        ) from e
    return target


def yamnet_weights_path() -> Path:
    override = os.environ.get("MCP_EAR_YAMNET_WEIGHTS")
    if override:
        p = Path(override).expanduser()
        if not p.is_file():
            raise RuntimeError(f"MCP_EAR_YAMNET_WEIGHTS points to a missing file: {p}")
        return p
    return fetch(YAMNET_URL, YAMNET_SHA256, "yamnet.h5")
