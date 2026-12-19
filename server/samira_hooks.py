"""Compile Samira interoception basis `.npz` artifacts into compact C++ binaries.

Runs once in the Python server before spawning the native C++ engine subprocess,
so the engine never needs Python/NumPy/ZIP dependencies at runtime.
"""

from __future__ import annotations

import atexit
import os
import struct
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

ENV_PERSONA_VECTOR = "SPLASH_PERSONA_VECTOR"
ENV_PERSONA_BIN = "SPLASH_PERSONA_BIN"
ENV_INTEROCEPTION_BASIS = "SPLASH_INTEROCEPTION_BASIS"
ENV_INTEROCEPTION_BIN = "SPLASH_INTEROCEPTION_BIN"

EXPECTED_PCA_DIM = 16
MIN_AXIS_STD = 1e-6

_LOCK = threading.Lock()
_TEMP_FILES: list[Path] = []
_CACHED_ENV: dict[tuple[str, int, int, int], str] = {}
_WARNED_PERSONA = False


def _cleanup_temp_files() -> None:
    with _LOCK:
        paths = list(_TEMP_FILES)
        _TEMP_FILES.clear()
        _CACHED_ENV.clear()
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


atexit.register(_cleanup_temp_files)


def _write_secure_temp(prefix: str, payload: bytes) -> Path:
    fd, raw_path = tempfile.mkstemp(prefix=prefix, suffix=".bin")
    path = Path(raw_path)
    try:
        os.chmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
    except Exception:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    _TEMP_FILES.append(path)
    return path


def _extract_strict_int(arr: np.ndarray, name: str) -> int:
    if arr.ndim != 0 or arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must be an integer scalar, got dtype={arr.dtype} shape={arr.shape}")
    return int(arr.item())


def compile_interoception_npz(npz_path: Path) -> bytes:
    """Validate an interoception basis `.npz` and encode it as a flat `SMIN` binary."""
    with np.load(npz_path, allow_pickle=False) as data:
        version = str(data["version"].item()).strip() if "version" in data else "v2_3axis"
        layer = _extract_strict_int(data["layer"], "layer")
        global_mean = data["global_mean"].astype("<f4")
        w_pca16 = data["W_pca16"].astype("<f4")
        w_axes = data["W_axes"].astype("<f4")
        axis_mean = data["axis_mean"].astype("<f4")
        axis_std = data["axis_std"].astype("<f4")

    if not version or len(version) > 64 or any(ord(c) < 0x20 or ord(c) > 0x7E for c in version):
        raise ValueError(f"invalid version string (must be printable ASCII, 1..64 bytes): {version!r}")
    version_bytes = version.encode("ascii")
    if not (1 <= layer < 256):
        raise ValueError(f"invalid layer index: {layer} (expected 1..255)")
    if global_mean.ndim != 1 or global_mean.shape[0] <= 0:
        raise ValueError(f"invalid global_mean shape: {global_mean.shape}")
    hdim = int(global_mean.shape[0])
    if w_pca16.shape != (hdim, EXPECTED_PCA_DIM):
        raise ValueError(f"invalid W_pca16 shape: {w_pca16.shape}")
    if w_axes.ndim != 2 or w_axes.shape[0] != hdim or not (1 <= w_axes.shape[1] <= 8):
        raise ValueError(f"invalid W_axes shape: {w_axes.shape}")
    k = int(w_axes.shape[1])
    if axis_mean.shape != (k,) or axis_std.shape != (k,):
        raise ValueError("axis_mean/axis_std mismatch with W_axes")
    for name, arr in (
        ("global_mean", global_mean),
        ("W_pca16", w_pca16),
        ("W_axes", w_axes),
        ("axis_mean", axis_mean),
        ("axis_std", axis_std),
    ):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values")
    if np.any(axis_std < MIN_AXIS_STD):
        raise ValueError(f"axis_std must be >= {MIN_AXIS_STD}")

    out = bytearray()
    out.extend(
        struct.pack(
            "<4sIIIIII",
            b"SMIN",
            1,
            layer,
            hdim,
            EXPECTED_PCA_DIM,
            k,
            len(version_bytes),
        )
    )
    out.extend(version_bytes)
    out.extend(np.ascontiguousarray(global_mean, dtype="<f4").tobytes())
    out.extend(np.ascontiguousarray(w_pca16.T, dtype="<f4").tobytes())
    out.extend(np.ascontiguousarray(w_axes.T, dtype="<f4").tobytes())
    out.extend(np.ascontiguousarray(axis_mean, dtype="<f4").tobytes())
    out.extend(np.ascontiguousarray(axis_std, dtype="<f4").tobytes())
    return bytes(out)


def prepare_engine_env(base_env: dict[str, str]) -> dict[str, str]:
    """Return engine subprocess env with compiled Samira interoception binary, if configured."""
    global _WARNED_PERSONA
    if base_env.get(ENV_PERSONA_VECTOR, "").strip() or base_env.get(ENV_PERSONA_BIN, "").strip():
        with _LOCK:
            if not _WARNED_PERSONA:
                _WARNED_PERSONA = True
                print(
                    "samira hooks: SPLASH_PERSONA_VECTOR/SPLASH_PERSONA_BIN is ignored (persona steering is not implemented for NemoChonk)",
                    file=sys.stderr,
                )

    intero_raw = (
        ""
        if base_env.get(ENV_INTEROCEPTION_BIN, "").strip()
        else base_env.get(ENV_INTEROCEPTION_BASIS, "").strip()
    )
    if not intero_raw:
        return base_env

    path = Path(intero_raw)
    try:
        st = path.stat()
    except OSError as exc:
        print(
            f"samira interoception hook: skipping unreadable {intero_raw}: {exc}",
            file=sys.stderr,
        )
        return base_env

    cache_key = (intero_raw, st.st_mtime_ns, st.st_size, st.st_ino)
    with _LOCK:
        cached_bin = _CACHED_ENV.get(cache_key)
        if cached_bin is not None and Path(cached_bin).is_file():
            merged = dict(base_env)
            merged[ENV_INTEROCEPTION_BIN] = cached_bin
            return merged

    try:
        payload = compile_interoception_npz(path)
    except Exception as exc:
        print(
            f"samira interoception hook: skipping invalid {intero_raw}: {exc}",
            file=sys.stderr,
        )
        return base_env

    with _LOCK:
        cached_bin = _CACHED_ENV.get(cache_key)
        if cached_bin is None or not Path(cached_bin).is_file():
            cached_bin = str(_write_secure_temp("splash-intero-", payload))
            _CACHED_ENV[cache_key] = cached_bin

    merged = dict(base_env)
    merged[ENV_INTEROCEPTION_BIN] = cached_bin
    return merged
