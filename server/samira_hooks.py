"""Compile Samira interoception basis and persona steering `.npz` artifacts into compact C++ binaries.

Runs once in the Python server before spawning the native C++ engine subprocess,
so the engine never needs Python/NumPy/ZIP dependencies at runtime.
"""

from __future__ import annotations

import atexit
import json
import math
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
MAX_RELATIVE_LAYER_SCALE = 0.35
MAX_RELATIVE_TOTAL_NORM = 0.75
MAX_ABSOLUTE_LAYER_SCALE = 6.0
MAX_ABSOLUTE_TOTAL_NORM = 12.0

_SCOPE_CODES = {
    "dual_phase": 0,
    "reply_only": 1,
    "think_only": 2,
    "all_decode": 3,
}

_LOCK = threading.Lock()
_TEMP_FILES: list[Path] = []
_CACHED_ENV: dict[tuple[str, str, int, int, int], str] = {}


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
    fd_owned = True
    try:
        os.fchmod(fd, 0o600)
        handle = os.fdopen(fd, "wb")
        fd_owned = False
        with handle:
            handle.write(payload)
            handle.flush()
    except Exception:
        if fd_owned:
            try:
                os.close(fd)
            except OSError:
                pass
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


def compile_persona_npz(npz_path: Path) -> bytes:
    """Validate a persona vector `.npz` and encode it as a flat `SMPR` binary."""
    with np.load(npz_path, allow_pickle=False) as data:
        if "meta_json" not in data:
            raise ValueError("missing meta_json in persona vector .npz")
        meta = json.loads(str(data["meta_json"].item()))
        if not isinstance(meta, dict):
            raise ValueError("meta_json must decode to an object")

        operator = str(meta.get("operator", "rms_preserving"))
        norm_mode = str(meta.get("norm_mode", "relative"))
        scope = str(meta.get("scope", "dual_phase"))
        if operator not in ("rms_preserving", "additive"):
            raise ValueError(f"unsupported operator: {operator!r}")
        if norm_mode not in ("relative", "absolute"):
            raise ValueError(f"unsupported norm_mode: {norm_mode!r}")
        if scope not in _SCOPE_CODES:
            raise ValueError(f"unsupported scope: {scope!r}")

        think_scale = float(meta.get("think_scale", 0.45))
        reply_scale = float(meta.get("reply_scale", 1.0))
        if not (math.isfinite(think_scale) and math.isfinite(reply_scale)):
            raise ValueError("non-finite phase scale")
        if not (0.0 <= think_scale <= 2.0 and 0.0 <= reply_scale <= 2.0):
            raise ValueError(f"phase scales out of range: {think_scale}, {reply_scale}")

        max_phase = max(think_scale, reply_scale) if scope == "dual_phase" else 1.0
        layers = meta.get("layers")
        if not isinstance(layers, list) or not layers or len(layers) > 20:
            raise ValueError("invalid layers list in meta_json")

        layer_cap = MAX_RELATIVE_LAYER_SCALE if norm_mode == "relative" else MAX_ABSOLUTE_LAYER_SCALE
        total_cap = MAX_RELATIVE_TOTAL_NORM if norm_mode == "relative" else MAX_ABSOLUTE_TOTAL_NORM

        hidden_dim: int | None = None
        seen: set[int] = set()
        deltas: list[tuple[int, np.ndarray]] = []
        total_sq = 0.0
        for raw_l in layers:
            if isinstance(raw_l, bool) or not isinstance(raw_l, int) or not (0 <= raw_l < 256):
                raise ValueError(f"invalid layer index: {raw_l!r}")
            if raw_l in seen:
                raise ValueError(f"duplicate layer index: {raw_l}")
            seen.add(raw_l)

            vk = f"L{raw_l}_vec"
            sk = f"L{raw_l}_scale"
            if vk not in data or sk not in data:
                raise ValueError(f"missing arrays for layer {raw_l}")
            vec = data[vk].astype(np.float32)
            scale = float(data[sk].item())
            if vec.ndim != 1 or vec.shape[0] <= 0 or not np.all(np.isfinite(vec)):
                raise ValueError(f"invalid vector for layer {raw_l}")
            if not math.isfinite(scale) or scale < 0.0:
                raise ValueError(f"invalid scale for layer {raw_l}: {scale}")
            if hidden_dim is None:
                hidden_dim = int(vec.shape[0])
            elif int(vec.shape[0]) != hidden_dim:
                raise ValueError(f"mismatched hidden_dim on layer {raw_l}: {vec.shape[0]} vs {hidden_dim}")

            vec64 = vec.astype(np.float64)
            v_norm = float(np.linalg.norm(vec64))
            if not math.isfinite(v_norm) or v_norm < 1e-8:
                raise ValueError(f"near-zero or non-finite vector norm on layer {raw_l}")
            unit64 = vec64 / v_norm
            eff_layer = scale * max_phase
            if eff_layer > layer_cap + 1e-6:
                raise ValueError(
                    f"layer {raw_l} effective scale {eff_layer:.4f} exceeds cap {layer_cap}"
                )
            total_sq += eff_layer * eff_layer
            delta = np.ascontiguousarray(unit64 * scale, dtype="<f4")
            if not np.all(np.isfinite(delta)):
                raise ValueError(f"non-finite delta after scaling on layer {raw_l}")
            deltas.append((raw_l, delta))

        total_norm = math.sqrt(total_sq)
        if total_norm > total_cap + 1e-6:
            raise ValueError(f"effective total norm {total_norm:.4f} exceeds cap {total_cap}")
        assert hidden_dim is not None

    out = bytearray()
    out.extend(
        struct.pack(
            "<4sIIIIIffI",
            b"SMPR",
            1,
            hidden_dim,
            0 if norm_mode == "relative" else 1,
            1 if operator == "rms_preserving" else 0,
            _SCOPE_CODES[scope],
            think_scale,
            reply_scale,
            len(deltas),
        )
    )
    for layer_idx, delta in deltas:
        out.extend(struct.pack("<I", layer_idx))
        out.extend(delta.tobytes())
    return bytes(out)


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


def _compile_cached_artifact(kind: str, raw_path: str, prefix: str, compiler) -> str | None:
    path = Path(raw_path)
    try:
        st = path.stat()
    except OSError as exc:
        print(f"samira {kind} hook: skipping unreadable {raw_path}: {exc}", file=sys.stderr)
        return None

    cache_key = (kind, raw_path, st.st_mtime_ns, st.st_size, st.st_ino)
    with _LOCK:
        cached_bin = _CACHED_ENV.get(cache_key)
        if cached_bin is not None and Path(cached_bin).is_file():
            return cached_bin

    try:
        payload = compiler(path)
    except Exception as exc:
        print(f"samira {kind} hook: skipping invalid {raw_path}: {exc}", file=sys.stderr)
        return None

    with _LOCK:
        cached_bin = _CACHED_ENV.get(cache_key)
        if cached_bin is None or not Path(cached_bin).is_file():
            cached_bin = str(_write_secure_temp(prefix, payload))
            _CACHED_ENV[cache_key] = cached_bin
        return cached_bin


def prepare_engine_env(base_env: dict[str, str]) -> dict[str, str]:
    """Return engine subprocess env with compiled Samira persona/interoception binaries, if configured."""
    merged: dict[str, str] | None = None

    persona_raw = (
        ""
        if base_env.get(ENV_PERSONA_BIN, "").strip()
        else base_env.get(ENV_PERSONA_VECTOR, "").strip()
    )
    if persona_raw:
        compiled = _compile_cached_artifact("persona", persona_raw, "splash-persona-", compile_persona_npz)
        if compiled is not None:
            merged = dict(base_env) if merged is None else merged
            merged[ENV_PERSONA_BIN] = compiled

    intero_raw = (
        ""
        if base_env.get(ENV_INTEROCEPTION_BIN, "").strip()
        else base_env.get(ENV_INTEROCEPTION_BASIS, "").strip()
    )
    if intero_raw:
        compiled = _compile_cached_artifact("interoception", intero_raw, "splash-intero-", compile_interoception_npz)
        if compiled is not None:
            merged = dict(base_env) if merged is None else merged
            merged[ENV_INTEROCEPTION_BIN] = compiled

    return base_env if merged is None else merged
