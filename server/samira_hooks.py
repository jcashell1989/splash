"""Prepare Samira persona-steering and Layer-24 interoception binaries for
the native Splash engine.

Reads SPLASH_PERSONA_VECTOR and SPLASH_INTEROCEPTION_BASIS `.npz` files using
the same validation invariants as omlx_persona_steering.py and
omlx_interoception.py, writes compact 0600 binary files (`SMPR` / `SMIN`) once
per server process, and injects `SPLASH_PERSONA_BIN` / `SPLASH_INTEROCEPTION_BIN`
into the engine subprocess environment.
"""

from __future__ import annotations

import atexit
import json
import math
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

ENV_PERSONA_VECTOR = "SPLASH_PERSONA_VECTOR"
ENV_PERSONA_BIN = "SPLASH_PERSONA_BIN"
ENV_INTEROCEPTION_BASIS = "SPLASH_INTEROCEPTION_BASIS"
ENV_INTEROCEPTION_BIN = "SPLASH_INTEROCEPTION_BIN"

EXPECTED_PCA_DIM = 16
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

_CACHED_ENV: dict[tuple[str, str], dict[str, str]] = {}
_TEMP_FILES: list[Path] = []


def _cleanup_temp_files() -> None:
    for path in _TEMP_FILES:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
    _TEMP_FILES.clear()


atexit.register(_cleanup_temp_files)


def _write_secure_temp(prefix: str, payload: bytes) -> Path:
    fd, raw_path = tempfile.mkstemp(prefix=prefix, suffix=".bin")
    path = Path(raw_path)
    fd_owned = True
    try:
        os.fchmod(fd, 0o600)
        fh = os.fdopen(fd, "wb")
        fd_owned = False
        with fh:
            fh.write(payload)
            fh.flush()
    except Exception:
        if fd_owned:
            os.close(fd)
        path.unlink(missing_ok=True)
        raise
    _TEMP_FILES.append(path)
    return path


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

        layer_cap = (
            MAX_RELATIVE_LAYER_SCALE if norm_mode == "relative" else MAX_ABSOLUTE_LAYER_SCALE
        )
        total_cap = (
            MAX_RELATIVE_TOTAL_NORM if norm_mode == "relative" else MAX_ABSOLUTE_TOTAL_NORM
        )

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
            if not math.isfinite(scale):
                raise ValueError(f"non-finite scale for layer {raw_l}")
            eff_scale = abs(scale) * max_phase
            if eff_scale > layer_cap + 1e-6:
                raise ValueError(f"layer {raw_l} scale {eff_scale:.4f} exceeds cap {layer_cap}")
            if hidden_dim is None:
                hidden_dim = int(vec.shape[0])
            elif int(vec.shape[0]) != hidden_dim:
                raise ValueError(f"hidden_dim mismatch at layer {raw_l}")
            if abs(scale) <= 1e-8:
                continue
            norm = float(np.linalg.norm(vec))
            if norm <= 1e-8:
                continue
            delta = ((vec / norm) * scale).astype("<f4", copy=False)
            deltas.append((raw_l, delta))
            total_sq += eff_scale * eff_scale

        if not deltas or hidden_dim is None:
            raise ValueError("persona vector contains no active layers")
        if math.sqrt(total_sq) > total_cap + 1e-6:
            raise ValueError(f"total norm {math.sqrt(total_sq):.4f} exceeds cap {total_cap}")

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
        out.extend(np.ascontiguousarray(delta, dtype="<f4").tobytes())
    return bytes(out)


def compile_interoception_npz(npz_path: Path) -> bytes:
    """Validate an interoception basis `.npz` and encode it as a flat `SMIN` binary."""
    with np.load(npz_path, allow_pickle=False) as data:
        version = str(data["version"].item()).strip() if "version" in data else "v2_3axis"
        layer = int(data["layer"].item())
        global_mean = data["global_mean"].astype("<f4")
        w_pca16 = data["W_pca16"].astype("<f4")
        w_axes = data["W_axes"].astype("<f4")
        axis_mean = data["axis_mean"].astype("<f4")
        axis_std = data["axis_std"].astype("<f4")

    version_bytes = version.encode("utf-8")
    if not (0 <= layer < 256):
        raise ValueError(f"invalid layer index: {layer}")
    if not (1 <= len(version_bytes) <= 64):
        raise ValueError(f"invalid version string: {version!r}")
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
    if np.any(axis_std <= 0):
        raise ValueError("axis_std must be strictly positive")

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
    """Return engine subprocess env with compiled Samira hook binaries, if configured."""
    persona_raw = (
        "" if base_env.get(ENV_PERSONA_BIN, "").strip() else base_env.get(ENV_PERSONA_VECTOR, "").strip()
    )
    intero_raw = (
        ""
        if base_env.get(ENV_INTEROCEPTION_BIN, "").strip()
        else base_env.get(ENV_INTEROCEPTION_BASIS, "").strip()
    )
    if not persona_raw and not intero_raw:
        return base_env
    key = (persona_raw, intero_raw)
    cached = _CACHED_ENV.get(key)
    if cached is not None and all(Path(path).is_file() for path in cached.values()):
        if not cached:
            return base_env
        merged = dict(base_env)
        merged.update(cached)
        return merged

    prepared: dict[str, str] = {}
    if persona_raw:
        try:
            payload = compile_persona_npz(Path(persona_raw))
            prepared[ENV_PERSONA_BIN] = str(_write_secure_temp("splash-persona-", payload))
        except Exception as exc:
            print(
                f"samira persona hook: skipping invalid {persona_raw}: {exc}",
                file=sys.stderr,
            )
    if intero_raw:
        try:
            payload = compile_interoception_npz(Path(intero_raw))
            prepared[ENV_INTEROCEPTION_BIN] = str(_write_secure_temp("splash-intero-", payload))
        except Exception as exc:
            print(
                f"samira interoception hook: skipping invalid {intero_raw}: {exc}",
                file=sys.stderr,
            )
    _CACHED_ENV[key] = prepared
    if not prepared:
        return base_env
    merged = dict(base_env)
    merged.update(prepared)
    return merged
