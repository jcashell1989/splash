"""Unit tests for Samira persona steering and interoception hooks."""

import json
import os
import stat
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dev.tests import native_peer
from server import backend as server_backend
from server import json_codec, metrics, samira_hooks
from server import protocol as wire


def _decode_event(raw: bytes):
    parser = wire.FrameParser()
    step = parser.consume(memoryview(raw))
    if step.issue:
        raise wire.ProtocolError(step.issue)
    return wire.decode_frame(step.frame)


class SamiraHooksTests(unittest.TestCase):
    def test_compile_persona_npz_valid_and_prepare_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "persona.npz"
            vec15 = np.linspace(-1.0, 1.0, 16, dtype=np.float32)
            vec27 = np.linspace(0.5, -0.5, 16, dtype=np.float32)
            meta = {
                "layers": [15, 27],
                "operator": "rms_preserving",
                "norm_mode": "relative",
                "scope": "dual_phase",
                "think_scale": 0.45,
                "reply_scale": 1.0,
            }
            np.savez(
                npz_path,
                meta_json=np.array(json.dumps(meta)),
                L15_vec=vec15,
                L15_scale=np.array(0.11, dtype=np.float32),
                L27_vec=vec27,
                L27_scale=np.array(0.07, dtype=np.float32),
            )
            raw = samira_hooks.compile_persona_npz(npz_path)
            self.assertEqual(raw[:4], b"SMPR")
            version, hidden, norm_mode, rms, scope, think_s, reply_s, num_layers = (
                struct.unpack_from("<IIIIIffI", raw, 4)
            )
            self.assertEqual(
                (version, hidden, norm_mode, rms, scope, num_layers),
                (1, 16, 0, 1, 0, 2),
            )
            self.assertAlmostEqual(think_s, 0.45, places=6)
            self.assertAlmostEqual(reply_s, 1.0, places=6)
            (layer0,) = struct.unpack_from("<I", raw, 36)
            self.assertEqual(layer0, 15)
            delta0 = np.frombuffer(raw, dtype="<f4", count=16, offset=40)
            expected0 = (vec15 / np.linalg.norm(vec15)) * 0.11
            np.testing.assert_allclose(delta0, expected0, rtol=1e-5, atol=1e-6)

            env = samira_hooks.prepare_engine_env({"SPLASH_PERSONA_VECTOR": str(npz_path)})
            bin_path = Path(env["SPLASH_PERSONA_BIN"])
            self.assertTrue(bin_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(bin_path).st_mode), 0o600)
            self.assertEqual(bin_path.read_bytes(), raw)

    def test_compile_persona_npz_rejects_non_finite(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "bad.npz"
            vec = np.zeros(8, dtype=np.float32)
            vec[0] = np.nan
            np.savez(
                npz_path,
                meta_json=np.array(json.dumps({"layers": [15]})),
                L15_vec=vec,
                L15_scale=np.array(0.1, dtype=np.float32),
            )
            with self.assertRaises(ValueError):
                samira_hooks.compile_persona_npz(npz_path)

    def test_compile_interoception_npz_valid_and_prepare_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "intero.npz"
            rng = np.random.default_rng(7)
            global_mean = rng.standard_normal(32).astype(np.float32)
            w_pca16 = rng.standard_normal((32, 16)).astype(np.float32)
            w_axes = rng.standard_normal((32, 3)).astype(np.float32)
            axis_mean = np.array([0.1, -0.2, 0.3], dtype=np.float32)
            axis_std = np.array([1.2, 0.8, 2.0], dtype=np.float32)
            np.savez(
                npz_path,
                global_mean=global_mean,
                W_pca16=w_pca16,
                W_axes=w_axes,
                axis_mean=axis_mean,
                axis_std=axis_std,
                layer=np.array(24),
                version=np.array("v2_3axis"),
            )
            raw = samira_hooks.compile_interoception_npz(npz_path)
            self.assertEqual(raw[:4], b"SMIN")
            version, layer, hidden, pca_dim, num_axes, ver_len = struct.unpack_from(
                "<6I", raw, 4
            )
            self.assertEqual(
                (version, layer, hidden, pca_dim, num_axes, ver_len),
                (1, 24, 32, 16, 3, 8),
            )
            self.assertEqual(raw[28 : 28 + ver_len], b"v2_3axis")

            env = samira_hooks.prepare_engine_env(
                {"SPLASH_INTEROCEPTION_BASIS": str(npz_path)}
            )
            bin_path = Path(env["SPLASH_INTEROCEPTION_BIN"])
            self.assertTrue(bin_path.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(bin_path).st_mode), 0o600)
            self.assertEqual(bin_path.read_bytes(), raw)

    def test_done_event_interoception_roundtrip_and_usage_dict(self):
        payload_dict = {
            "layer": 24,
            "basis": "v2_3axis",
            "think_tokens": 5,
            "s": [0.1, -0.2, 0.3],
            "z16": [0.0] * 16,
            "s_tokens": [[0.1, -0.2, 0.3]],
        }
        payload_json = json_codec.dumps(payload_dict)

        base_event = wire.DoneEvent(77, wire.FinishReason.STOP, 100, 20, 10, 20, 60, ())
        base_raw = native_peer.serialize_event(base_event)
        decoded_empty = _decode_event(base_raw)
        self.assertEqual(decoded_empty.interoception_json, "")

        tail_bytes = payload_json.encode("utf-8")
        header_len = wire._HEADER.size
        new_payload = base_raw[header_len:] + struct.pack("<I", len(tail_bytes)) + tail_bytes
        framed = wire._HEADER.pack(
            wire._MAGIC,
            wire.PROTOCOL_VERSION,
            int(wire.FrameType.DONE),
            len(new_payload),
        ) + new_payload
        decoded_full = _decode_event(framed)
        self.assertEqual(decoded_full.interoception_json, payload_json)
        self.assertEqual(json_codec.loads(decoded_full.interoception_json), payload_dict)

        # Truncated trailing interoception length must raise ProtocolError.
        bad_payload = base_raw[header_len:] + bytes([1, 0])
        bad_frame = wire._HEADER.pack(
            wire._MAGIC,
            wire.PROTOCOL_VERSION,
            int(wire.FrameType.DONE),
            len(bad_payload),
        ) + bad_payload
        with self.assertRaises(wire.ProtocolError):
            _decode_event(bad_frame)

        class _Job:
            reasoning_tokens = 5

        res_plain = server_backend.NativeResult(
            reason="stop",
            prompt_tokens=100,
            completion_tokens=20,
            start_to_first_token_ms=10.0,
            first_token_to_done_ms=20.0,
            request_wall_ms=30.0,
            interoception=None,
        )
        self.assertNotIn("interoception", metrics.usage_dict(res_plain, _Job()))

        res_intero = server_backend.NativeResult(
            reason="stop",
            prompt_tokens=100,
            completion_tokens=20,
            start_to_first_token_ms=10.0,
            first_token_to_done_ms=20.0,
            request_wall_ms=30.0,
            interoception=payload_dict,
        )
        usage = metrics.usage_dict(res_intero, _Job())
        self.assertEqual(usage["interoception"], payload_dict)

        class _NoThinkJob:
            reasoning_tokens = 0

        self.assertNotIn("interoception", metrics.usage_dict(res_intero, _NoThinkJob()))


if __name__ == "__main__":
    unittest.main()
