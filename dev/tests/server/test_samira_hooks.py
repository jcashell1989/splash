"""Unit tests for Samira interoception `.npz` compilation, wire roundtrip, and stop-truncation guard."""

from __future__ import annotations

import json
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from dev.tests import native_peer
from server import backend, metrics, protocol, samira_hooks


class _FakeStreamer:
    def __init__(self, reasoning_tokens: int, reasoning_open: bool):
        self._rt = reasoning_tokens
        self._open = reasoning_open

    def count_reasoning_tokens(self, _fmt, _thinking, _tools):
        return self._rt

    def reasoning_open(self, _fmt, _thinking, _tools):
        return self._open


class SamiraHooksTests(unittest.TestCase):
    def _write_basis(self, path: Path, *, layer=20, version="nc_b20_v1_5pc", axis_std=None):
        hdim = 16
        axes = 5
        if axis_std is None:
            axis_std = np.full((axes,), 0.5, dtype=np.float32)
        np.savez(
            path,
            version=np.array(version),
            layer=np.array(layer),
            global_mean=np.zeros((hdim,), dtype=np.float32),
            W_pca16=np.eye(hdim, 16, dtype=np.float32),
            W_axes=np.ones((hdim, axes), dtype=np.float32),
            axis_mean=np.zeros((axes,), dtype=np.float32),
            axis_std=np.asarray(axis_std, dtype=np.float32),
        )

    def test_compile_interoception_npz_valid_and_prepare_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz = Path(tmp) / "basis.npz"
            self._write_basis(npz)
            raw = samira_hooks.compile_interoception_npz(npz)
            magic, ver, layer, hdim, pca_dim, num_axes, ver_len = struct.unpack_from("<4sIIIIII", raw, 0)
            self.assertEqual((magic, ver, layer, hdim, pca_dim, num_axes, ver_len), (b"SMIN", 1, 20, 16, 16, 5, 13))
            self.assertEqual(raw[28 : 28 + ver_len], b"nc_b20_v1_5pc")

            env = samira_hooks.prepare_engine_env({"SPLASH_INTEROCEPTION_BASIS": str(npz)})
            self.assertIn("SPLASH_INTEROCEPTION_BIN", env)
            self.assertTrue(Path(env["SPLASH_INTEROCEPTION_BIN"]).is_file())

    def test_compile_rejects_invalid_layer_bool_float_zero_and_tiny_std(self):
        with tempfile.TemporaryDirectory() as tmp:
            for bad_layer in (0, 256, True, 20.5):
                npz = Path(tmp) / f"bad_{type(bad_layer).__name__}_{bad_layer}.npz"
                self._write_basis(npz, layer=bad_layer)
                with self.assertRaises(ValueError):
                    samira_hooks.compile_interoception_npz(npz)

            bad_std = Path(tmp) / "tiny_std.npz"
            self._write_basis(bad_std, axis_std=np.array([1e-9, 1.0, 1.0, 1.0, 1.0], dtype=np.float32))
            with self.assertRaises(ValueError):
                samira_hooks.compile_interoception_npz(bad_std)

            bad_ver = Path(tmp) / "bad_ver.npz"
            self._write_basis(bad_ver, version="bad\nver")
            with self.assertRaises(ValueError):
                samira_hooks.compile_interoception_npz(bad_ver)

    def test_prepare_engine_env_does_not_cache_failures_and_recompiles_on_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz = Path(tmp) / "recoverable.npz"
            # 1. Missing file fails cleanly and must NOT cache failure
            env1 = samira_hooks.prepare_engine_env({"SPLASH_INTEROCEPTION_BASIS": str(npz)})
            self.assertNotIn("SPLASH_INTEROCEPTION_BIN", env1)

            # 2. Create valid file at same path -> succeeds now
            self._write_basis(npz, version="nc_v1")
            env2 = samira_hooks.prepare_engine_env({"SPLASH_INTEROCEPTION_BASIS": str(npz)})
            self.assertIn("SPLASH_INTEROCEPTION_BIN", env2)
            bin1 = Path(env2["SPLASH_INTEROCEPTION_BIN"])
            self.assertIn(b"nc_v1", bin1.read_bytes())

            # 3. Overwrite with updated basis (different size/mtime) -> recompiles
            self._write_basis(npz, version="nc_v2_updated")
            env3 = samira_hooks.prepare_engine_env({"SPLASH_INTEROCEPTION_BASIS": str(npz)})
            bin2 = Path(env3["SPLASH_INTEROCEPTION_BIN"])
            self.assertNotEqual(bin1, bin2)
            self.assertIn(b"nc_v2_updated", bin2.read_bytes())

    def test_done_event_wire_roundtrip_via_native_peer_and_usage_dict(self):
        payload = json.dumps(
            {
                "layer": 20,
                "basis": "nc_b20_v1_5pc",
                "think_tokens": 12,
                "s": [0.17, -0.38, -0.09, 2.76, 0.68],
                "z16": [1.0] + [0.0] * 15,
                "s_tokens": [[0.17, -0.38, -0.09, 2.76, 0.68]],
            },
            separators=(",", ":"),
        )
        done_in = protocol.DoneEvent(
            request_id=7,
            reason=protocol.FinishReason.STOP,
            bounded=False,
            prompt_tokens=100,
            completion_tokens=40,
            prefill_micros=1000,
            decode_micros=2000,
            wall_micros=3000,
            deduplicated_tokens=10,
            drafted_tokens=0,
            accepted_draft_tokens=0,
            draft_cycles=0,
            option_logits=(),
            interoception_json=payload,
        )
        frame_bytes = native_peer.serialize_event(done_in)
        parser = protocol.FrameParser()
        step = parser.consume(frame_bytes)
        self.assertIsNone(step.issue)
        self.assertIsNotNone(step.frame)
        self.assertEqual(step.consumed_bytes, len(frame_bytes))
        decoded = protocol.decode_frame(step.frame)
        self.assertIsInstance(decoded, protocol.DoneEvent)
        self.assertEqual(decoded.interoception_json, payload)

        parsed = backend._parse_interoception(decoded.interoception_json)
        class _Cache:
            matched_tokens = 10
            def reuse(self):
                return {}
        class _Result:
            prompt_tokens = 100
            completion_tokens = 40
            cache = _Cache()
            interoception = parsed
        class _Job:
            reasoning_tokens = 12
        usage = metrics.usage_dict(_Result(), _Job())
        self.assertEqual(usage["interoception"]["layer"], 20)
        self.assertEqual(usage["interoception"]["basis"], "nc_b20_v1_5pc")
        self.assertEqual(len(usage["interoception"]["s"]), 5)

    def test_stop_truncated_reasoning_drops_interoception(self):
        sample = {"layer": 20, "basis": "nc_b20_v1_5pc", "think_tokens": 20, "s": [0, 0, 0, 0, 0]}
        # Stop sequence inside reasoning -> dropped
        self.assertIsNone(
            backend._filter_stop_truncated_interoception(
                sample, "STOP", _FakeStreamer(reasoning_tokens=12, reasoning_open=True), None, True, False
            )
        )
        # Stop sequence truncated speculative thinking tokens -> dropped
        self.assertIsNone(
            backend._filter_stop_truncated_interoception(
                sample, "STOP", _FakeStreamer(reasoning_tokens=15, reasoning_open=False), None, True, False
            )
        )
        # Stop sequence in final answer after </think> -> preserved
        self.assertEqual(
            backend._filter_stop_truncated_interoception(
                sample, "STOP", _FakeStreamer(reasoning_tokens=20, reasoning_open=False), None, True, False
            ),
            sample,
        )


    def test_stop_sequence_withholding_think_close_drops_interoception(self):
        from unittest import mock
        from server import chat_format

        class _FakeBackend:
            def __init__(self):
                self._ids = {"[THINK]": 34, "[/THINK]": 35}
                self._tok = {10: "visible ", 11: "hidden", 12: "answer", 13: "STOP"}

            def token_to_id(self, text):
                return self._ids.get(text)

            def decode(self, ids, skip_special_tokens=True):
                return "".join(self._tok.get(i, "") for i in ids)

        class _FakeTok:
            def __init__(self):
                self.backend_tokenizer = _FakeBackend()
            def decode(self, ids, **_kw):
                return self.backend_tokenizer.decode(ids)

        class _StepDec:
            def step(self, be, tid):
                return be._tok.get(tid, "")

        with mock.patch.object(backend, "DecodeStream", side_effect=lambda **_kw: _StepDec()):
            published = []
            streamer = backend.CallbackStreamer(
                _FakeTok(),
                published.append,
                stop_sequences=["hidden[/THINK]"],
                tags=("[THINK]", "[/THINK]"),
            )
            streamer.put_tokens([10, 11, 35])
            self.assertEqual("".join(published), "visible ")
            self.assertEqual(streamer.stop_sequence, "hidden[/THINK]")
            sample = {"layer": 20, "basis": "nc_b20_v1_5pc", "think_tokens": 2, "s": [0, 0, 0, 0, 0]}
            self.assertIsNone(
                backend._filter_stop_truncated_interoception(
                    sample, streamer.stop_sequence, streamer, chat_format.TEKKEN, True, False
                )
            )

            published2 = []
            streamer2 = backend.CallbackStreamer(
                _FakeTok(),
                published2.append,
                stop_sequences=["STOP"],
                tags=("[THINK]", "[/THINK]"),
            )
            streamer2.put_tokens([10, 11, 35, 12, 13])
            self.assertEqual(streamer2.stop_sequence, "STOP")
            self.assertEqual(
                backend._filter_stop_truncated_interoception(
                    sample, streamer2.stop_sequence, streamer2, chat_format.TEKKEN, True, False
                ),
                sample,
            )

            # Unused stop prefix "]X" splits published "[/THINK]" across two sends -> still retained
            published3 = []
            streamer3 = backend.CallbackStreamer(
                _FakeTok(),
                published3.append,
                stop_sequences=["]X", "STOP"],
                tags=("[THINK]", "[/THINK]"),
            )
            streamer3.put_tokens([10, 11, 35, 12, 13])
            self.assertEqual(streamer3.stop_sequence, "STOP")
            self.assertEqual(
                backend._filter_stop_truncated_interoception(
                    sample, streamer3.stop_sequence, streamer3, chat_format.TEKKEN, True, False
                ),
                sample,
            )

    def test_calls_end_reasoning_stop_truncation(self):
        from unittest import mock
        from server import chat_format

        class _QwenBackend:
            def __init__(self):
                self._ids = {
                    "</think>": chat_format.QWEN.think_end_id,
                    "<tool_call>": chat_format.QWEN.call_open_id,
                }
                self._tok = {
                    10: "plan ",
                    11: "step",
                    12: "\n<function=search>",
                    13: "arg",
                    14: "STOP",
                }

            def token_to_id(self, text):
                return self._ids.get(text)

            def decode(self, ids, skip_special_tokens=True):
                out = []
                inv = {v: k for k, v in self._ids.items()}
                for i in ids:
                    if not skip_special_tokens and i in inv:
                        out.append(inv[i])
                    else:
                        out.append(self._tok.get(i, ""))
                return "".join(out)

        class _QwenTok:
            def __init__(self):
                self.backend_tokenizer = _QwenBackend()

            def decode(self, ids, skip_special_tokens=False, **_kw):
                return self.backend_tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

        class _StepDec:
            def step(self, be, tid):
                return be._tok.get(tid, "")

        sample = {"layer": 20, "basis": "nc_b20_v1_5pc", "think_tokens": 2, "s": [0, 0, 0, 0, 0]}
        call_tid = chat_format.QWEN.call_open_id
        with mock.patch.object(backend, "DecodeStream", side_effect=lambda **_kw: _StepDec()):
            # Tool call closes reasoning before STOP -> valid telemetry preserved
            pub_ok = []
            s_ok = backend.CallbackStreamer(
                _QwenTok(),
                pub_ok.append,
                stop_sequences=["STOP"],
                tags=chat_format.QWEN.tags,
            )
            s_ok.put_tokens([10, 11, call_tid, 12, 13, 14])
            self.assertEqual(s_ok.stop_sequence, "STOP")
            self.assertEqual(
                backend._filter_stop_truncated_interoception(
                    sample, s_ok.stop_sequence, s_ok, chat_format.QWEN, True, True
                ),
                sample,
            )

            # Stop sequence withholds "\n<function=" after <tool_call> -> reasoning still open -> dropped
            pub_cut = []
            s_cut = backend.CallbackStreamer(
                _QwenTok(),
                pub_cut.append,
                stop_sequences=["\n<function="],
                tags=chat_format.QWEN.tags,
            )
            s_cut.put_tokens([10, 11, call_tid, 12])
            self.assertEqual(s_cut.stop_sequence, "\n<function=")
            self.assertIsNone(
                backend._filter_stop_truncated_interoception(
                    sample, s_cut.stop_sequence, s_cut, chat_format.QWEN, True, True
                )
            )

    def test_compile_persona_npz_valid_and_prepare_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz = Path(tmp) / "persona.npz"
            hdim = 24
            vec14 = np.ones((hdim,), dtype=np.float32)
            vec24 = np.linspace(-1.0, 1.0, hdim, dtype=np.float32)
            meta = {
                "operator": "rms_preserving",
                "norm_mode": "relative",
                "scope": "dual_phase",
                "think_scale": 0.45,
                "reply_scale": 1.0,
                "layers": [14, 24],
            }
            np.savez(
                npz,
                meta_json=np.array(json.dumps(meta)),
                L14_vec=vec14,
                L14_scale=np.array(0.10, dtype=np.float32),
                L24_vec=vec24,
                L24_scale=np.array(0.08, dtype=np.float32),
            )
            raw = samira_hooks.compile_persona_npz(npz)
            magic, ver, dim, norm_mode, rms_pres, scope, think_s, reply_s, n_layers = struct.unpack_from(
                "<4sIIIIIffI", raw, 0
            )
            self.assertEqual((magic, ver, dim, norm_mode, rms_pres, scope, n_layers), (b"SMPR", 1, hdim, 0, 1, 0, 2))
            self.assertAlmostEqual(think_s, 0.45, places=5)
            self.assertAlmostEqual(reply_s, 1.0, places=5)

            env = samira_hooks.prepare_engine_env({"SPLASH_PERSONA_VECTOR": str(npz)})
            self.assertIn("SPLASH_PERSONA_BIN", env)
            self.assertTrue(Path(env["SPLASH_PERSONA_BIN"]).is_file())

    def test_compile_persona_npz_rejects_excessive_scale_and_bad_meta(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad_scale.npz"
            meta = {"operator": "rms_preserving", "norm_mode": "relative", "scope": "dual_phase", "layers": [14]}
            np.savez(
                bad,
                meta_json=np.array(json.dumps(meta)),
                L14_vec=np.ones((12,), dtype=np.float32),
                L14_scale=np.array(0.50, dtype=np.float32),  # exceeds 0.35 relative layer cap
            )
            with self.assertRaises(ValueError):
                samira_hooks.compile_persona_npz(bad)

            # Large finite float32 vector (~1e20) must normalize cleanly in float64 rather than zeroing out
            large = Path(tmp) / "large_norm.npz"
            meta_ok = {"operator": "rms_preserving", "norm_mode": "relative", "scope": "dual_phase", "layers": [14]}
            np.savez(
                large,
                meta_json=np.array(json.dumps(meta_ok)),
                L14_vec=np.full((12,), 1e20, dtype=np.float32),
                L14_scale=np.array(0.10, dtype=np.float32),
            )
            raw = samira_hooks.compile_persona_npz(large)
            hdr_sz = struct.calcsize("<4sIIIIIffI")
            delta = np.frombuffer(raw[hdr_sz + 4 :], dtype="<f4")
            self.assertAlmostEqual(float(np.linalg.norm(delta)), 0.10, places=5)


if __name__ == "__main__":
    unittest.main()
