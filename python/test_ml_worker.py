from __future__ import annotations

import hashlib
import io
import json
import socket
import struct
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import rigmesh_ml_worker as worker


def _rpc(port: int, header: dict, payload: bytes = b"") -> worker.Frame:
    codec = worker.FrameCodec()
    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
        sock.sendall(codec.encode(worker.Frame(header, payload)))
        buf = bytearray()
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                raise RuntimeError("EOF before reply")
            buf.extend(chunk)
            frames = codec.drain(buf)
            if frames:
                return frames[0]


class MlWorkerTest(unittest.TestCase):
    def test_rm01_frame_roundtrip_and_bad_magic(self) -> None:
        codec = worker.FrameCodec()
        wire = codec.encode(worker.Frame({"op": "ping", "n": 1}, b"\x01\x02\x03"))
        buf = bytearray(wire)
        frames = codec.drain(buf)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0].header["op"], "ping")
        self.assertEqual(frames[0].payload, b"\x01\x02\x03")
        self.assertEqual(len(buf), 0)

        with self.assertRaises(ValueError):
            codec.drain(bytearray(b"BAD!12345678"))

    def test_probe_runtimes_and_selftest(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = worker.main(["--probe-runtimes"])
        self.assertEqual(code, 0)
        report = json.loads(buf.getvalue())
        self.assertEqual(report["schema"], "rigmesh.ml.runtimes.v1")
        self.assertTrue(report["runtimes"]["python_stdlib"]["available"])

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            code2 = worker.main(["--selftest"])
        self.assertEqual(code2, 0)
        self.assertTrue(json.loads(buf2.getvalue())["passed"])

    def test_loopback_serve_auth_sha256_and_infer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "tiny.json"
            model = {
                "layers": [
                    {"weights": [[1.0, 0.0], [0.0, 1.0]], "bias": [0.5, -0.5], "activation": "relu"},
                    {"weights": [[1.0, -1.0], [-1.0, 1.0]], "bias": [0.0, 0.0], "activation": "softmax"},
                ]
            }
            raw = json.dumps(model).encode("utf-8")
            model_path.write_bytes(raw)
            sha = hashlib.sha256(raw).hexdigest()

            token = "ephemeral-test-token-123"
            ready_port: list[int] = []

            # Pick free ephemeral port cleanly.
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            ready_port.append(port)

            t = threading.Thread(target=worker.serve, args=("127.0.0.1", port, token), daemon=True)
            t.start()

            # Wait briefly for listener.
            import time

            for _ in range(50):
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        break
                except OSError:
                    time.sleep(0.02)

            try:
                bad = _rpc(port, {"op": "ping", "token": "wrong"})
                self.assertEqual(bad.header.get("error"), "unauthorized")

                tampered = _rpc(
                    port,
                    {
                        "op": "load_model",
                        "token": token,
                        "model_id": "tiny",
                        "format": "json_linear",
                        "path": str(model_path),
                        "sha256": "0" * 64,
                    },
                )
                self.assertIn("SHA-256", tampered.header.get("error", ""))

                loaded = _rpc(
                    port,
                    {
                        "op": "load_model",
                        "token": token,
                        "model_id": "tiny",
                        "format": "json_linear",
                        "path": str(model_path),
                        "sha256": sha,
                    },
                )
                self.assertTrue(loaded.header.get("ok"))

                inp_bytes = struct.pack("<2f", 1.5, 0.2)
                rep = _rpc(
                    port,
                    {
                        "op": "infer",
                        "token": token,
                        "model_id": "tiny",
                        "tensors": [{"name": "input", "dtype": "f32", "shape": [1, 2], "offset": 0, "length": len(inp_bytes)}],
                    },
                    inp_bytes,
                )
                self.assertTrue(rep.header.get("ok"))
                vals = struct.unpack("<2f", rep.payload)
                self.assertAlmostEqual(sum(vals), 1.0, places=5)
                self.assertGreater(vals[0], vals[1])

                unloaded = _rpc(port, {"op": "unload_model", "token": token, "model_id": "tiny"})
                self.assertTrue(unloaded.header.get("unloaded"))
            finally:
                try:
                    _rpc(port, {"op": "shutdown", "token": token})
                except OSError:
                    pass
                t.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
