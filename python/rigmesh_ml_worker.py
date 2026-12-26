"""Zero-dependency Python 3 RM01 ML inference worker for rigmesh-ml.

Implements byte-exact RM01 framing, little-endian binary tensor pack/unpack
matching TensorWireCodec.php, graceful optional runtime probing (openvino,
onnxruntime, torch), SHA-256-verified model loading with symlink refusal,
stdlib json_linear dense MLP inference, and token-authenticated loopback serving.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import platform
import socket
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAGIC = b"RM01"
PREFIX_BYTES = 12
DEFAULT_MAX_HEADER_BYTES = 262_144
DEFAULT_MAX_PAYLOAD_BYTES = 67_108_864

DTYPE_WIDTH = {
    "f32": 4,
    "f16": 2,
    "i32": 4,
    "i64": 8,
    "u8": 1,
}


@dataclass(frozen=True)
class Frame:
    header: dict[str, Any]
    payload: bytes = b""


class FrameCodec:
    def __init__(
        self,
        max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
    ) -> None:
        self.max_header_bytes = max_header_bytes
        self.max_payload_bytes = max_payload_bytes

    def encode(self, frame: Frame) -> bytes:
        header_bytes = json.dumps(frame.header, separators=(",", ":")).encode("utf-8")
        if len(header_bytes) > self.max_header_bytes:
            raise ValueError(f"Header exceeds max bytes ({len(header_bytes)} > {self.max_header_bytes}).")
        if len(frame.payload) > self.max_payload_bytes:
            raise ValueError(f"Payload exceeds max bytes ({len(frame.payload)} > {self.max_payload_bytes}).")
        return MAGIC + struct.pack(">II", len(header_bytes), len(frame.payload)) + header_bytes + frame.payload

    def drain(self, buf: bytearray) -> list[Frame]:
        frames: list[Frame] = []
        offset = 0
        total = len(buf)
        while total - offset >= PREFIX_BYTES:
            if bytes(buf[offset : offset + 4]) != MAGIC:
                raise ValueError("Invalid RM01 frame magic.")
            header_len, payload_len = struct.unpack(">II", buf[offset + 4 : offset + 12])
            if header_len <= 0 or header_len > self.max_header_bytes:
                raise ValueError(f"RM01 header length out of bounds: {header_len}.")
            if payload_len > self.max_payload_bytes:
                raise ValueError(f"RM01 payload length out of bounds: {payload_len}.")
            frame_size = PREFIX_BYTES + header_len + payload_len
            if total - offset < frame_size:
                break
            header_raw = bytes(buf[offset + PREFIX_BYTES : offset + PREFIX_BYTES + header_len])
            payload = bytes(buf[offset + PREFIX_BYTES + header_len : offset + frame_size])
            decoded = json.loads(header_raw.decode("utf-8"))
            if not isinstance(decoded, dict):
                raise ValueError("RM01 header must decode to an object.")
            frames.append(Frame(decoded, payload))
            offset += frame_size
        if offset > 0:
            del buf[:offset]
        return frames


def detect_os_env() -> str:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        return "windows"
    if sys_name == "darwin":
        return "macos"
    if sys_name == "linux":
        try:
            if "microsoft" in Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower():
                return "wsl2"
        except OSError:
            pass
        return "linux-native"
    return "unknown"


def _tensor_element_count(shape: list[int]) -> int:
    count = 1
    for d in shape:
        if not isinstance(d, int) or d < 1:
            raise ValueError("Tensor shape dimensions must be positive integers.")
        count *= d
    return count


def unpack_tensors(descriptors: list[dict[str, Any]], payload: bytes) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    total = len(payload)
    for desc in descriptors:
        name = str(desc["name"])
        dtype = str(desc["dtype"])
        if dtype not in DTYPE_WIDTH:
            raise ValueError(f"Unsupported tensor dtype: {dtype}")
        shape = [int(d) for d in desc["shape"]]
        offset = int(desc["offset"])
        length = int(desc["length"])
        expected = _tensor_element_count(shape) * DTYPE_WIDTH[dtype]
        if length != expected:
            raise ValueError(f"Tensor '{name}' length mismatch ({length} != {expected}).")
        if offset < 0 or length < 0 or offset + length > total:
            raise ValueError(f"Tensor '{name}' exceeds payload bounds.")
        out.append({"name": name, "dtype": dtype, "shape": shape, "bytes": payload[offset : offset + length]})
    return out


def pack_tensors(tensors: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bytes]:
    descriptors: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    offset = 0
    for t in tensors:
        raw = t["bytes"]
        length = len(raw)
        descriptors.append(
            {
                "name": t["name"],
                "dtype": t["dtype"],
                "shape": t["shape"],
                "offset": offset,
                "length": length,
            }
        )
        chunks.append(raw)
        offset += length
    return descriptors, b"".join(chunks)


def probe_runtimes() -> dict[str, Any]:
    os_env = detect_os_env()
    runtimes: dict[str, dict[str, Any]] = {
        "python_stdlib": {
            "available": True,
            "version": platform.python_version(),
            "devices": [{"id": "CPU.0", "kind": "cpu", "name": f"Python CPU ({platform.machine()})"}],
        }
    }

    try:
        import openvino as ov  # type: ignore

        core = ov.Core()
        devs: list[dict[str, Any]] = []
        for dev_id in core.available_devices:
            prefix = str(dev_id).split(".")[0].upper()
            kind = "npu" if prefix == "NPU" else "cpu" if prefix == "CPU" else "dgpu"
            if prefix == "GPU":
                try:
                    dt = str(core.get_property(dev_id, "DEVICE_TYPE")).upper()
                    kind = "igpu" if "INTEGRATED" in dt else "dgpu"
                except Exception:
                    pass
            devs.append({"id": str(dev_id), "kind": kind, "name": str(dev_id)})
        runtimes["openvino"] = {"available": True, "version": str(ov.__version__), "devices": devs}
    except Exception:
        runtimes["openvino"] = {"available": False, "version": None, "devices": []}

    try:
        import onnxruntime as ort  # type: ignore

        providers = list(ort.get_available_providers())
        devs = []
        for p in providers:
            pl = p.lower()
            kind = "npu" if "qnn" in pl or "npu" in pl else "dgpu" if ("cuda" in pl or "dml" in pl or "rocm" in pl) else "cpu"
            devs.append({"id": p, "kind": kind, "name": p})
        runtimes["onnxruntime"] = {"available": True, "version": str(ort.__version__), "devices": devs}
    except Exception:
        runtimes["onnxruntime"] = {"available": False, "version": None, "devices": []}

    try:
        import torch  # type: ignore

        devs = [{"id": "cpu", "kind": "cpu", "name": "PyTorch CPU"}]
        if torch.cuda.is_available():
            devs.append({"id": "cuda:0", "kind": "dgpu", "name": "PyTorch CUDA"})
        runtimes["torch"] = {"available": True, "version": str(torch.__version__), "devices": devs}
    except Exception:
        runtimes["torch"] = {"available": False, "version": None, "devices": []}

    return {
        "schema": "rigmesh.ml.runtimes.v1",
        "os_env": os_env,
        "python_available": True,
        "python_version": platform.python_version(),
        "runtimes": runtimes,
        "provenance": "measured",
    }


def _softmax(logits: list[float]) -> list[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    if s <= 0.0:
        return [1.0 / len(logits)] * len(logits)
    return [e / s for e in exps]


def _apply_layer(vec: list[float], layer: dict[str, Any]) -> list[float]:
    weights = layer["weights"]
    bias = layer["bias"]
    activation = str(layer.get("activation", "none")).lower()
    if len(weights) == 0 or len(bias) != len(weights):
        raise ValueError("Layer bias length must match output dimension.")
    in_dim = len(vec)
    out: list[float] = []
    for row, b in zip(weights, bias):
        if len(row) != in_dim:
            raise ValueError(f"Weight row dimension mismatch ({len(row)} != {in_dim}).")
        out.append(float(b) + sum(float(w) * x for w, x in zip(row, vec)))
    if activation == "relu":
        return [v if v > 0.0 else 0.0 for v in out]
    if activation == "sigmoid":
        return [1.0 / (1.0 + math.exp(-v)) for v in out]
    if activation == "softmax":
        return _softmax(out)
    if activation == "none":
        return out
    raise ValueError(f"Unsupported activation: {activation}")


def run_json_linear(model_data: dict[str, Any], tensor: dict[str, Any]) -> dict[str, Any]:
    if tensor["dtype"] != "f32":
        raise ValueError("json_linear expects f32 input tensor.")
    shape = tensor["shape"]
    if len(shape) == 1:
        batch_size, in_dim = 1, shape[0]
    elif len(shape) == 2:
        batch_size, in_dim = shape[0], shape[1]
    else:
        raise ValueError("json_linear expects rank-1 or rank-2 input tensor.")

    count = batch_size * in_dim
    values = list(struct.unpack(f"<{count}f", tensor["bytes"]))
    layers = model_data["layers"]
    out_values: list[float] = []
    out_dim = in_dim

    for b in range(batch_size):
        vec = values[b * in_dim : (b + 1) * in_dim]
        for layer in layers:
            vec = _apply_layer(vec, layer)
        out_dim = len(vec)
        out_values.extend(vec)

    out_bytes = struct.pack(f"<{len(out_values)}f", *out_values)
    return {"name": "output", "dtype": "f32", "shape": [batch_size, out_dim], "bytes": out_bytes}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


class ModelStore:
    def __init__(self) -> None:
        self.models: dict[str, dict[str, Any]] = {}

    def load_model(self, header: dict[str, Any]) -> dict[str, Any]:
        model_id = str(header.get("model_id", "")).strip()
        fmt = str(header.get("format", "")).strip()
        raw_path = str(header.get("path", "")).strip()
        expected_sha = str(header.get("sha256", "")).strip().lower()
        if not model_id or not fmt or not raw_path:
            raise ValueError("load_model requires model_id, format, and path.")
        if fmt == "pytorch_pickle":
            raise ValueError("Refusing unsafe pytorch_pickle format in default worker.")
        path = Path(raw_path)
        if path.is_symlink() or not path.is_file():
            raise ValueError("Model path does not exist or is a symlink.")
        actual_sha = _sha256_file(path)
        if expected_sha and not hmac.compare_digest(actual_sha, expected_sha):
            raise ValueError("Model SHA-256 verification failed.")
        if fmt == "json_linear":
            parsed = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict) or not isinstance(parsed.get("layers"), list) or not parsed["layers"]:
                raise ValueError("Invalid json_linear model payload.")
            self.models[model_id] = {"format": fmt, "data": parsed, "sha256": actual_sha}
            return {"ok": True, "model_id": model_id, "sha256": actual_sha, "runtime": "python_stdlib"}
        raise ValueError(f"Runtime backend for format '{fmt}' is not installed in this worker.")

    def infer(self, header: dict[str, Any], payload: bytes) -> tuple[dict[str, Any], bytes]:
        model_id = str(header.get("model_id", ""))
        entry = self.models.get(model_id)
        if entry is None:
            raise ValueError(f"Model not loaded: {model_id}")
        descs = header.get("tensors")
        if not isinstance(descs, list) or not descs:
            raise ValueError("infer requires non-empty tensors descriptors.")
        inputs = unpack_tensors(descs, payload)

        t0 = time.perf_counter()
        if entry["format"] == "json_linear":
            out_tensor = run_json_linear(entry["data"], inputs[0])
            runtime = "python_stdlib"
            device = "CPU.0"
        else:
            raise ValueError(f"Unsupported loaded format: {entry['format']}")
        latency_ms = (time.perf_counter() - t0) * 1000.0

        out_descs, out_payload = pack_tensors([out_tensor])
        reply_header = {
            "ok": True,
            "model_id": model_id,
            "runtime": runtime,
            "device": device,
            "latency_ms": round(latency_ms, 4),
            "tensors": out_descs,
            "provenance": "measured",
            "metrics": {"input_count": len(inputs)},
        }
        return reply_header, out_payload

    def unload_model(self, model_id: str) -> dict[str, Any]:
        existed = self.models.pop(model_id, None) is not None
        return {"ok": True, "model_id": model_id, "unloaded": existed}


def serve(host: str, port: int, auth_token: str) -> None:
    codec = FrameCodec()
    store = ModelStore()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((host, port))
        server.listen(16)
        actual_port = server.getsockname()[1]
        print(f"READY {host}:{actual_port}", flush=True)

        running = True
        while running:
            conn, _ = server.accept()
            with conn:
                conn.settimeout(10.0)
                buf = bytearray()
                try:
                    while True:
                        chunk = conn.recv(65536)
                        if not chunk:
                            break
                        buf.extend(chunk)
                        frames = codec.drain(buf)
                        if not frames:
                            continue
                        req = frames[0]
                        token = str(req.header.get("token", ""))
                        if not hmac.compare_digest(token, auth_token):
                            conn.sendall(codec.encode(Frame({"error": "unauthorized"})))
                            break
                        op = req.header.get("op")
                        try:
                            if op == "ping":
                                conn.sendall(codec.encode(Frame({"ok": True, "pong": True, "os_env": detect_os_env()})))
                            elif op == "runtimes":
                                conn.sendall(codec.encode(Frame(probe_runtimes())))
                            elif op == "load_model":
                                conn.sendall(codec.encode(Frame(store.load_model(req.header))))
                            elif op == "infer":
                                rep_header, rep_payload = store.infer(req.header, req.payload)
                                conn.sendall(codec.encode(Frame(rep_header, rep_payload)))
                            elif op == "unload_model":
                                conn.sendall(codec.encode(Frame(store.unload_model(str(req.header.get("model_id", ""))))))
                            elif op == "shutdown":
                                conn.sendall(codec.encode(Frame({"ok": True, "stopping": True})))
                                running = False
                            else:
                                conn.sendall(codec.encode(Frame({"error": f"unknown op: {op}"})))
                        except Exception as exc:
                            conn.sendall(codec.encode(Frame({"error": str(exc)})))
                        break
                except (OSError, ValueError):
                    pass


def run_selftest() -> dict[str, Any]:
    model = {
        "layers": [
            {"weights": [[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]], "bias": [0.0, 0.0, 0.5], "activation": "relu"},
            {"weights": [[1.0, -1.0, 0.5], [-1.0, 1.0, 0.5]], "bias": [0.0, 0.0], "activation": "softmax"},
        ]
    }
    inp = {"name": "input", "dtype": "f32", "shape": [1, 2], "bytes": struct.pack("<2f", 2.0, 0.0)}
    out = run_json_linear(model, inp)
    vals = list(struct.unpack("<2f", out["bytes"]))
    passed = abs(sum(vals) - 1.0) < 1e-5 and vals[0] > vals[1]
    return {
        "mode": "selftest",
        "passed": passed,
        "output": [round(v, 6) for v in vals],
        "provenance": "simulated",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-dependency RM01 ML inference worker for rigmesh-ml.")
    parser.add_argument("--probe-runtimes", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args(argv)

    if args.probe_runtimes:
        print(json.dumps(probe_runtimes()))
        return 0
    if args.selftest:
        res = run_selftest()
        print(json.dumps(res))
        return 0 if res["passed"] else 1
    if args.serve:
        token = os.environ.get("RIGMESH_ML_WORKER_TOKEN", "")
        if not token:
            print("RIGMESH_ML_WORKER_TOKEN is required.", file=sys.stderr)
            return 2
        serve(args.host, args.port, token)
        return 0

    parser.print_usage(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
