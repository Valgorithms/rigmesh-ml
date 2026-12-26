# rigmesh-ml

OS-agnostic distributed ML model registry, SHA-256 verification, binary `RM01` tensor transport, pure-PHP reference inference, and pluggable Python/OpenVINO/ONNX loopback worker orchestration for **rigmesh** (PHP 8.6 + zero-dependency Python 3 worker).

## Components

- **`Policy\MlPolicy`**: Default-closed policy enforcing optional root-directory confinement (`rigmesh-storage`'s `PathConfinement`), mandatory SHA-256 verification (`requireSha256Verification = true`), unsafe pickle refusal (`allowUntrustedPickleFormats = false`), tensor-byte/batch/timeout caps, and runtime allowlisting.
- **`Model\`**: `ModelFormat`, `ModelDescriptor` (`rigmesh.ml.model.v1`), and `ModelRegistry` with atomic manifest persistence and SHA-256/size verification.
- **`Tensor\`**: `TensorDType`, `TensorBuffer` (little-endian `f32`/`f16`/`i32`/`i64`/`u8` with strict byte-length invariants), and `TensorWireCodec` (binary `RM01` payload packing/unpacking without leaking raw bytes in metadata).
- **`Runtime\`**: `RuntimeCapabilityReport` (`rigmesh.ml.runtimes.v1`), `DeviceSelector` (`npu` > `dgpu` > `igpu` > `cpu` priority + fallback), `InferenceRequest`/`InferenceResult`, `InferenceBackendInterface`, `PhpLinearBackend` (zero-dep `json_linear` reference engine), and `LoopbackMlWorkerClient` (non-blocking ReactPHP loopback TCP `RM01` client).
- **`Process\ProcessCapture`**: Cross-OS shell-free command execution using temporary stdout/stderr files to avoid blocking anonymous pipes on Windows.
- **`Job\MlJobRunner`**: `rigmesh-jobs` runner executing:
  - `ml.runtimes`
  - `ml.models.list`
  - `ml.model.verify`
  - `ml.infer`
  - `ml.benchmark`
- **`python/rigmesh_ml_worker.py`**: Zero-dependency Python 3 stdlib worker with byte-exact `RM01` framing, graceful optional detection of `openvino`, `onnxruntime`, and `torch`, `--probe-runtimes`, `--selftest`, and token-authenticated loopback `--serve`.

## Security & Privacy Defaults

- **Default-closed model loading:** SHA-256 verification is enabled by default, symlinked model paths are refused, and `ModelFormat::PyTorchPickle` is denied unless `MlPolicy::$allowUntrustedPickleFormats` is explicitly enabled.
- **No secret argv tokens:** Worker auth tokens are passed via `RIGMESH_ML_WORKER_TOKEN` environment variable and compared with `hmac.compare_digest`.
- **Sanitized metadata:** `MlPolicy::toSanitizedArray()`, `TensorBuffer::toMetadataArray()`, and `InferenceResult::toSanitizedArray()` redact root paths and never emit raw tensor payloads.

## Honest Provenance

- Offline PHPUnit tests, Python RM01 interop, `json_linear` numerical parity (`PhpLinearBackend` vs Python stdlib), policy enforcement, and loopback TCP tests are `measured` (synthetic weights labeled `simulated`).
- Physical GPU/NPU execution (OpenVINO NPU/iGPU/dGPU, ONNX Runtime CUDA/DirectML, PyTorch GPU) and real-world domain models remain `untested` until run on hardware with installed runtimes and verified weights.
- WSL2 runs must always be labeled `wsl2`, never native Linux.

## Verification

```bash
composer install --no-interaction
composer test
python3 -m unittest discover -s python -v
```

On Windows, invoke `py -3 -m unittest discover -s python -v`.

## License

MIT — see [LICENSE](LICENSE).
