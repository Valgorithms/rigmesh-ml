<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Policy;

use InvalidArgumentException;
use RuntimeException;
use Valgorithms\Rigmesh\Ml\Model\ModelDescriptor;
use Valgorithms\Rigmesh\Protocol\Privacy\PrivacySanitizer;
use Valgorithms\Rigmesh\Storage\PathConfinement;

/**
 * Default-closed security and resource policy for ML model loading and inference.
 *
 * SHA-256 verification is required by default, symlinked paths are refused, and
 * unsafe pickle formats (e.g., PyTorchPickle) are denied unless explicitly opted in.
 */
final readonly class MlPolicy
{
    /**
     * @param list<string> $allowedRuntimes Empty means all supported runtimes allowed
     */
    public function __construct(
        public ?string $modelRootDir = null,
        public bool $allowRemoteInference = false,
        public bool $requireSha256Verification = true,
        public bool $allowUntrustedPickleFormats = false,
        public int $maxTensorBytes = 67_108_864,
        public int $maxBatchSize = 64,
        public float $maxInferenceTimeoutSeconds = 60.0,
        public array $allowedRuntimes = [],
    ) {
        if ($this->modelRootDir !== null) {
            if ($this->modelRootDir === '' || str_contains($this->modelRootDir, "\0")) {
                throw new InvalidArgumentException('modelRootDir must be null or a non-empty path without NUL bytes.');
            }
            if (is_link($this->modelRootDir)) {
                throw new RuntimeException('Refusing symlinked ML model root directory.');
            }
        }
        if ($this->maxTensorBytes < 1) {
            throw new InvalidArgumentException('maxTensorBytes must be >= 1.');
        }
        if ($this->maxBatchSize < 1) {
            throw new InvalidArgumentException('maxBatchSize must be >= 1.');
        }
        if (!is_finite($this->maxInferenceTimeoutSeconds) || $this->maxInferenceTimeoutSeconds <= 0.0) {
            throw new InvalidArgumentException('maxInferenceTimeoutSeconds must be positive and finite.');
        }
    }

    public static function default(): self
    {
        return new self();
    }

    public static function jailed(string $modelRootDir, bool $allowUntrustedPickleFormats = false): self
    {
        return new self(
            modelRootDir: $modelRootDir,
            allowUntrustedPickleFormats: $allowUntrustedPickleFormats,
        );
    }

    public function resolveModelPath(string $path, bool $mustExist = true): string
    {
        if ($this->modelRootDir !== null) {
            return PathConfinement::resolveWithinRoot($this->modelRootDir, $path, $mustExist);
        }

        if ($path === '' || trim($path) === '') {
            throw new InvalidArgumentException('Model path must not be empty.');
        }
        if (str_contains($path, "\0") || preg_match('/[\x01-\x1F\x7F]/', $path) === 1) {
            throw new InvalidArgumentException('Model path contains disallowed control characters.');
        }
        foreach (explode('/', str_replace('\\', '/', $path)) as $segment) {
            if ($segment === '..') {
                throw new InvalidArgumentException('Model path must not contain parent traversal segments (..).');
            }
        }
        if (is_link($path)) {
            throw new RuntimeException('Refusing symlinked model path in MlPolicy.');
        }
        if ($mustExist && !is_file($path)) {
            throw new RuntimeException('Model file does not exist.');
        }

        return $path;
    }

    public function assertModelAllowed(ModelDescriptor $model): void
    {
        if ($model->format->isUnsafePickle() && !$this->allowUntrustedPickleFormats) {
            throw new RuntimeException(
                "Unsafe pickle model format '{$model->format->value}' is denied by default MlPolicy (set allowUntrustedPickleFormats=true to opt in).",
            );
        }
    }

    public function assertRuntimeAllowed(string $runtime): void
    {
        if ($this->allowedRuntimes !== [] && !in_array($runtime, $this->allowedRuntimes, true)) {
            throw new RuntimeException("ML runtime '{$runtime}' is not allowlisted by MlPolicy.");
        }
    }

    public function assertTensorBytesAllowed(int $bytes): void
    {
        if ($bytes < 0 || $bytes > $this->maxTensorBytes) {
            throw new RuntimeException("Tensor payload ({$bytes} bytes) exceeds policy limit ({$this->maxTensorBytes} bytes).");
        }
    }

    public function assertBatchSizeAllowed(int $batchSize): void
    {
        if ($batchSize < 1 || $batchSize > $this->maxBatchSize) {
            throw new RuntimeException("Batch size {$batchSize} exceeds policy limit ({$this->maxBatchSize}).");
        }
    }

    /**
     * @return array<string, mixed>
     */
    public function toSanitizedArray(): array
    {
        return [
            'jailed' => $this->modelRootDir !== null,
            'model_root_dir' => $this->modelRootDir !== null ? PrivacySanitizer::REDACTED : null,
            'allow_remote_inference' => $this->allowRemoteInference,
            'require_sha256_verification' => $this->requireSha256Verification,
            'allow_untrusted_pickle_formats' => $this->allowUntrustedPickleFormats,
            'max_tensor_bytes' => $this->maxTensorBytes,
            'max_batch_size' => $this->maxBatchSize,
            'max_inference_timeout_seconds' => $this->maxInferenceTimeoutSeconds,
            'allowed_runtimes' => $this->allowedRuntimes,
        ];
    }
}
