<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Runtime;

use Valgorithms\Rigmesh\Ml\Tensor\TensorBuffer;
use Valgorithms\Rigmesh\Protocol\Privacy\PrivacySanitizer;

/**
 * Normalized ML inference result (`rigmesh.ml.inference.v1`).
 * Never emits raw binary tensor bytes in `toSanitizedArray()`.
 */
final readonly class InferenceResult
{
    public const string SCHEMA = 'rigmesh.ml.inference.v1';

    /**
     * @param list<TensorBuffer> $outputs
     * @param array<string, mixed> $metrics
     */
    public function __construct(
        public string $modelId,
        public string $runtime,
        public string $device,
        public array $outputs,
        public float $latencyMs,
        public string $provenance = 'measured',
        public array $metrics = [],
    ) {
    }

    /**
     * @return array<string, mixed>
     */
    public function toSanitizedArray(): array
    {
        return PrivacySanitizer::sanitizeArray([
            'schema' => self::SCHEMA,
            'model_id' => $this->modelId,
            'runtime' => $this->runtime,
            'device' => $this->device,
            'outputs' => array_map(static fn (TensorBuffer $t): array => $t->toMetadataArray(), $this->outputs),
            'latency_ms' => round($this->latencyMs, 4),
            'provenance' => $this->provenance,
            'metrics' => $this->metrics,
        ]);
    }
}
