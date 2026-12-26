<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Runtime;

use Valgorithms\Rigmesh\Ml\Tensor\TensorBuffer;

/**
 * Immutable ML inference request containing typed binary input tensors.
 */
final readonly class InferenceRequest
{
    /**
     * @param list<TensorBuffer> $inputs
     * @param array<string, mixed> $options
     */
    public function __construct(
        public string $modelId,
        public array $inputs,
        public ?string $preferredRuntime = null,
        public ?string $preferredDevice = null,
        public array $options = [],
    ) {
    }
}
