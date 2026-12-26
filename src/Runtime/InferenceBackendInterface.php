<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Runtime;

use React\Promise\PromiseInterface;
use Valgorithms\Rigmesh\Ml\Model\ModelDescriptor;
use Valgorithms\Rigmesh\Ml\Policy\MlPolicy;

interface InferenceBackendInterface
{
    public function id(): string;

    /**
     * @return PromiseInterface<InferenceResult>
     */
    public function infer(
        ModelDescriptor $model,
        string $resolvedModelPath,
        InferenceRequest $request,
        MlPolicy $policy,
    ): PromiseInterface;
}
