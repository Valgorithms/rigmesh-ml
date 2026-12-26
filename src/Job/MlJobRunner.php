<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Job;

use InvalidArgumentException;
use React\Promise\PromiseInterface;
use RuntimeException;
use Throwable;
use Valgorithms\Rigmesh\Jobs\JobExecutionContext;
use Valgorithms\Rigmesh\Jobs\JobRunnerInterface;
use Valgorithms\Rigmesh\Jobs\RunnerRegistry;
use Valgorithms\Rigmesh\Ml\Model\ModelFormat;
use Valgorithms\Rigmesh\Ml\Model\ModelRegistry;
use Valgorithms\Rigmesh\Ml\Policy\MlPolicy;
use Valgorithms\Rigmesh\Ml\Runtime\InferenceBackendInterface;
use Valgorithms\Rigmesh\Ml\Runtime\InferenceRequest;
use Valgorithms\Rigmesh\Ml\Runtime\InferenceResult;
use Valgorithms\Rigmesh\Ml\Runtime\LoopbackMlWorkerClient;
use Valgorithms\Rigmesh\Ml\Runtime\PhpLinearBackend;
use Valgorithms\Rigmesh\Ml\Tensor\TensorBuffer;
use Valgorithms\Rigmesh\Ml\Tensor\TensorDType;

use function React\Promise\reject;
use function React\Promise\resolve;

/**
 * `rigmesh-jobs` runner executing `ml.*` workloads under MlPolicy confinement.
 */
final class MlJobRunner implements JobRunnerInterface
{
    /** @var list<string> */
    public const array WORKLOADS = [
        'ml.runtimes',
        'ml.models.list',
        'ml.model.verify',
        'ml.infer',
        'ml.benchmark',
    ];

    private const int MAX_OUTPUT_PREVIEW_FLOATS = 32;

    private readonly InferenceBackendInterface $backend;
    private readonly PhpLinearBackend $referenceBackend;

    public function __construct(
        private readonly ModelRegistry $models,
        private readonly MlPolicy $policy,
        ?InferenceBackendInterface $backend = null,
    ) {
        $this->referenceBackend = new PhpLinearBackend();
        $this->backend = $backend ?? $this->referenceBackend;
    }

    public static function registerAll(
        RunnerRegistry $registry,
        ModelRegistry $models,
        MlPolicy $policy,
        ?InferenceBackendInterface $backend = null,
    ): self {
        $runner = new self($models, $policy, $backend);
        foreach (self::WORKLOADS as $workloadId) {
            $registry->register($workloadId, $runner);
        }

        return $runner;
    }

    public function execute(JobExecutionContext $context): PromiseInterface
    {
        try {
            return match ($context->workloadId) {
                'ml.runtimes' => $this->runRuntimes($context),
                'ml.models.list' => $this->runModelsList($context),
                'ml.model.verify' => $this->runModelVerify($context),
                'ml.infer' => $this->runInfer($context),
                'ml.benchmark' => $this->runBenchmark($context),
                default => throw new InvalidArgumentException("Unsupported ML workload: '{$context->workloadId}'."),
            };
        } catch (Throwable $e) {
            return reject($e);
        }
    }

    /**
     * @return PromiseInterface<array<string, mixed>>
     */
    private function runRuntimes(JobExecutionContext $context): PromiseInterface
    {
        $report = LoopbackMlWorkerClient::probeHostRuntimes();
        $data = $report->toArray();
        $context->attachArtifact(['kind' => 'ml_runtimes', ...$data]);

        return resolve($data);
    }

    /**
     * @return PromiseInterface<array<string, mixed>>
     */
    private function runModelsList(JobExecutionContext $context): PromiseInterface
    {
        $data = [
            'count' => count($this->models->list()),
            'models' => $this->models->listArrays(),
        ];
        $context->attachArtifact(['kind' => 'ml_models_list', ...$data]);

        return resolve($data);
    }

    /**
     * @return PromiseInterface<array<string, mixed>>
     */
    private function runModelVerify(JobExecutionContext $context): PromiseInterface
    {
        $modelId = self::requireString($context->params, 'model_id');
        $info = $this->models->verifyModelFile($modelId, $this->policy);
        unset($info['resolved_path']);
        $context->attachArtifact(['kind' => 'ml_model_verify', ...$info]);

        return resolve($info);
    }

    /**
     * @return PromiseInterface<array<string, mixed>>
     */
    private function runInfer(JobExecutionContext $context): PromiseInterface
    {
        $p = $context->params;
        $modelId = self::requireString($p, 'model_id');
        $model = $this->models->get($modelId);
        if ($model === null) {
            throw new RuntimeException("Unknown model ID: '{$modelId}'.");
        }

        $verified = $this->models->verifyModelFile($modelId, $this->policy);
        $inputs = self::parseInputs($p['inputs'] ?? null);
        $preferredRuntime = isset($p['preferred_runtime']) && is_string($p['preferred_runtime']) ? $p['preferred_runtime'] : null;
        $preferredDevice = isset($p['preferred_device']) && is_string($p['preferred_device']) ? $p['preferred_device'] : null;
        /** @var array<string, mixed> $options */
        $options = isset($p['options']) && is_array($p['options']) ? $p['options'] : [];

        $req = new InferenceRequest($modelId, $inputs, $preferredRuntime, $preferredDevice, $options);

        return $this->backend->infer($model, $verified['resolved_path'], $req, $this->policy)
            ->then(static function (InferenceResult $result) use ($context): array {
                $data = $result->toSanitizedArray();
                if ($result->outputs !== [] && $result->outputs[0]->dtype === TensorDType::Float32) {
                    $count = $result->outputs[0]->elementCount();
                    if ($count > 0 && $count <= self::MAX_OUTPUT_PREVIEW_FLOATS) {
                        $data['output_preview'] = $result->outputs[0]->toFloat32Array();
                    }
                }
                $context->attachArtifact(['kind' => 'ml_infer', ...$data]);
                $context->log("Inference completed for '{$result->modelId}' on {$result->runtime}/{$result->device} ({$data['latency_ms']} ms).");

                return $data;
            });
    }

    /**
     * @return PromiseInterface<array<string, mixed>>
     */
    private function runBenchmark(JobExecutionContext $context): PromiseInterface
    {
        $p = $context->params;
        $modelId = self::requireString($p, 'model_id');
        $iterations = isset($p['iterations']) ? max(1, min(200, (int) $p['iterations'])) : 10;
        $model = $this->models->get($modelId);
        if ($model === null) {
            throw new RuntimeException("Unknown model ID: '{$modelId}'.");
        }

        $verified = $this->models->verifyModelFile($modelId, $this->policy);
        $inputs = self::parseInputs($p['inputs'] ?? null);
        $req = new InferenceRequest($modelId, $inputs);

        $samples = [];
        $chain = resolve(null);
        $lastResult = null;

        for ($i = 0; $i < $iterations; $i++) {
            $chain = $chain->then(function () use ($model, $verified, $req, &$samples, &$lastResult): PromiseInterface {
                $t0 = hrtime(true);

                return $this->backend->infer($model, $verified['resolved_path'], $req, $this->policy)
                    ->then(static function (InferenceResult $r) use ($t0, &$samples, &$lastResult): void {
                        $samples[] = (hrtime(true) - $t0) / 1_000_000.0;
                        $lastResult = $r;
                    });
            });
        }

        return $chain->then(function () use ($model, $verified, $req, $samples, &$lastResult, $context, $iterations): PromiseInterface {
            sort($samples, SORT_NUMERIC);
            $stats = [
                'model_id' => $model->id,
                'runtime' => $lastResult instanceof InferenceResult ? $lastResult->runtime : $this->backend->id(),
                'device' => $lastResult instanceof InferenceResult ? $lastResult->device : 'CPU.0',
                'iterations' => $iterations,
                'mean_ms' => round(array_sum($samples) / max(1, count($samples)), 4),
                'p50_ms' => round(self::percentile($samples, 0.50), 4),
                'p95_ms' => round(self::percentile($samples, 0.95), 4),
                'p99_ms' => round(self::percentile($samples, 0.99), 4),
                'provenance' => 'measured',
                'max_abs_error_vs_ref' => null,
            ];

            if ($model->format === ModelFormat::JsonLinear && $lastResult instanceof InferenceResult && $lastResult->outputs !== []) {
                return $this->referenceBackend->infer($model, $verified['resolved_path'], $req, $this->policy)
                    ->then(static function (InferenceResult $ref) use ($lastResult, $stats, $context): array {
                        if ($ref->outputs !== []) {
                            $a = $lastResult->outputs[0]->toFloat32Array();
                            $b = $ref->outputs[0]->toFloat32Array();
                            $maxErr = 0.0;
                            $n = min(count($a), count($b));
                            for ($j = 0; $j < $n; $j++) {
                                $diff = abs($a[$j] - $b[$j]);
                                if ($diff > $maxErr) {
                                    $maxErr = $diff;
                                }
                            }
                            $stats['max_abs_error_vs_ref'] = round($maxErr, 8);
                        }
                        $context->attachArtifact(['kind' => 'ml_benchmark', ...$stats]);

                        return $stats;
                    });
            }

            $context->attachArtifact(['kind' => 'ml_benchmark', ...$stats]);

            return resolve($stats);
        });
    }

    /**
     * @return list<TensorBuffer>
     */
    private static function parseInputs(mixed $rawInputs): array
    {
        if (!is_array($rawInputs) || $rawInputs === []) {
            throw new InvalidArgumentException('inputs must be a non-empty list of tensor objects.');
        }

        $out = [];
        foreach ($rawInputs as $item) {
            if (!is_array($item)) {
                throw new InvalidArgumentException('Each input tensor entry must be an object/array.');
            }
            $name = isset($item['name']) && is_string($item['name']) ? $item['name'] : 'input';
            $shapeRaw = $item['shape'] ?? null;
            if (!is_array($shapeRaw) || $shapeRaw === []) {
                throw new InvalidArgumentException("Input tensor '{$name}' requires non-empty shape.");
            }
            $shape = array_values(array_map('intval', $shapeRaw));

            if (isset($item['bytes_b64']) && is_string($item['bytes_b64'])) {
                $dtypeRaw = isset($item['dtype']) && is_string($item['dtype']) ? $item['dtype'] : 'f32';
                $dtype = TensorDType::tryFrom($dtypeRaw);
                if ($dtype === null) {
                    throw new InvalidArgumentException("Unsupported tensor dtype: '{$dtypeRaw}'.");
                }
                $bytes = base64_decode($item['bytes_b64'], true);
                if ($bytes === false) {
                    throw new InvalidArgumentException("Invalid base64 payload for tensor '{$name}'.");
                }
                $out[] = new TensorBuffer($name, $dtype, $shape, $bytes);
            } elseif (isset($item['values']) && is_array($item['values'])) {
                $out[] = TensorBuffer::fromFloat32Array($name, array_values($item['values']), $shape);
            } else {
                throw new InvalidArgumentException("Input tensor '{$name}' requires either 'values' or 'bytes_b64'.");
            }
        }

        return $out;
    }

    /**
     * @param list<float> $sorted
     */
    private static function percentile(array $sorted, float $q): float
    {
        if ($sorted === []) {
            return 0.0;
        }
        $idx = min(count($sorted) - 1, max(0, (int) floor((count($sorted) - 1) * $q)));

        return $sorted[$idx];
    }

    /**
     * @param array<string, mixed> $params
     */
    private static function requireString(array $params, string $key): string
    {
        $val = $params[$key] ?? null;
        if (!is_string($val) || trim($val) === '' || str_contains($val, "\0")) {
            throw new RuntimeException("Missing or invalid parameter '{$key}'.");
        }

        return $val;
    }
}
