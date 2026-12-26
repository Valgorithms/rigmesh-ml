<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Runtime;

use InvalidArgumentException;
use JsonException;
use React\Promise\PromiseInterface;
use RuntimeException;
use Throwable;
use Valgorithms\Rigmesh\Ml\Model\ModelDescriptor;
use Valgorithms\Rigmesh\Ml\Model\ModelFormat;
use Valgorithms\Rigmesh\Ml\Policy\MlPolicy;
use Valgorithms\Rigmesh\Ml\Tensor\TensorBuffer;

use function React\Promise\reject;
use function React\Promise\resolve;

/**
 * Zero-dependency pure-PHP dense MLP reference backend for `ModelFormat::JsonLinear`.
 * Evaluates 1- or 2-layer dense layers (`none`, `relu`, `sigmoid`, `softmax`) and
 * provides numerical accuracy parity checks against Python workers.
 */
final class PhpLinearBackend implements InferenceBackendInterface
{
    public const string ID = 'php_cpu';

    public function id(): string
    {
        return self::ID;
    }

    public function infer(
        ModelDescriptor $model,
        string $resolvedModelPath,
        InferenceRequest $request,
        MlPolicy $policy,
    ): PromiseInterface {
        try {
            $policy->assertModelAllowed($model);
            $policy->assertRuntimeAllowed(self::ID);

            if ($model->format !== ModelFormat::JsonLinear) {
                throw new RuntimeException("PhpLinearBackend only supports json_linear models, got '{$model->format->value}'.");
            }
            if ($request->inputs === []) {
                throw new InvalidArgumentException('InferenceRequest requires at least one input tensor.');
            }

            $input = $request->inputs[0];
            $policy->assertTensorBytesAllowed($input->byteLength());

            $shape = $input->shape;
            if (count($shape) === 1) {
                $batchSize = 1;
                $inDim = $shape[0];
            } elseif (count($shape) === 2) {
                $batchSize = $shape[0];
                $inDim = $shape[1];
            } else {
                throw new InvalidArgumentException('PhpLinearBackend expects rank-1 or rank-2 f32 input tensor.');
            }

            $policy->assertBatchSizeAllowed($batchSize);
            $flatInput = $input->toFloat32Array();
            $layers = self::loadLayers($resolvedModelPath);

            $t0 = hrtime(true);
            $outValues = [];
            $outDim = $inDim;

            for ($b = 0; $b < $batchSize; $b++) {
                $vec = array_slice($flatInput, $b * $inDim, $inDim);
                foreach ($layers as $layer) {
                    $vec = self::applyLayer($vec, $layer);
                }
                $outDim = count($vec);
                array_push($outValues, ...$vec);
            }

            $latencyMs = (hrtime(true) - $t0) / 1_000_000.0;
            $outTensor = TensorBuffer::fromFloat32Array('output', $outValues, [$batchSize, $outDim]);

            return resolve(new InferenceResult(
                modelId: $model->id,
                runtime: self::ID,
                device: 'CPU.0',
                outputs: [$outTensor],
                latencyMs: $latencyMs,
                provenance: $model->provenance,
                metrics: ['layers' => count($layers), 'batch_size' => $batchSize],
            ));
        } catch (Throwable $e) {
            return reject($e);
        }
    }

    /**
     * @return list<array{weights: list<list<float>>, bias: list<float>, activation: string}>
     */
    private static function loadLayers(string $path): array
    {
        if (is_link($path) || !is_file($path)) {
            throw new RuntimeException('Model file does not exist or is a symlink.');
        }
        try {
            $decoded = json_decode((string) file_get_contents($path), true, 64, JSON_THROW_ON_ERROR);
        } catch (JsonException $e) {
            throw new RuntimeException('Invalid json_linear model JSON: ' . $e->getMessage(), 0, $e);
        }

        if (!is_array($decoded) || !isset($decoded['layers']) || !is_array($decoded['layers']) || $decoded['layers'] === []) {
            throw new RuntimeException('json_linear model must contain a non-empty layers array.');
        }

        $layers = [];
        foreach ($decoded['layers'] as $raw) {
            if (!is_array($raw) || !isset($raw['weights'], $raw['bias']) || !is_array($raw['weights']) || !is_array($raw['bias'])) {
                throw new RuntimeException('Each json_linear layer requires weights and bias arrays.');
            }
            $activation = isset($raw['activation']) && is_string($raw['activation']) ? strtolower($raw['activation']) : 'none';
            if (!in_array($activation, ['none', 'relu', 'sigmoid', 'softmax'], true)) {
                throw new RuntimeException("Unsupported layer activation: '{$activation}'.");
            }
            /** @var list<list<float>> $weights */
            $weights = [];
            foreach ($raw['weights'] as $row) {
                if (!is_array($row)) {
                    throw new RuntimeException('Layer weight rows must be arrays.');
                }
                $weights[] = array_values(array_map('floatval', $row));
            }
            $bias = array_values(array_map('floatval', $raw['bias']));
            $layers[] = [
                'weights' => $weights,
                'bias' => $bias,
                'activation' => $activation,
            ];
        }

        return $layers;
    }

    /**
     * @param list<float> $input
     * @param array{weights: list<list<float>>, bias: list<float>, activation: string} $layer
     * @return list<float>
     */
    private static function applyLayer(array $input, array $layer): array
    {
        $weights = $layer['weights'];
        $bias = $layer['bias'];
        $outDim = count($weights);
        $inDim = count($input);

        if ($outDim === 0 || count($bias) !== $outDim) {
            throw new RuntimeException('Layer bias length must match output dimension.');
        }

        $out = [];
        for ($o = 0; $o < $outDim; $o++) {
            $row = $weights[$o];
            if (count($row) !== $inDim) {
                throw new RuntimeException("Weight row {$o} dimension mismatch (expected {$inDim}, got " . count($row) . ').');
            }
            $sum = $bias[$o];
            for ($i = 0; $i < $inDim; $i++) {
                $sum += $row[$i] * $input[$i];
            }
            $out[] = $sum;
        }

        return match ($layer['activation']) {
            'relu' => array_map(static fn (float $v): float => $v > 0.0 ? $v : 0.0, $out),
            'sigmoid' => array_map(static fn (float $v): float => 1.0 / (1.0 + exp(-$v)), $out),
            'softmax' => self::softmax($out),
            default => $out,
        };
    }

    /**
     * @param list<float> $logits
     * @return list<float>
     */
    private static function softmax(array $logits): array
    {
        if ($logits === []) {
            return [];
        }
        $max = max($logits);
        $exps = array_map(static fn (float $v): float => exp($v - $max), $logits);
        $sum = array_sum($exps);
        if ($sum <= 0.0) {
            return array_fill(0, count($logits), 1.0 / count($logits));
        }

        return array_map(static fn (float $e): float => $e / $sum, $exps);
    }
}
