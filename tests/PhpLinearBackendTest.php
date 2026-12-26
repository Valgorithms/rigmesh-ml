<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Tests;

use PHPUnit\Framework\TestCase;
use RuntimeException;
use Valgorithms\Rigmesh\Ml\Model\ModelDescriptor;
use Valgorithms\Rigmesh\Ml\Model\ModelFormat;
use Valgorithms\Rigmesh\Ml\Policy\MlPolicy;
use Valgorithms\Rigmesh\Ml\Runtime\InferenceRequest;
use Valgorithms\Rigmesh\Ml\Runtime\InferenceResult;
use Valgorithms\Rigmesh\Ml\Runtime\PhpLinearBackend;
use Valgorithms\Rigmesh\Ml\Tensor\TensorBuffer;

final class PhpLinearBackendTest extends TestCase
{
    /** @var list<string> */
    private array $tempDirs = [];

    protected function tearDown(): void
    {
        foreach ($this->tempDirs as $dir) {
            foreach (glob($dir . DIRECTORY_SEPARATOR . '*') ?: [] as $f) {
                @unlink($f);
            }
            @rmdir($dir);
        }
        $this->tempDirs = [];
    }

    public function testEvaluatesTwoLayerReluSoftmaxAndEnforcesBatchCap(): void
    {
        $dir = sys_get_temp_dir() . DIRECTORY_SEPARATOR . 'rigmesh-ml-lin-' . bin2hex(random_bytes(5));
        mkdir($dir, 0700, true);
        $this->tempDirs[] = $dir;

        $json = (string) json_encode([
            'layers' => [
                ['weights' => [[1.0, 0.0], [0.0, 1.0]], 'bias' => [0.5, -0.5], 'activation' => 'relu'],
                ['weights' => [[1.0, -1.0], [-1.0, 1.0]], 'bias' => [0.0, 0.0], 'activation' => 'softmax'],
            ],
        ], JSON_THROW_ON_ERROR);
        $path = $dir . DIRECTORY_SEPARATOR . 'lin.json';
        file_put_contents($path, $json);

        $model = new ModelDescriptor('lin', '1.0', ModelFormat::JsonLinear, 'lin.json', hash('sha256', $json), strlen($json));
        $backend = new PhpLinearBackend();
        $req = new InferenceRequest('lin', [TensorBuffer::fromFloat32Array('input', [2.0, 0.0, 0.0, 3.0], [2, 2])]);

        $result = null;
        $backend->infer($model, $path, $req, MlPolicy::jailed($dir))->then(static function (InferenceResult $r) use (&$result): void {
            $result = $r;
        });

        self::assertInstanceOf(InferenceResult::class, $result);
        self::assertSame([2, 2], $result->outputs[0]->shape);
        $vals = $result->outputs[0]->toFloat32Array();
        self::assertGreaterThan($vals[1], $vals[0]);
        self::assertGreaterThan($vals[2], $vals[3]);
        self::assertEqualsWithDelta(1.0, $vals[0] + $vals[1], 1e-5);
        self::assertEqualsWithDelta(1.0, $vals[2] + $vals[3], 1e-5);

        $error = null;
        $backend->infer($model, $path, $req, new MlPolicy(modelRootDir: $dir, maxBatchSize: 1))->then(
            null,
            static function (\Throwable $e) use (&$error): void {
                $error = $e;
            },
        );
        self::assertInstanceOf(RuntimeException::class, $error);
    }
}
