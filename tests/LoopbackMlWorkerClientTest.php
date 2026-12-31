<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Tests;

use PHPUnit\Framework\TestCase;
use React\EventLoop\StreamSelectLoop;
use Throwable;
use Valgorithms\Rigmesh\Ml\Model\ModelDescriptor;
use Valgorithms\Rigmesh\Ml\Model\ModelFormat;
use Valgorithms\Rigmesh\Ml\Policy\MlPolicy;
use Valgorithms\Rigmesh\Ml\Runtime\InferenceRequest;
use Valgorithms\Rigmesh\Ml\Runtime\InferenceResult;
use Valgorithms\Rigmesh\Ml\Runtime\LoopbackMlWorkerClient;
use Valgorithms\Rigmesh\Ml\Runtime\PhpLinearBackend;
use Valgorithms\Rigmesh\Ml\Tensor\TensorBuffer;

final class LoopbackMlWorkerClientTest extends TestCase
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

    public function testLivePhpPythonRm01InferenceMatchesPhpReference(): void
    {
        $dir = sys_get_temp_dir() . DIRECTORY_SEPARATOR . 'rigmesh-ml-rm01-' . bin2hex(random_bytes(5));
        mkdir($dir, 0700, true);
        $this->tempDirs[] = $dir;

        $json = (string) json_encode([
            'layers' => [
                ['weights' => [[1.0, 0.0], [0.0, 1.0], [-0.5, 0.5]], 'bias' => [0.25, -0.25, 0.1], 'activation' => 'relu'],
                ['weights' => [[1.0, -1.0, 0.5], [-1.0, 1.0, 0.25]], 'bias' => [0.0, 0.1], 'activation' => 'softmax'],
            ],
        ], JSON_THROW_ON_ERROR);
        $modelPath = $dir . DIRECTORY_SEPARATOR . 'parity.json';
        file_put_contents($modelPath, $json);
        $model = new ModelDescriptor('parity', '1.0', ModelFormat::JsonLinear, 'parity.json', hash('sha256', $json), strlen($json));

        $token = bin2hex(random_bytes(16));
        $script = dirname(__DIR__) . DIRECTORY_SEPARATOR . 'python' . DIRECTORY_SEPARATOR . 'rigmesh_ml_worker.py';
        $pyCmd = LoopbackMlWorkerClient::defaultPythonCommand();
        if (!LoopbackMlWorkerClient::isPython3Available($pyCmd)) {
            self::markTestSkipped('Python 3 runtime unavailable on this host (untested).');
        }

        $stdoutFile = $dir . DIRECTORY_SEPARATOR . 'worker.out';
        $stderrFile = $dir . DIRECTORY_SEPARATOR . 'worker.err';
        $env = array_merge($_ENV, getenv() ?: [], ['RIGMESH_ML_WORKER_TOKEN' => $token]);

        $pipes = [];
        $proc = proc_open(
            [...$pyCmd, $script, '--serve', '--host', '127.0.0.1', '--port', '0'],
            [
                0 => ['pipe', 'r'],
                1 => ['file', $stdoutFile, 'wb'],
                2 => ['file', $stderrFile, 'wb'],
            ],
            $pipes,
            null,
            $env,
            ['bypass_shell' => true],
        );
        self::assertIsResource($proc);
        if (isset($pipes[0]) && is_resource($pipes[0])) {
            fclose($pipes[0]);
        }

        $loop = new StreamSelectLoop();
        $client = null;

        try {
            $readyUri = '';
            $deadline = microtime(true) + 5.0;
            while (microtime(true) < $deadline) {
                $out = is_file($stdoutFile) ? (string) file_get_contents($stdoutFile) : '';
                if (preg_match('/^READY\s+(127\.0\.0\.1:\d+)\r?$/m', $out, $m) === 1) {
                    $readyUri = $m[1];
                    break;
                }
                usleep(25_000);
            }
            self::assertNotSame('', $readyUri, 'Worker failed to report READY: ' . (is_file($stderrFile) ? (string) file_get_contents($stderrFile) : ''));

            $policy = MlPolicy::jailed($dir);
            $client = new LoopbackMlWorkerClient($readyUri, $token, timeoutSeconds: 5.0, loop: $loop);
            $req = new InferenceRequest('parity', [TensorBuffer::fromFloat32Array('input', [1.2, -0.4, -0.5, 2.1], [2, 2])]);

            $pyResult = null;
            $pong = null;
            $caps = null;
            $unloaded = null;
            $error = null;

            $client->ping()
                ->then(static function (array $p) use (&$pong, $client) {
                    $pong = $p;

                    return $client->runtimes();
                })
                ->then(static function ($r) use (&$caps, $client, $model, $modelPath) {
                    $caps = $r;

                    return $client->loadModel($model, $modelPath);
                })
                ->then(static fn () => $client->infer($model, $modelPath, $req, $policy))
                ->then(static function (InferenceResult $res) use (&$pyResult, $client, $model) {
                    $pyResult = $res;

                    return $client->unloadModel($model->id);
                })
                ->then(static function (array $u) use (&$unloaded, $client) {
                    $unloaded = $u;

                    return $client->shutdown();
                })
                ->then(null, static function (Throwable $e) use (&$error): void {
                    $error = $e;
                })
                ->finally(static fn () => $loop->stop());

            $safety = $loop->addTimer(10.0, static fn () => $loop->stop());
            $loop->run();
            $loop->cancelTimer($safety);

            self::assertNull($error, $error?->getMessage() ?? '');
            self::assertTrue((bool) ($pong['pong'] ?? false));
            self::assertTrue($caps?->supportsRuntime('python_stdlib'));
            self::assertTrue((bool) ($unloaded['unloaded'] ?? false));
            self::assertInstanceOf(InferenceResult::class, $pyResult);

            // Compare numerical parity against pure-PHP reference backend.
            $phpResult = null;
            (new PhpLinearBackend())->infer($model, $modelPath, $req, $policy)->then(static function (InferenceResult $r) use (&$phpResult): void {
                $phpResult = $r;
            });
            self::assertInstanceOf(InferenceResult::class, $phpResult);

            $a = $pyResult->outputs[0]->toFloat32Array();
            $b = $phpResult->outputs[0]->toFloat32Array();
            self::assertCount(count($b), $a);
            $maxErr = 0.0;
            foreach ($a as $i => $val) {
                $maxErr = max($maxErr, abs($val - $b[$i]));
            }
            self::assertLessThan(1e-5, $maxErr);
        } finally {
            $status = proc_get_status($proc);
            if ($status['running']) {
                @proc_terminate($proc);
            }
            proc_close($proc);
        }
    }
}
