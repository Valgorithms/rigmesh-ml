<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Runtime;

use InvalidArgumentException;
use JsonException;
use React\EventLoop\Loop;
use React\EventLoop\LoopInterface;
use React\Promise\Deferred;
use React\Promise\PromiseInterface;
use React\Socket\ConnectionInterface;
use React\Socket\Connector;
use React\Socket\ConnectorInterface;
use RuntimeException;
use Throwable;
use Valgorithms\Rigmesh\Ml\Model\ModelDescriptor;
use Valgorithms\Rigmesh\Ml\Policy\MlPolicy;
use Valgorithms\Rigmesh\Ml\Process\ProcessCapture;
use Valgorithms\Rigmesh\Ml\Tensor\TensorWireCodec;
use Valgorithms\Rigmesh\Protocol\Framing\Frame;
use Valgorithms\Rigmesh\Protocol\Framing\FrameCodec;

use function React\Promise\reject;

/**
 * Non-blocking ReactPHP loopback TCP (127.0.0.1) RM01 client for Python ML workers.
 * Avoids blocking anonymous pipes on Windows while sharing exact binary tensor framing.
 */
final class LoopbackMlWorkerClient implements InferenceBackendInterface
{
    public const string ID = 'python_rm01';

    private readonly LoopInterface $loop;
    private readonly ConnectorInterface $connector;
    private readonly FrameCodec $codec;

    public function __construct(
        private readonly string $uri,
        private readonly string $authToken,
        private readonly float $timeoutSeconds = 10.0,
        int $maxTensorBytes = 67_108_864,
        ?LoopInterface $loop = null,
        ?ConnectorInterface $connector = null,
    ) {
        if ($this->uri === '' || $this->authToken === '') {
            throw new InvalidArgumentException('uri and authToken must not be empty.');
        }
        $this->loop = $loop ?? Loop::get();
        $this->connector = $connector ?? new Connector(['dns' => false, 'timeout' => $this->timeoutSeconds], $this->loop);
        $this->codec = new FrameCodec(maxPayloadBytes: $maxTensorBytes);
    }

    public function id(): string
    {
        return self::ID;
    }

    /**
     * @return PromiseInterface<array<string, mixed>>
     */
    public function ping(): PromiseInterface
    {
        return $this->request(['op' => 'ping'])->then(static fn (Frame $f): array => $f->header);
    }

    /**
     * @return PromiseInterface<RuntimeCapabilityReport>
     */
    public function runtimes(): PromiseInterface
    {
        return $this->request(['op' => 'runtimes'])->then(
            static fn (Frame $f): RuntimeCapabilityReport => RuntimeCapabilityReport::fromArray($f->header),
        );
    }

    /**
     * @return PromiseInterface<array<string, mixed>>
     */
    public function loadModel(ModelDescriptor $model, string $resolvedModelPath): PromiseInterface
    {
        return $this->request([
            'op' => 'load_model',
            'model_id' => $model->id,
            'format' => $model->format->value,
            'path' => $resolvedModelPath,
            'sha256' => $model->sha256,
        ])->then(static fn (Frame $f): array => $f->header);
    }

    /**
     * @return PromiseInterface<array<string, mixed>>
     */
    public function unloadModel(string $modelId): PromiseInterface
    {
        return $this->request([
            'op' => 'unload_model',
            'model_id' => $modelId,
        ])->then(static fn (Frame $f): array => $f->header);
    }

    /**
     * @return PromiseInterface<array<string, mixed>>
     */
    public function shutdown(): PromiseInterface
    {
        return $this->request(['op' => 'shutdown'])->then(static fn (Frame $f): array => $f->header);
    }

    public function infer(
        ModelDescriptor $model,
        string $resolvedModelPath,
        InferenceRequest $request,
        MlPolicy $policy,
    ): PromiseInterface {
        try {
            $policy->assertModelAllowed($model);
            $packed = TensorWireCodec::pack($request->inputs, $policy);
        } catch (Throwable $e) {
            return reject($e);
        }

        return $this->request(
            [
                'op' => 'infer',
                'model_id' => $model->id,
                'runtime' => $request->preferredRuntime,
                'device' => $request->preferredDevice,
                'tensors' => $packed['descriptors'],
                'options' => $request->options,
            ],
            $packed['payload'],
        )->then(static function (Frame $reply) use ($model, $policy): InferenceResult {
            /** @var list<array<string, mixed>> $outDescs */
            $outDescs = isset($reply->header['tensors']) && is_array($reply->header['tensors'])
                ? array_values($reply->header['tensors'])
                : [];
            $outputs = TensorWireCodec::unpack($outDescs, $reply->payload, $policy);

            return new InferenceResult(
                modelId: $model->id,
                runtime: isset($reply->header['runtime']) && is_string($reply->header['runtime']) ? $reply->header['runtime'] : self::ID,
                device: isset($reply->header['device']) && is_string($reply->header['device']) ? $reply->header['device'] : 'CPU.0',
                outputs: $outputs,
                latencyMs: isset($reply->header['latency_ms']) ? (float) $reply->header['latency_ms'] : 0.0,
                provenance: isset($reply->header['provenance']) && is_string($reply->header['provenance']) ? $reply->header['provenance'] : $model->provenance,
                metrics: isset($reply->header['metrics']) && is_array($reply->header['metrics']) ? $reply->header['metrics'] : [],
            );
        });
    }

    /**
     * @param array<string, mixed> $header
     * @return PromiseInterface<Frame>
     */
    public function request(array $header, string $payload = ''): PromiseInterface
    {
        $deferred = new Deferred();
        $settled = false;

        $timer = $this->loop->addTimer($this->timeoutSeconds, static function () use ($deferred, &$settled): void {
            if (!$settled) {
                $settled = true;
                $deferred->reject(new RuntimeException('Loopback ML worker request timed out.'));
            }
        });

        $this->connector->connect($this->uri)->then(
            function (ConnectionInterface $conn) use ($header, $payload, $deferred, $timer, &$settled): void {
                if ($settled) {
                    $conn->close();

                    return;
                }

                $buffer = '';
                $conn->on('data', function (string $chunk) use ($conn, &$buffer, $deferred, $timer, &$settled): void {
                    if ($settled) {
                        return;
                    }
                    $buffer .= $chunk;
                    try {
                        $frames = $this->codec->drain($buffer);
                    } catch (Throwable $e) {
                        $settled = true;
                        $this->loop->cancelTimer($timer);
                        $conn->close();
                        $deferred->reject($e);

                        return;
                    }

                    if ($frames !== []) {
                        $settled = true;
                        $this->loop->cancelTimer($timer);
                        $conn->close();
                        $reply = $frames[0];
                        if (isset($reply->header['error'])) {
                            $deferred->reject(new RuntimeException((string) $reply->header['error']));

                            return;
                        }
                        $deferred->resolve($reply);
                    }
                });

                $conn->on('error', function (Throwable $e) use ($deferred, $timer, &$settled): void {
                    if (!$settled) {
                        $settled = true;
                        $this->loop->cancelTimer($timer);
                        $deferred->reject($e);
                    }
                });

                $conn->on('close', function () use ($deferred, $timer, &$settled): void {
                    if (!$settled) {
                        $settled = true;
                        $this->loop->cancelTimer($timer);
                        $deferred->reject(new RuntimeException('ML worker closed connection before replying.'));
                    }
                });

                $wire = $this->codec->encode(new Frame(
                    header: [...$header, 'token' => $this->authToken],
                    payload: $payload,
                ));
                $conn->write($wire);
            },
            function (Throwable $e) use ($deferred, $timer, &$settled): void {
                if (!$settled) {
                    $settled = true;
                    $this->loop->cancelTimer($timer);
                    $deferred->reject($e);
                }
            },
        );

        return $deferred->promise();
    }

    /**
     * Resolve a working Python 3 executable without passing `-3` through PHP proc_open
     * (`bypass_shell => true` quotes `"-3"`, which Windows `py.exe` forwards to `python.exe`).
     *
     * @return list<string>
     */
    public static function defaultPythonCommand(): array
    {
        if (PHP_OS_FAMILY !== 'Windows') {
            return ['python3'];
        }

        foreach ([['py'], ['python3'], ['python']] as $candidate) {
            try {
                $res = ProcessCapture::run([...$candidate, '-c', 'import sys; raise SystemExit(0 if sys.version_info[0] >= 3 else 1)']);
                if ($res['exit_code'] === 0) {
                    return $candidate;
                }
            } catch (RuntimeException) {
                continue;
            }
        }

        return ['py'];
    }

    /**
     * Verify that a functional Python 3 interpreter is actually runnable (guards against
     * Windows Store python3.exe stubs and py.exe launchers with no installed runtime).
     *
     * @param list<string>|null $pythonCommand
     */
    public static function isPython3Available(?array $pythonCommand = null): bool
    {
        $cmd = $pythonCommand ?? self::defaultPythonCommand();
        if ($cmd === []) {
            return false;
        }
        try {
            $res = ProcessCapture::run([...$cmd, '-c', 'import sys; raise SystemExit(0 if sys.version_info[0] >= 3 else 1)']);

            return $res['exit_code'] === 0;
        } catch (RuntimeException) {
            return false;
        }
    }

    /**
     * @param list<string>|null $pythonCommand
     * @param (callable(list<string>): array{exit_code: int, stdout: string, stderr: string})|null $executor
     */
    public static function probeHostRuntimes(
        ?array $pythonCommand = null,
        ?string $scriptPath = null,
        ?callable $executor = null,
    ): RuntimeCapabilityReport {
        $cmd = $pythonCommand ?? self::defaultPythonCommand();
        $script = $scriptPath ?? (dirname(__DIR__, 2) . DIRECTORY_SEPARATOR . 'python' . DIRECTORY_SEPARATOR . 'rigmesh_ml_worker.py');
        $run = $executor ?? static fn (array $argv): array => ProcessCapture::run($argv);

        $res = $run([...$cmd, $script, '--probe-runtimes']);
        if (($res['exit_code'] ?? 1) !== 0) {
            return new RuntimeCapabilityReport(
                osEnv: PHP_OS_FAMILY === 'Windows' ? 'windows' : 'unknown',
                pythonAvailable: false,
                pythonVersion: null,
                runtimes: [],
                provenance: 'measured',
            );
        }

        try {
            $decoded = json_decode((string) ($res['stdout'] ?? ''), true, 32, JSON_THROW_ON_ERROR);
        } catch (JsonException $e) {
            throw new RuntimeException('Invalid JSON returned by ML runtime probe: ' . $e->getMessage(), 0, $e);
        }

        if (!is_array($decoded)) {
            throw new RuntimeException('ML runtime probe JSON root must be an object.');
        }

        return RuntimeCapabilityReport::fromArray($decoded);
    }
}
