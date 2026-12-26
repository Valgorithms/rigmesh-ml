<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Ml\Tests;

use PHPUnit\Framework\TestCase;
use React\EventLoop\StreamSelectLoop;
use Valgorithms\Rigmesh\Jobs\JobDispatcher;
use Valgorithms\Rigmesh\Jobs\JobManager;
use Valgorithms\Rigmesh\Jobs\RunnerRegistry;
use Valgorithms\Rigmesh\Ml\Job\MlJobRunner;
use Valgorithms\Rigmesh\Ml\Model\ModelDescriptor;
use Valgorithms\Rigmesh\Ml\Model\ModelFormat;
use Valgorithms\Rigmesh\Ml\Model\ModelRegistry;
use Valgorithms\Rigmesh\Ml\Policy\MlPolicy;

final class MlJobRunnerTest extends TestCase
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

    public function testExecutesMlWorkloadsAndRejectsTamperedModel(): void
    {
        $dir = sys_get_temp_dir() . DIRECTORY_SEPARATOR . 'rigmesh-ml-job-' . bin2hex(random_bytes(5));
        mkdir($dir, 0700, true);
        $this->tempDirs[] = $dir;

        $json = (string) json_encode([
            'layers' => [
                ['weights' => [[1.0, 0.0], [0.0, 1.0]], 'bias' => [0.1, -0.1], 'activation' => 'softmax'],
            ],
        ], JSON_THROW_ON_ERROR);
        $path = $dir . DIRECTORY_SEPARATOR . 'tiny.json';
        file_put_contents($path, $json);

        $models = new ModelRegistry();
        $models->register(new ModelDescriptor('tiny', '1.0', ModelFormat::JsonLinear, 'tiny.json', hash('sha256', $json), strlen($json)));
        $models->register(new ModelDescriptor('tampered', '1.0', ModelFormat::JsonLinear, 'tiny.json', str_repeat('f', 64), strlen($json)));

        $loop = new StreamSelectLoop();
        $jobs = new JobManager();
        $registry = new RunnerRegistry();
        MlJobRunner::registerAll($registry, $models, MlPolicy::jailed($dir));

        $dispatcher = new JobDispatcher($jobs, $registry, $loop, localPeerId: 'local', maxConcurrency: 2);
        $dispatcher->start();

        $jobs->submit('ml.runtimes', [], jobId: 'ml_rt');
        $jobs->submit('ml.models.list', [], jobId: 'ml_list');
        $jobs->submit('ml.model.verify', ['model_id' => 'tiny'], jobId: 'ml_ver_ok');
        $jobs->submit('ml.model.verify', ['model_id' => 'tampered'], jobId: 'ml_ver_bad');
        $jobs->submit('ml.infer', [
            'model_id' => 'tiny',
            'inputs' => [['name' => 'input', 'shape' => [1, 2], 'values' => [1.0, 0.0]]],
        ], jobId: 'ml_infer');
        $jobs->submit('ml.benchmark', [
            'model_id' => 'tiny',
            'iterations' => 5,
            'inputs' => [['name' => 'input', 'shape' => [1, 2], 'values' => [1.0, 0.0]]],
        ], jobId: 'ml_bench');

        $allIds = ['ml_rt', 'ml_list', 'ml_ver_ok', 'ml_ver_bad', 'ml_infer', 'ml_bench'];
        $tick = 0;
        $timer = $loop->addPeriodicTimer(0.01, static function () use ($jobs, $allIds, $loop, &$tick): void {
            $tick++;
            $done = true;
            foreach ($allIds as $id) {
                $st = $jobs->status($id);
                if ($st === null || !JobManager::isTerminalState((string) $st['state'])) {
                    $done = false;
                    break;
                }
            }
            if ($done || $tick > 400) {
                $loop->stop();
            }
        });
        $loop->run();
        $loop->cancelTimer($timer);

        self::assertSame(JobManager::STATE_SUCCEEDED, $jobs->status('ml_rt')['state'] ?? null);
        self::assertSame(JobManager::STATE_SUCCEEDED, $jobs->status('ml_list')['state'] ?? null);
        self::assertSame(JobManager::STATE_SUCCEEDED, $jobs->status('ml_ver_ok')['state'] ?? null);
        self::assertSame(JobManager::STATE_FAILED, $jobs->status('ml_ver_bad')['state'] ?? null);
        self::assertSame(JobManager::STATE_SUCCEEDED, $jobs->status('ml_infer')['state'] ?? null);
        self::assertSame(JobManager::STATE_SUCCEEDED, $jobs->status('ml_bench')['state'] ?? null);

        $inferArt = $jobs->artifacts('ml_infer')['artifacts'][0] ?? [];
        self::assertArrayHasKey('output_preview', $inferArt);
        self::assertCount(2, $inferArt['output_preview']);

        $benchArt = $jobs->artifacts('ml_bench')['artifacts'][0] ?? [];
        self::assertSame(5, $benchArt['iterations'] ?? null);
        self::assertSame(0.0, (float) ($benchArt['max_abs_error_vs_ref'] ?? -1.0));
    }
}
